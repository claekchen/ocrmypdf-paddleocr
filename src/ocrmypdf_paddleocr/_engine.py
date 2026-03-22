"""PaddleOCR engine implementation for OCRmyPDF."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from ocrmypdf import BoundingBox, OcrElement, OcrEngine

if TYPE_CHECKING:
    from ocrmypdf import OcrOptions, OrientationConfidence

log = logging.getLogger(__name__)

# Lazy-loaded singletons (per-process)
_ppocr_engine = None
_vl_pipeline = None


def _get_ppocr():
    """Lazy-init PP-OCRv5 engine."""
    global _ppocr_engine
    if _ppocr_engine is None:
        from paddleocr import PaddleOCR

        log.info("Initializing PP-OCRv5 engine...")
        _ppocr_engine = PaddleOCR(
            use_angle_cls=True,
            lang="ch",  # supports mixed CJK+English
            show_log=False,
            use_gpu=True,
        )
    return _ppocr_engine


def _get_vl_pipeline():
    """Lazy-init PaddleOCR-VL-1.5 pipeline."""
    global _vl_pipeline
    if _vl_pipeline is None:
        from paddleocr import PaddleOCRVL

        log.info("Initializing PaddleOCR-VL-1.5...")
        _vl_pipeline = PaddleOCRVL()
    return _vl_pipeline


def _call_vl_endpoint(endpoint: str, image_path: str) -> str | None:
    """Call remote PaddleOCR-VL server for recognition."""
    import requests
    import base64

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    try:
        resp = requests.post(
            f"{endpoint}/v1/chat/completions",
            json={
                "model": "PaddleOCR-VL-1.5-0.9B",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                            },
                            {
                                "type": "text",
                                "text": "Read all text in this image. Return only the text content, nothing else.",
                            },
                        ],
                    }
                ],
                "max_tokens": 4096,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        log.warning("VL endpoint call failed: %s", e)
        return None


def _ppocr_to_ocr_elements(
    result: list,
    image_path: Path,
    options: OcrOptions,
) -> OcrElement:
    """Convert PaddleOCR result to OcrElement tree.

    PaddleOCR returns: list of [bbox_points, (text, confidence)]
    where bbox_points = [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    """
    img = Image.open(image_path)
    page_width, page_height = img.size

    line_elements = []

    if not result or not result[0]:
        return OcrElement(
            ocr_class="ocr_page",
            bbox=BoundingBox(0, 0, page_width, page_height),
            children=[],
        )

    use_vl = getattr(options, "paddle_vl", False)
    vl_endpoint = getattr(options, "paddle_vl_endpoint", None)
    vl_threshold = getattr(options, "paddle_vl_confidence_threshold", 0.75)

    for detection in result[0]:
        bbox_points, (text, confidence) = detection

        # bbox_points: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] (polygon)
        # Convert to axis-aligned bbox
        xs = [p[0] for p in bbox_points]
        ys = [p[1] for p in bbox_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        final_text = text
        final_confidence = confidence

        # VL enhancement: if confidence is low, try VL model
        if use_vl and confidence < vl_threshold:
            vl_text = None
            if vl_endpoint:
                # Crop the region and send to VL endpoint
                crop = img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    crop.save(tmp.name)
                    vl_text = _call_vl_endpoint(vl_endpoint, tmp.name)
            else:
                # Use local VL pipeline on the cropped region
                try:
                    crop = img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))
                    import tempfile

                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        crop.save(tmp.name)
                        vl = _get_vl_pipeline()
                        vl_output = vl.predict(tmp.name)
                        for res in vl_output:
                            vl_text = res.text if hasattr(res, "text") else str(res)
                            break
                except Exception as e:
                    log.debug("VL local inference failed for region: %s", e)

            if vl_text and vl_text.strip():
                log.debug(
                    "VL override: '%s' (conf=%.2f) -> '%s'",
                    text,
                    confidence,
                    vl_text.strip(),
                )
                final_text = vl_text.strip()
                final_confidence = max(confidence, 0.9)  # VL usually more accurate

        # Build word elements from the line text
        words = final_text.split()
        if not words:
            words = [final_text]

        word_width = (x_max - x_min) / max(len(words), 1)
        word_elements = []
        for i, word in enumerate(words):
            wx = x_min + i * word_width
            word_elements.append(
                OcrElement(
                    ocr_class="ocrx_word",
                    bbox=BoundingBox(
                        int(wx),
                        int(y_min),
                        int(wx + word_width),
                        int(y_max),
                    ),
                    text=word,
                    confidence=final_confidence,
                )
            )

        line_elements.append(
            OcrElement(
                ocr_class="ocr_line",
                bbox=BoundingBox(int(x_min), int(y_min), int(x_max), int(y_max)),
                children=word_elements,
                confidence=final_confidence,
            )
        )

    return OcrElement(
        ocr_class="ocr_page",
        bbox=BoundingBox(0, 0, page_width, page_height),
        children=line_elements,
        dpi=float(getattr(img, "info", {}).get("dpi", (300,))[0] if hasattr(img, "info") else 300),
    )


class PaddleOcrEngine(OcrEngine):
    """OCR engine using PaddleOCR PP-OCRv5 + optional VL-1.5 enhancement."""

    def __init__(self, options: OcrOptions | None = None):
        self._options = options

    @staticmethod
    def version() -> str:
        try:
            import paddleocr

            return f"PaddleOCR {paddleocr.__version__}"
        except Exception:
            return "PaddleOCR (unknown version)"

    @staticmethod
    def creator_tag(options: OcrOptions) -> str:
        return f"ocrmypdf-paddleocr (PP-OCRv5 + VL-1.5)"

    @staticmethod
    def languages(options: OcrOptions) -> set[str]:
        # PaddleOCR supports 100+ languages
        # Map common ocrmypdf language codes
        return {
            "chi_sim",
            "chi_tra",
            "eng",
            "jpn",
            "kor",
            "fra",
            "deu",
            "spa",
            "por",
            "ita",
            "rus",
            "ara",
            "hin",
            "vie",
            "tha",
            "msa",
        }

    @staticmethod
    def get_orientation(
        input_file: Path, options: OcrOptions
    ) -> OrientationConfidence:
        from ocrmypdf import OrientationConfidence

        # Use PaddleOCR's angle classifier
        try:
            engine = _get_ppocr()
            result = engine.ocr(str(input_file), cls=True)
            # PaddleOCR doesn't directly expose page orientation
            # Return 0 with low confidence, let ocrmypdf handle it
            return OrientationConfidence(angle=0, confidence=0.0)
        except Exception:
            return OrientationConfidence(angle=0, confidence=0.0)

    @staticmethod
    def get_deskew(input_file: Path, options: OcrOptions) -> float:
        # PaddleOCR doesn't provide deskew angle directly
        # Return 0.0 to skip deskewing (or use Tesseract for this)
        return 0.0

    @staticmethod
    def supports_generate_ocr() -> bool:
        return True

    @staticmethod
    def generate_ocr(
        input_file: Path, options: OcrOptions, page_number: int = 0
    ) -> tuple[OcrElement, str]:
        """Run PaddleOCR on image, return (OcrElement tree, full text)."""
        log.info("PaddleOCR processing page %d: %s", page_number, input_file.name)

        engine = _get_ppocr()
        result = engine.ocr(str(input_file), cls=True)

        ocr_tree = _ppocr_to_ocr_elements(result, input_file, options)

        # Extract full text
        lines = []
        for line_el in ocr_tree.children:
            line_text = " ".join(w.text for w in line_el.children if w.text)
            if line_text:
                lines.append(line_text)
        full_text = "\n".join(lines)

        return ocr_tree, full_text

    @staticmethod
    def generate_hocr(
        input_file: Path,
        output_hocr: Path,
        output_text: Path,
        options: OcrOptions,
    ) -> None:
        """Fallback: generate hOCR file for older ocrmypdf versions."""
        ocr_tree, full_text = PaddleOcrEngine.generate_ocr(input_file, options)

        # Write full text
        output_text.write_text(full_text, encoding="utf-8")

        # Convert OcrElement tree to hOCR HTML
        hocr = _ocr_elements_to_hocr(ocr_tree)
        output_hocr.write_text(hocr, encoding="utf-8")

    @staticmethod
    def generate_pdf(
        input_file: Path,
        output_pdf: Path,
        output_text: Path,
        options: OcrOptions,
    ) -> None:
        """Generate text-only PDF layer."""
        # Let ocrmypdf handle PDF generation from our OcrElement tree
        # via generate_ocr. This method is a fallback.
        raise NotImplementedError(
            "PaddleOCR plugin uses generate_ocr(); "
            "generate_pdf should not be called."
        )


def _ocr_elements_to_hocr(root: OcrElement) -> str:
    """Convert OcrElement tree to hOCR HTML string."""
    lines_html = []
    for i, line in enumerate(root.children):
        if not line.bbox:
            continue
        b = line.bbox
        words_html = []
        for j, word in enumerate(line.children):
            if not word.bbox or not word.text:
                continue
            wb = word.bbox
            conf = int((word.confidence or 0) * 100)
            words_html.append(
                f'<span class="ocrx_word" id="word_{i}_{j}" '
                f'title="bbox {wb.x0} {wb.y0} {wb.x1} {wb.y1}; x_wconf {conf}">'
                f"{_escape_html(word.text)}</span>"
            )
        lines_html.append(
            f'<span class="ocr_line" id="line_{i}" '
            f'title="bbox {b.x0} {b.y0} {b.x1} {b.y1}">'
            f'{" ".join(words_html)}</span>'
        )

    page_bbox = root.bbox
    pb = f"{page_bbox.x0} {page_bbox.y0} {page_bbox.x1} {page_bbox.y1}" if page_bbox else "0 0 0 0"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN"
    "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">
<head>
    <title>PaddleOCR Output</title>
    <meta http-equiv="Content-Type" content="text/html; charset=utf-8" />
    <meta name="ocr-system" content="ocrmypdf-paddleocr" />
</head>
<body>
    <div class="ocr_page" id="page_0" title="bbox {pb}; ppageno 0">
        <div class="ocr_carea" id="block_0" title="bbox {pb}">
            {''.join(lines_html)}
        </div>
    </div>
</body>
</html>"""


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
