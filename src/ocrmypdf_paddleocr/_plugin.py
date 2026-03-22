"""OCRmyPDF plugin: PaddleOCR (PP-OCRv5 + VL-1.5) engine."""

from __future__ import annotations

import logging

from ocrmypdf import hookimpl

from ocrmypdf_paddleocr._engine import PaddleOcrEngine

log = logging.getLogger(__name__)


@hookimpl
def add_options(parser):
    group = parser.add_argument_group("PaddleOCR", "PaddleOCR engine options")
    group.add_argument(
        "--paddle-vl",
        action="store_true",
        default=False,
        help="Enable PaddleOCR-VL-1.5 for recognition enhancement (needs GPU)",
    )
    group.add_argument(
        "--paddle-vl-endpoint",
        type=str,
        default=None,
        help="PaddleOCR-VL inference server endpoint (e.g. http://localhost:8080). "
        "If set, uses remote server instead of loading model locally.",
    )
    group.add_argument(
        "--paddle-det-model",
        type=str,
        default=None,
        help="Path or name of PP-OCR detection model (default: auto-download)",
    )
    group.add_argument(
        "--paddle-rec-model",
        type=str,
        default=None,
        help="Path or name of PP-OCR recognition model (default: auto-download)",
    )
    group.add_argument(
        "--paddle-vl-confidence-threshold",
        type=float,
        default=0.75,
        help="Use VL result when PP-OCR confidence is below this threshold (default: 0.75)",
    )


@hookimpl
def get_ocr_engine(options):
    return PaddleOcrEngine(options)
