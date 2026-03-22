# ocrmypdf-paddleocr

OCRmyPDF plugin that replaces Tesseract with **PaddleOCR** for superior multilingual OCR, especially for CJK documents.

## Architecture

```
Page Image → PP-OCRv5 (detection + bbox) → PaddleOCR-VL-1.5 (recognition enhancement) → hOCR/OcrElement → ocrmypdf
```

- **PP-OCRv5**: Text detection (bounding boxes) + baseline recognition
- **PaddleOCR-VL-1.5** (optional): Vision-Language model for recognition verification/correction
- Combined: PP-OCR provides spatial layout, VL model improves accuracy on hard cases

## Installation

```bash
# Install PaddlePaddle GPU first (adjust CUDA version as needed)
python -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# Install this plugin
pip install -e .

# Optional: Install VL model support
pip install -e ".[vl]"
```

## Usage

```bash
# Basic: PP-OCRv5 only (no GPU needed for small docs)
ocrmypdf --plugin ocrmypdf_paddleocr input.pdf output.pdf

# With VL enhancement (recommended, needs GPU)
ocrmypdf --plugin ocrmypdf_paddleocr --paddle-vl input.pdf output.pdf

# With VL server (if running PaddleOCR-VL as a separate service)
ocrmypdf --plugin ocrmypdf_paddleocr --paddle-vl-endpoint http://localhost:8080 input.pdf output.pdf

# Chinese documents
ocrmypdf --plugin ocrmypdf_paddleocr -l chi_sim input.pdf output.pdf
```

## VL Server Deployment (recommended for batch processing)

```bash
# Docker (easiest)
docker run --rm --gpus all --network host \
  ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:latest-nvidia-gpu \
  paddleocr genai_server --model_name PaddleOCR-VL-1.5-0.9B --host 0.0.0.0 --port 8080 --backend vllm

# Or local
paddleocr genai_server --model_name PaddleOCR-VL-1.5-0.9B --host 0.0.0.0 --port 8080 --backend vllm
```

## How VL Enhancement Works

1. PP-OCRv5 detects text regions and produces bounding boxes + initial recognition
2. For each detected text line, the cropped image is sent to PaddleOCR-VL-1.5
3. VL model produces a second recognition result
4. If confidence from VL > PP-OCR, or PP-OCR confidence is low, VL result is used
5. Final merged results are returned as OcrElement tree to ocrmypdf
