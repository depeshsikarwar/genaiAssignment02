"""Step 1: Load & Extract (Image -> Text via OCR, keeping page numbers).

Supports:
  - Scanned PDFs (renders each page as an image via PyMuPDF and runs Tesseract OCR)
  - A directory of page images (.png, .jpg, .jpeg, .tiff, .tif, .bmp, .webp)
  - A single page image file
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import List, Tuple, Union
import time

import pymupdf
from PIL import Image, ImageOps
import pytesseract


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


@dataclass
class OCRPage:
    page_number: int
    raw_text: str
    source_file: str
    image_width: int
    image_height: int
    ocr_confidence: float
    char_count: int
    text_layer_chars: int = 0
    image_count: int = 1


@dataclass
class OCRStats:
    input_path: str
    input_type: str
    total_pages: int
    total_raw_chars: int
    avg_confidence: float
    elapsed_seconds: float
    dpi: int
    ocr_engine: str = "Tesseract OCR (pytesseract)"


def _natural_sort_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _preprocess_for_ocr(img: Image.Image) -> Image.Image:
    """Convert to grayscale and auto-contrast for reliable OCR without altering layout."""
    gray = ImageOps.grayscale(img)
    return ImageOps.autocontrast(gray)


def _run_tesseract(img: Image.Image, lang: str = "eng") -> Tuple[str, float]:
    processed = _preprocess_for_ocr(img)
    text = pytesseract.image_to_string(processed, lang=lang)
    try:
        data = pytesseract.image_to_data(processed, lang=lang, output_type=pytesseract.Output.DICT)
        confs = [float(c) for c in data.get("conf", []) if str(c).strip() not in ("", "-1") and float(c) >= 0]
        avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    except Exception:
        avg_conf = 0.0
    return text, avg_conf


def load_and_ocr(
    input_path: Union[str, Path],
    dpi: int = 220,
    lang: str = "eng",
) -> Tuple[List[OCRPage], OCRStats]:
    """Load a scanned PDF or page image(s) and extract text via OCR while keeping page numbers."""
    start = time.perf_counter()
    path = Path(input_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    pages: List[OCRPage] = []

    if path.is_file() and path.suffix.lower() == ".pdf":
        input_type = "scanned_pdf"
        doc = pymupdf.open(str(path))
        try:
            for idx, page in enumerate(doc, start=1):
                text_layer_len = len(page.get_text().strip())
                img_cnt = len(page.get_images(full=True)) or 1
                pix = page.get_pixmap(dpi=dpi)
                img = Image.open(BytesIO(pix.tobytes("png")))
                text, conf = _run_tesseract(img, lang=lang)
                pages.append(
                    OCRPage(
                        page_number=idx,
                        raw_text=text,
                        source_file=path.name,
                        image_width=img.width,
                        image_height=img.height,
                        ocr_confidence=conf,
                        char_count=len(text),
                        text_layer_chars=text_layer_len,
                        image_count=img_cnt,
                    )
                )
        finally:
            doc.close()

    elif path.is_dir():
        input_type = "page_images_dir"
        image_files = sorted(
            [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
            key=_natural_sort_key,
        )
        if not image_files:
            raise ValueError(f"No page images found in directory: {path}")

        for idx, img_path in enumerate(image_files, start=1):
            with Image.open(img_path) as img:
                text, conf = _run_tesseract(img, lang=lang)
                pages.append(
                    OCRPage(
                        page_number=idx,
                        raw_text=text,
                        source_file=img_path.name,
                        image_width=img.width,
                        image_height=img.height,
                        ocr_confidence=conf,
                        char_count=len(text),
                    )
                )

    elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        input_type = "single_page_image"
        with Image.open(path) as img:
            text, conf = _run_tesseract(img, lang=lang)
            pages.append(
                OCRPage(
                    page_number=1,
                    raw_text=text,
                    source_file=path.name,
                    image_width=img.width,
                    image_height=img.height,
                    ocr_confidence=conf,
                    char_count=len(text),
                )
            )
    else:
        raise ValueError(
            f"Unsupported input '{path}'. Expected a scanned .pdf, an image file, or a folder of page images."
        )

    elapsed = round(time.perf_counter() - start, 3)
    total_chars = sum(p.char_count for p in pages)
    avg_conf = round(sum(p.ocr_confidence for p in pages) / len(pages), 2) if pages else 0.0

    stats = OCRStats(
        input_path=str(path),
        input_type=input_type,
        total_pages=len(pages),
        total_raw_chars=total_chars,
        avg_confidence=avg_conf,
        elapsed_seconds=elapsed,
        dpi=dpi,
    )
    return pages, stats
