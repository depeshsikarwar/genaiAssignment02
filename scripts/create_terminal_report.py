"""Render authentic macOS terminal screenshot PNGs of Steps 1-8 from terminal_output.txt
and compile them into a shareable Terminal_Output_Report.pdf document ready for Google Drive.
"""

from pathlib import Path
import re
from typing import List, Tuple

import pandas as pd
import pymupdf
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent.parent
TERMINAL_TXT = BASE_DIR / "terminal_output.txt"
RESULTS_CSV = BASE_DIR / "results.csv"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
REPORT_PDF = BASE_DIR / "Terminal_Output_Report.pdf"

FONT_MONO = "/System/Library/Fonts/Supplemental/Andale Mono.ttf"
FONT_SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_SANS_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def _clean_terminal_text(raw: str) -> str:
    # Remove tqdm / carriage-return loading noise while preserving every step block intact
    lines: List[str] = []
    for line in raw.splitlines():
        if "\r" in line:
            line = line.split("\r")[-1]
        if any(skip in line for skip in ("Loading weights:", "HF_TOKEN", "it/s]")):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _split_blocks(text: str) -> List[Tuple[str, str]]:
    """Split terminal output into logical screenshot sections (STEP 0..8 + RUN COMPLETE)."""
    pattern = re.compile(r"(^={5,} (?:STEP \d+|RUN COMPLETE):[^\n]+ ={5,}$)", re.MULTILINE)
    parts = pattern.split(text)
    blocks: List[Tuple[str, str]] = []
    i = 1
    while i < len(parts):
        header = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        title = header.strip("= ").strip()
        blocks.append((title, f"{header}\n{body}".strip()))
        i += 2
    return blocks


def _wrap_mono_lines(lines: List[str], max_cols: int = 104) -> List[str]:
    wrapped: List[str] = []
    for line in lines:
        if len(line) <= max_cols:
            wrapped.append(line)
        else:
            remaining = line
            while len(remaining) > max_cols:
                wrapped.append(remaining[:max_cols])
                remaining = "  " + remaining[max_cols:]
            if remaining:
                wrapped.append(remaining)
    return wrapped


def render_terminal_screenshot(title: str, content: str, out_path: Path) -> Image.Image:
    font = ImageFont.truetype(FONT_MONO, 19)
    title_font = ImageFont.truetype(FONT_SANS_BOLD, 18)

    lines = _wrap_mono_lines(content.splitlines(), max_cols=106)
    line_height = 27
    pad_x = 34
    titlebar_h = 52
    pad_bottom = 32
    width = 1420
    height = max(280, titlebar_h + 24 + len(lines) * line_height + pad_bottom)

    img = Image.new("RGB", (width, height), (22, 27, 34))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([0, 0, width, titlebar_h], fill=(33, 39, 49))
    draw.line([(0, titlebar_h), (width, titlebar_h)], fill=(52, 60, 74), width=2)

    # macOS traffic lights
    draw.ellipse([22, 18, 38, 34], fill=(255, 95, 86))
    draw.ellipse([48, 18, 64, 34], fill=(255, 189, 46))
    draw.ellipse([74, 18, 90, 34], fill=(39, 201, 63))

    win_title = f"zsh — python pipeline.py --fresh  |  {title}"
    draw.text((115, 16), win_title[:110], fill=(203, 213, 225), font=title_font)

    y = titlebar_h + 20
    for ln in lines:
        if ln.startswith("====") or ln.startswith("####"):
            color = (56, 189, 248)
        elif ln.startswith("STEP ") or ln.startswith("DEMO ") or ln.startswith("--- Demo"):
            color = (74, 222, 128)
        elif ln.startswith("Answer") or ln.startswith("Refused") or ln.startswith("Cited Pages"):
            color = (250, 204, 21)
        elif ln.startswith("A. Naive") or ln.startswith("B. Required"):
            color = (167, 243, 208)
        else:
            color = (226, 232, 240)
        draw.text((pad_x, y), ln, fill=color, font=font)
        y += line_height

    img.save(out_path, format="PNG")
    return img


def build_report() -> None:
    if not TERMINAL_TXT.exists():
        raise FileNotFoundError(f"Missing {TERMINAL_TXT}. Run 'python pipeline.py --fresh' first.")

    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    cleaned = _clean_terminal_text(TERMINAL_TXT.read_text(encoding="utf-8", errors="replace"))
    sections = _split_blocks(cleaned)

    rendered_images: List[Tuple[str, Path]] = []
    for idx, (title, content) in enumerate(sections, start=1):
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:45]
        img_path = SCREENSHOTS_DIR / f"{idx:02d}_{slug}.png"
        render_terminal_screenshot(title, content, img_path)
        rendered_images.append((title, img_path))

    # Build a crisp PDF document containing a summary page + all terminal screenshots
    pdf = pymupdf.open()
    page_w, page_h = 842, 1191  # A4 portrait (large readable scale)

    # Cover / Summary page
    cover = pdf.new_page(width=page_w, height=page_h)
    cover.insert_text((52, 68), "RAG Assignment: Image-to-Text Pipeline", fontsize=22, fontname="helv", color=(0.08, 0.14, 0.28))
    cover.insert_text((52, 98), "Terminal Output Screenshots & Evaluation Report", fontsize=14, fontname="helv", color=(0.25, 0.33, 0.45))
    cover.draw_line((52, 116), (page_w - 52, 116), color=(0.75, 0.8, 0.88), width=1.5)

    pipeline_lines = [
        "Implemented Pipeline Architecture:",
        "  - Input Data: 10-page rasterized scanned PDF (0 selectable text chars) + PNG page images",
        "  - Step 1 (Load & Extract): Image -> Text via Tesseract OCR (pytesseract), preserving page_number",
        "  - Step 2 (Clean): Text Normalization, Page Numbers, Headers & Footers, Duplicate Text, Whitespace",
        "  - Step 3 (Chunk): Semantic Chunking via SBERT sentence similarity breakpoints",
        "  - Step 4 (Embed): Sentence Transformers (all-MiniLM-L6-v2, 384-d L2-normalized)",
        "  - Step 5 (Vector Store): Persistent ChromaDB (cosine similarity)",
        "  - Step 6 (Retrieve): Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion, Top K = 3)",
        "  - Step 7 (Generate): Grounded Gemini LLM with [Page X] citations & strict refusal",
        "  - Step 8 (Evaluate): Pipeline A (Naive Dense) vs Pipeline B (Required Hybrid RRF) on golden_test_set.csv",
    ]
    y = 148
    for ln in pipeline_lines:
        cover.insert_text((52, y), ln, fontsize=11, fontname="helv", color=(0.12, 0.16, 0.22))
        y += 22

    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        y += 18
        cover.insert_text((52, y), "Evaluation Summary (K = 3, from results.csv):", fontsize=13, fontname="helv", color=(0.08, 0.14, 0.28))
        y += 24
        for mode, grp in df.groupby("mode"):
            ans_grp = grp[grp["should_refuse"] == False]  # noqa: E712
            ref_grp = grp[grp["should_refuse"] == True]  # noqa: E712
            hit = pd.to_numeric(ans_grp["hit_at_3"], errors="coerce").mean()
            mrr = pd.to_numeric(ans_grp["reciprocal_rank"], errors="coerce").mean()
            corr = pd.to_numeric(grp["answer_correctness"], errors="coerce").mean()
            faith = pd.to_numeric(grp["faithfulness"], errors="coerce").mean()
            ref_rate = ref_grp["is_refusal"].astype(bool).mean()
            label = "Pipeline A (Naive Dense Top-3)" if mode == "naive_dense" else "Pipeline B (Required Hybrid RRF, Steps 1-7)"
            summary_str = (
                f"{label}:  Hit@3={hit:.3f} | MRR={mrr:.3f} | "
                f"Correctness={corr:.3f} | Faithfulness={faith:.3f} | Refusal={ref_rate:.3f}"
            )
            cover.insert_text((58, y), summary_str, fontsize=10.5, fontname="cour", color=(0.05, 0.3, 0.2))
            y += 22

    cover.insert_text((52, y + 20), f"Included Terminal Screenshots ({len(rendered_images)} blocks):", fontsize=13, fontname="helv", color=(0.08, 0.14, 0.28))
    y += 44
    for idx, (title, img_path) in enumerate(rendered_images, start=1):
        cover.insert_text((62, y), f"{idx}. {title}  ({img_path.name})", fontsize=10.5, fontname="helv", color=(0.2, 0.25, 0.32))
        y += 19

    # Add screenshot pages (pack 1 or 2 screenshots neatly per page depending on height)
    margin = 42
    usable_w = page_w - 2 * margin
    current_page = None
    cursor_y = margin

    for title, img_path in rendered_images:
        with Image.open(img_path) as im:
            iw, ih = im.size
        scale = usable_w / iw
        draw_h = ih * scale

        # If a tall screenshot exceeds single page height, create a custom tall page or scale to fit
        if draw_h > (page_h - 2 * margin - 30):
            p_h = max(page_h, draw_h + 2 * margin + 40)
            current_page = pdf.new_page(width=page_w, height=p_h)
            cursor_y = margin
        elif current_page is None or (cursor_y + draw_h + 36) > (page_h - margin):
            current_page = pdf.new_page(width=page_w, height=page_h)
            cursor_y = margin

        current_page.insert_text((margin, cursor_y + 12), f"Terminal Output — {title}", fontsize=12, fontname="helv", color=(0.1, 0.18, 0.35))
        cursor_y += 22
        rect = pymupdf.Rect(margin, cursor_y, margin + usable_w, cursor_y + draw_h)
        current_page.insert_image(rect, filename=str(img_path))
        cursor_y += draw_h + 24

    pdf.save(REPORT_PDF, garbage=4, deflate=True)
    pdf.close()
    print(f"Generated {len(rendered_images)} terminal screenshots in {SCREENSHOTS_DIR}")
    print(f"Generated compiled report PDF at {REPORT_PDF}")


if __name__ == "__main__":
    build_report()
