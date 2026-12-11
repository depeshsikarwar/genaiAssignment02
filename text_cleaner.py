"""Step 2: Clean OCR Text.

Applies all 5 required cleaning operations in order while preserving page_number metadata:
  1. Text Normalization (NFKC Unicode, ligatures, smart quotes/dashes, de-hyphenation)
  2. Header & Footer Removal (repeating top/bottom band lines across pages)
  3. Page Number Removal (standalone or footer/header page-number markers)
  4. Duplicate Text Removal (consecutive & cross-page repeated boilerplate/watermarks)
  5. Whitespace Cleaning (redundant spaces/tabs, normalized paragraph newlines)
"""

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Set, Tuple
import unicodedata

from ocr_loader import OCRPage


@dataclass
class CleanedPage:
    page_number: int
    cleaned_text: str
    source_file: str
    raw_chars: int
    cleaned_chars: int


@dataclass
class CleaningStats:
    total_pages: int
    raw_chars_total: int
    cleaned_chars_total: int
    headers_footers_removed: int = 0
    page_numbers_removed: int = 0
    duplicate_lines_removed: int = 0
    normalized_replacements: int = 0
    whitespace_chars_collapsed: int = 0
    detected_headers_footers: List[str] = field(default_factory=list)


_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*p\.?\s*\d+(\s*/\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—]?\s*\d+\s*[-–—]?\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
]

_INLINE_FOOTER_PAGE_NUM_RE = re.compile(
    r"(?:\s*[|·\-—]?\s*)?(?:page\s+\d+(?:\s+of\s+\d+)?|\b\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> Tuple[str, int]:
    """Normalize Unicode, ligatures, smart punctuation, and hyphenated line breaks."""
    changes = 0
    norm = unicodedata.normalize("NFKC", text)
    if norm != text:
        changes += 1

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
    for src, dst in replacements.items():
        count = norm.count(src)
        if count:
            norm = norm.replace(src, dst)
            changes += count

    # Strip non-printable control characters except newline/tab
    cleaned_chars = []
    for ch in norm:
        if ch in ("\n", "\t") or (ord(ch) >= 32):
            cleaned_chars.append(ch)
        else:
            changes += 1
    norm = "".join(cleaned_chars)

    # Normalize CRLF / CR
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")

    # De-hyphenate words broken across line endings (e.g., "configu-\nration" -> "configuration")
    norm, dehyph_count = re.subn(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", norm)
    changes += dehyph_count
    return norm, changes


def _canonical_band_key(line: str) -> str:
    """Canonicalize a header/footer candidate line by masking page numbers."""
    key = line.strip().lower()
    key = re.sub(r"\d+", "#", key)
    key = re.sub(r"\s+", " ", key)
    return key


def _is_page_number_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in _PAGE_NUMBER_PATTERNS)


def _detect_repeating_headers_footers(page_lines_list: List[List[str]]) -> Set[str]:
    """Identify header/footer lines appearing in the top or bottom band of multiple pages."""
    num_pages = len(page_lines_list)
    if num_pages < 2:
        return set()

    band_counts: Counter = Counter()
    for lines in page_lines_list:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            continue
        band = set(_canonical_band_key(ln) for ln in (non_empty[:2] + non_empty[-2:]))
        for key in band:
            if len(key) >= 6:
                band_counts[key] += 1

    threshold = max(2, math.ceil(num_pages * 0.4))
    return {key for key, cnt in band_counts.items() if cnt >= threshold}


def clean_pages(ocr_pages: List[OCRPage]) -> Tuple[List[CleanedPage], CleaningStats]:
    """Clean OCR pages using all 5 required cleaning steps while keeping page numbers."""
    stats = CleaningStats(
        total_pages=len(ocr_pages),
        raw_chars_total=sum(len(p.raw_text) for p in ocr_pages),
        cleaned_chars_total=0,
    )

    # 1. Text Normalization per page
    normalized_pages: List[List[str]] = []
    for page in ocr_pages:
        norm_text, rep_count = _normalize_text(page.raw_text)
        stats.normalized_replacements += rep_count
        normalized_pages.append(norm_text.split("\n"))

    # 2. Strip explicit Page Numbers first (standalone lines and inline footer page markers)
    #    while preserving page_number in metadata, then detect repeating Header & Footer lines.
    de_numbered_pages: List[List[str]] = []
    for lines in normalized_pages:
        page_out: List[str] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                page_out.append("")
                continue
            if _is_page_number_line(stripped):
                stats.page_numbers_removed += 1
                continue
            stripped_no_pg = _INLINE_FOOTER_PAGE_NUM_RE.sub("", stripped).strip()
            if stripped_no_pg != stripped:
                stats.page_numbers_removed += 1
                if not stripped_no_pg:
                    continue
                page_out.append(stripped_no_pg)
            else:
                page_out.append(raw_line)
        de_numbered_pages.append(page_out)

    # 3. Detect repeating Header & Footer keys across pages
    repeating_hf_keys = _detect_repeating_headers_footers(de_numbered_pages)
    stats.detected_headers_footers = sorted(repeating_hf_keys)

    # Also track cross-page exact boilerplate lines repeated >= 3 times (for Duplicate Text removal)
    global_line_counts: Counter = Counter()
    for lines in de_numbered_pages:
        for ln in lines:
            s = re.sub(r"\s+", " ", ln.strip())
            if len(s) >= 12:
                global_line_counts[s] += 1
    repeated_boilerplate = {
        line for line, cnt in global_line_counts.items()
        if cnt >= max(3, math.ceil(len(ocr_pages) * 0.5)) and line.isupper()
    }

    cleaned_pages: List[CleanedPage] = []

    for page, lines in zip(ocr_pages, de_numbered_pages):
        filtered_lines: List[str] = []
        seen_consecutive_line = None
        seen_long_lines_on_page: Set[str] = set()

        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                filtered_lines.append("")
                seen_consecutive_line = None
                continue

            # Strip Header & Footer if matching repeating top/bottom band key
            band_key = _canonical_band_key(stripped)
            if band_key in repeating_hf_keys:
                stats.headers_footers_removed += 1
                continue

            # 4. Duplicate Text Removal (consecutive repeats + duplicate stamps/watermarks on page)
            collapsed_line = re.sub(r"\s+", " ", stripped)
            if collapsed_line == seen_consecutive_line:
                stats.duplicate_lines_removed += 1
                continue
            if collapsed_line in repeated_boilerplate:
                stats.duplicate_lines_removed += 1
                continue
            if len(collapsed_line) >= 24 and collapsed_line in seen_long_lines_on_page and collapsed_line.isupper():
                stats.duplicate_lines_removed += 1
                continue

            seen_consecutive_line = collapsed_line
            if len(collapsed_line) >= 24:
                seen_long_lines_on_page.add(collapsed_line)

            # 5a. Inline Whitespace Cleaning
            ws_cleaned = re.sub(r"[ \t]+", " ", stripped).strip()
            stats.whitespace_chars_collapsed += max(0, len(raw_line) - len(ws_cleaned))
            filtered_lines.append(ws_cleaned)

        # 5b. Collapse excessive blank lines while keeping paragraph boundaries (\n\n)
        joined = "\n".join(filtered_lines)
        before_ws = len(joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
        stats.whitespace_chars_collapsed += max(0, before_ws - len(joined))

        cleaned_pages.append(
            CleanedPage(
                page_number=page.page_number,
                cleaned_text=joined,
                source_file=page.source_file,
                raw_chars=len(page.raw_text),
                cleaned_chars=len(joined),
            )
        )
        stats.cleaned_chars_total += len(joined)

    return cleaned_pages, stats
