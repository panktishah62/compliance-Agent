"""PDF text extraction with per-page tracking using pdfplumber."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path

import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException


def _read_head(path: str, max_bytes: int = 8192) -> bytes:
    with open(path, "rb") as f:
        return f.read(max_bytes)


def _looks_like_html(head: bytes) -> bool:
    sample = head[:4096].decode("utf-8", errors="replace").lstrip("\ufeff").strip().lower()
    return sample.startswith("<!doctype html") or sample.startswith("<html")


def _looks_like_pdf(head: bytes) -> bool:
    i = 0
    while i < len(head) and head[i : i + 1] in (b"\r", b"\n", b" ", b"\t"):
        i += 1
    return head[i : i + 5] == b"%PDF-"


def _html_to_text(file_path: str) -> str:
    raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", raw)
    raw = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", raw)
    raw = re.sub(r"(?is)<noscript[^>]*>.*?</noscript>", " ", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    text = unescape(raw)
    return re.sub(r"[ \t\r\f\v]+", " ", text)


@dataclass
class PageText:
    page_number: int
    text: str


class PDFParser:
    def extract(self, pdf_path: str) -> list[PageText]:
        head = _read_head(pdf_path)
        if _looks_like_html(head):
            text = _html_to_text(pdf_path).strip()
            if len(text) < 50:
                raise ValueError(
                    "HTML file has very little extractable text after stripping markup."
                )
            return [PageText(page_number=1, text=text)]

        pages: list[PageText] = []
        total_chars = 0
        try:
            with pdfplumber.open(pdf_path) as pdf:
                if len(pdf.pages) == 0:
                    raise ValueError("PDF has no pages")
                for i, page in enumerate(pdf.pages):
                    text = (page.extract_text() or "").strip()
                    total_chars += len(text)
                    pages.append(PageText(page_number=i + 1, text=text))
        except PdfminerException as e:
            hint = (
                " This often happens when a browser saved a web page as “PDF” but the "
                "download is actually HTML, or the file is corrupt."
                if not _looks_like_pdf(head)
                else ""
            )
            raise ValueError(f"Could not read as PDF: {e}.{hint}") from e

        if total_chars < 50:
            raise ValueError(
                "PDF appears to be scanned or has no extractable text. "
                "OCR is not supported in this version."
            )
        return pages

    def get_chunks(self, pages: list[PageText], chunk_size: int = 3,
                   overlap: int = 1) -> list[dict]:
        chunks = []
        step = max(1, chunk_size - overlap)
        for start in range(0, len(pages), step):
            chunk_pages = pages[start: start + chunk_size]
            if not chunk_pages:
                break
            combined_text = "\n\n".join(
                f"--- Page {p.page_number} ---\n{p.text}"
                for p in chunk_pages if p.text
            )
            if combined_text.strip():
                chunks.append({
                    "text": combined_text,
                    "start_page": chunk_pages[0].page_number,
                    "end_page": chunk_pages[-1].page_number,
                    "page_numbers": [p.page_number for p in chunk_pages],
                })
        return chunks
