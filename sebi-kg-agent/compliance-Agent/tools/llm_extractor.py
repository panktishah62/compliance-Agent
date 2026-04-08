"""Gemini-based LLM extraction of document references."""

import json
import time
import re
import google.generativeai as genai

from config import (GEMINI_API_KEY, GEMINI_MODEL, LLM_TEMPERATURE,
                    LLM_MAX_RETRIES, LLM_RETRY_DELAY, CHUNK_SIZE, CHUNK_OVERLAP)
from core.reference import Reference
from tools.pdf_parser import PDFParser, PageText

_SYSTEM_PROMPT = """You are a legal analyst specializing in SEBI (Securities and Exchange Board of India) regulations. Extract every reference to an external document from the given text.

A reference is any mention of:
- SEBI circulars (e.g. SEBI/HO/..., CIR/..., IMD/...)
- SEBI Regulations (e.g. SEBI (LODR) Regulations, 2015)
- Acts of Parliament (e.g. Companies Act 2013, SEBI Act 1992)
- Gazette Notifications (S.O. ..., G.S.R. ...)
- Master Circulars / Master Directions
- RBI circulars or directives
- Orders, guidelines, or frameworks issued by SEBI or other regulators

Do NOT include self-references.

For EVERY reference return a JSON object with keys:
  ref_id        - shortest unique identifier
  title         - full descriptive title (or ref_id if unknown)
  type          - one of: circular | regulation | act | guideline | notification | master_circular | order | rule
  pages         - list of page numbers (integers)
  relationship  - one of: references | amends | supersedes | implements | clarifies | pursuant_to
  context       - exact sentence containing the reference (max 200 chars)

Return ONLY a JSON array. No markdown, no explanation."""


def _build_user_prompt(chunk: dict) -> str:
    return (f"Text from pages {chunk['start_page']}–{chunk['end_page']}:\n\n"
            f"{chunk['text']}\n\nExtract all external document references as a JSON array.")


def _parse_llm_output(raw: str) -> list[dict]:
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        return json.loads(raw[start: end + 1])
    except json.JSONDecodeError:
        return []


def _dict_to_reference(data: dict) -> Reference | None:
    ref_id = str(data.get("ref_id", "")).strip()
    if not ref_id:
        return None
    ref_type = str(data.get("type", "circular")).lower()
    if ref_type not in {"circular","regulation","act","guideline","notification","master_circular","order","rule"}:
        ref_type = "circular"
    relationship = str(data.get("relationship", "references")).lower()
    if relationship not in {"references","amends","supersedes","implements","clarifies","pursuant_to"}:
        relationship = "references"
    raw_pages = data.get("pages", [])
    if isinstance(raw_pages, (int, float)):
        raw_pages = [int(raw_pages)]
    pages = sorted({int(p) for p in raw_pages if str(p).isdigit() or isinstance(p, int)})
    return Reference(
        ref_id=ref_id,
        title=str(data.get("title", ref_id)).strip() or ref_id,
        type=ref_type, pages=pages, relationship=relationship,
        context=str(data.get("context", "")).strip()[:500],
        source="llm", confidence=0.85,
    )


class LLMExtractor:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set. Please add it to your .env file.")
        genai.configure(api_key=GEMINI_API_KEY)
        self._model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=_SYSTEM_PROMPT,
            generation_config=genai.GenerationConfig(
                temperature=LLM_TEMPERATURE,
                response_mime_type="application/json",
            ),
        )

    def _call_with_retry(self, prompt: str) -> str:
        delay = LLM_RETRY_DELAY
        for attempt in range(1, LLM_MAX_RETRIES + 1):
            try:
                return self._model.generate_content(prompt).text
            except Exception as exc:
                if attempt == LLM_MAX_RETRIES:
                    raise
                time.sleep(delay * 2 if ("429" in str(exc) or "quota" in str(exc).lower()) else 1)
                delay *= 2

    def extract(self, pages: list[PageText]) -> list[Reference]:
        chunks = PDFParser().get_chunks(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        references: list[Reference] = []
        seen_ids: set[str] = set()
        for chunk in chunks:
            try:
                raw = self._call_with_retry(_build_user_prompt(chunk))
            except Exception:
                continue
            for item in _parse_llm_output(raw):
                ref = _dict_to_reference(item)
                if ref is None:
                    continue
                norm = ref.ref_id.lower()
                if norm in seen_ids:
                    for existing in references:
                        if existing.ref_id.lower() == norm:
                            existing.pages = sorted(set(existing.pages + ref.pages))
                            break
                else:
                    seen_ids.add(norm)
                    references.append(ref)
        return references
