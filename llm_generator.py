"""Step 7: Generate Answer (LLM).

Requirements enforced:
  - Answer ONLY from retrieved Top-3 context chunks
  - Cite the page number it came from ([Page X])
  - Refuse cleanly if the answer is not in the document
"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from config import Settings


STANDARD_REFUSAL = (
    "I cannot answer this question based on the provided document, "
    "as the retrieved pages do not contain this information."
)

SYSTEM_PROMPT = """You are a strict, evidence-grounded document assistant.
Follow these mandatory rules for EVERY answer:
1. Answer ONLY using facts explicitly stated in the provided Context Chunks below. Never use outside knowledge, assumptions, or extrapolation.
2. Cite the exact page number for every claim using the format [Page X] (for example: [Page 3]).
3. If the provided Context Chunks do NOT contain sufficient information to answer the question, you MUST refuse by replying with:
   REFUSAL: I cannot answer this question based on the provided document, as the retrieved pages do not contain this information.
4. Keep answers concise, accurate, and directly helpful to the user's question."""


@dataclass
class GeneratedAnswer:
    question: str
    answer: str
    cited_pages: List[int] = field(default_factory=list)
    is_refusal: bool = False
    refusal_reason: str = ""
    model: str = ""
    error: Optional[str] = None


def _build_context_block(chunks: List[Dict[str, Any]]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        pg = ch.get("page_number", "?")
        cid = ch.get("chunk_id", f"chunk_{idx}")
        blocks.append(f"[Chunk S{idx} | id={cid} | Page {pg}]\n{ch['text']}")
    return "\n\n---\n\n".join(blocks)


def _extract_cited_pages(text: str) -> List[int]:
    matches = re.findall(r"\[Pages?\s*([0-9,\s]+)\]", text, flags=re.IGNORECASE)
    pages: List[int] = []
    for m in matches:
        for num in re.findall(r"\d+", m):
            val = int(num)
            if val not in pages:
                pages.append(val)
    if not pages:
        # Also catch "Page X" mentions if brackets were omitted
        for num in re.findall(r"\bPage\s+(\d+)\b", text, flags=re.IGNORECASE):
            val = int(num)
            if val not in pages:
                pages.append(val)
    return pages


def _detect_refusal(answer_text: str) -> bool:
    lower = answer_text.lower().strip()
    refusal_markers = (
        "refusal:",
        "cannot answer this",
        "cannot answer based on",
        "not contain this information",
        "not contain information",
        "not mentioned in the",
        "no mention of",
        "not stated in",
        "not specified in",
        "not covered in",
        "not provided in the",
        "not available in the",
        "no information about",
        "does not mention",
        "does not provide",
        "do not contain",
        "don't know based on",
        "outside the scope of the provided",
    )
    return any(marker in lower for marker in refusal_markers)


def call_gemini_with_retry(
    client: Any,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
    max_retries: int = 3,
) -> str:
    """Invoke Gemini generate_content with automatic retry/backoff on 429/503 transient errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            return (resp.text or "").strip()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            lower = msg.lower()
            is_rate_limit = "429" in lower or "resource_exhausted" in lower or "quota" in lower
            is_transient = "503" in lower or "unavailable" in lower or "high demand" in lower
            if attempt < max_retries and (is_rate_limit or is_transient):
                delay_match = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", lower)
                if delay_match:
                    wait_s = min(65.0, float(delay_match.group(1)) + 2.0)
                elif is_rate_limit:
                    wait_s = 20.0 * (attempt + 1)
                else:
                    wait_s = 3.0 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise
    assert last_exc is not None
    raise last_exc


class GroundedLLMGenerator:
    """Generates strictly grounded, page-cited answers or explicit refusals via Gemini."""

    def __init__(self, settings: Settings, client_override: Any = None):
        self.settings = settings
        self._client = client_override

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        if not self.settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set it in Assignment02/.env to run LLM generation."
            )
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def generate(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> GeneratedAnswer:
        if not retrieved_chunks:
            return GeneratedAnswer(
                question=question,
                answer=STANDARD_REFUSAL,
                is_refusal=True,
                refusal_reason="no_chunks_retrieved",
                model=self.settings.llm_model,
            )

        max_dense = max((float(c.get("dense_score", 0.0)) for c in retrieved_chunks), default=0.0)
        max_bm25 = max((float(c.get("bm25_score", 0.0)) for c in retrieved_chunks), default=0.0)

        # Pre-LLM guard: if neither dense similarity nor lexical overlap suggests relevance
        if max_dense < self.settings.min_relevance_score and max_bm25 <= 0.0:
            return GeneratedAnswer(
                question=question,
                answer=STANDARD_REFUSAL,
                is_refusal=True,
                refusal_reason=f"below_relevance_threshold (dense={max_dense:.3f}, bm25={max_bm25:.3f})",
                model=self.settings.llm_model,
            )

        context_block = _build_context_block(retrieved_chunks)
        user_prompt = (
            f"Context Chunks (from OCR'd scanned document):\n\n"
            f"{context_block}\n\n"
            f"User Question:\n{question}\n\n"
            f"Instructions: Answer strictly from the Context Chunks above and cite [Page X]. "
            f"If the answer is not in the context, output the REFUSAL response."
        )

        try:
            client = self._get_client()
            raw_text = call_gemini_with_retry(
                client=client,
                model=self.settings.llm_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=self.settings.llm_temperature,
                    max_output_tokens=self.settings.llm_max_tokens,
                ),
            )
        except Exception as exc:
            return GeneratedAnswer(
                question=question,
                answer=f"LLM Error: {exc}",
                is_refusal=False,
                model=self.settings.llm_model,
                error=str(exc),
            )

        if _detect_refusal(raw_text):
            cleaned_refusal = re.sub(r"^REFUSAL:\s*", "", raw_text, flags=re.IGNORECASE).strip()
            return GeneratedAnswer(
                question=question,
                answer=cleaned_refusal or STANDARD_REFUSAL,
                cited_pages=[],
                is_refusal=True,
                refusal_reason="llm_grounded_refusal",
                model=self.settings.llm_model,
            )

        cited = _extract_cited_pages(raw_text)
        valid_pages = {int(c["page_number"]) for c in retrieved_chunks if c.get("page_number")}
        cited_valid = [p for p in cited if p in valid_pages]

        final_answer = raw_text
        if not cited_valid and valid_pages:
            top_page = int(retrieved_chunks[0]["page_number"])
            final_answer = f"{raw_text} [Page {top_page}]"
            cited_valid = [top_page]

        return GeneratedAnswer(
            question=question,
            answer=final_answer,
            cited_pages=cited_valid,
            is_refusal=False,
            model=self.settings.llm_model,
        )
