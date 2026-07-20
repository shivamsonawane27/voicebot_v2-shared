"""
Paragraph-aware chunking for the RAG pipeline.

Splits on blank-line paragraph boundaries first (keeps a numbered procedure
or an eligibility table row together), then packs paragraphs into
~chunk_size-character chunks with overlap, only falling back to a hard
character split for a single paragraph that's larger than chunk_size on its
own (rare — e.g. a long unbroken policy clause).

Returns dicts {"text": ..., "embed_text": ...} rather than plain strings —
see the module-level comment below on why embed_text sometimes differs from
text (FAQ question/answer separation).
"""
import re
from typing import Dict, List, Optional

# pypdf's page.extract_text() (see loaders.load_pdf) returns a whole page as
# ONE string with no blank lines between questions, so a page holding many
# numbered FAQ items ("1. Question? a. Answer. 2. Question? a. Answer...")
# used to fall straight into the oversized-paragraph hard-split below —
# slicing by raw character offset with no regard for word or question
# boundaries. Confirmed live on data/kb_docs/CE FAQs - Updated.pdf: this
# chopped mid-word ("...activate Mutu" | "al Fund Distributor...") and
# blended 3-4 unrelated Q&As into one chunk. This regex splits each
# paragraph on numbered-question starts ("12. " followed by a capital
# letter) BEFORE packing, so a mid-page FAQ list still gets one paragraph
# per question. Doesn't fire on decimals ("2.5%") — no space after the dot
# — or on the doc's own "a./o./i./ii." sub-bullets, which don't match \d+.
_FAQ_QUESTION_BOUNDARY = re.compile(r'(?=(?<!\d)\d{1,2}\.\s(?=[A-Z]))')

# Pulls just the question sentence out of a "12. Question text? a. Answer..."
# unit. Confirmed live this matters a lot, not just for tidiness: embedding
# the blended question+answer text for "Why do I need to eSign the
# contract? As a Mutual Fund Distributor, signing the contract is a
# mandatory step..." scored 1.650 distance against the query "what is
# eSign" (threshold 1.30 — a miss). Embedding the question alone ("Why do I
# need to eSign the contract?") for the exact same query scored 0.963 (a
# clear hit) — LaBSE (and embedders generally) match a question-shaped
# query far better against another question than against a question
# blended with its longer, differently-phrased answer. The full text
# (question+answer) is still what gets stored/returned as KB_CONTEXT for
# the LLM to answer from — only the embedding target changes.
_QUESTION_TEXT = re.compile(r'^\d{1,2}\.\s*(.*?\?)', re.DOTALL)
_LEADING_JUNK = re.compile(r'^[\s.]+')


def _split_faq_questions(paragraph: str) -> List[str]:
    return [p.strip() for p in _FAQ_QUESTION_BOUNDARY.split(paragraph) if p.strip()]


def _is_faq_unit(text: str) -> bool:
    return bool(re.match(r'^\d{1,2}\.\s', text))


def _extract_question(text: str) -> Optional[str]:
    m = _QUESTION_TEXT.match(text)
    if not m:
        return None
    q = _LEADING_JUNK.sub('', m.group(1)).strip()
    return q or None


def _make_chunk(text: str) -> Dict[str, str]:
    question = _extract_question(text)
    return {"text": text, "embed_text": question or text}


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[Dict[str, str]]:
    raw_paragraphs = []
    for blob in text.split("\n\n"):
        blob = blob.strip()
        if blob:
            raw_paragraphs.extend(_split_faq_questions(blob))
    if not raw_paragraphs:
        return []

    chunks: List[Dict[str, str]] = []
    current: List[str] = []
    current_len = 0

    def flush():
        if current:
            chunks.append(_make_chunk("\n\n".join(current).strip()))

    for para in raw_paragraphs:
        if len(para) > chunk_size:
            # Single paragraph too big on its own — flush what we have,
            # then hard-split this paragraph with overlap.
            flush()
            current, current_len = [], 0
            start = 0
            while start < len(para):
                end = start + chunk_size
                piece = para[start:end].strip()
                if piece:
                    chunks.append(_make_chunk(piece))
                start = end - overlap
            continue

        # A detected FAQ question is a complete, self-contained unit — never
        # merge it with a neighboring question (that's exactly the blending
        # that hurt retrieval, see module comment above). Non-FAQ prose
        # paragraphs (e.g. the doc's intro blurb) still get packed together
        # up to chunk_size as before.
        if _is_faq_unit(para):
            flush()
            current, current_len = [], 0
            chunks.append(_make_chunk(para))
            continue

        if current_len + len(para) + 2 > chunk_size and current:
            flush()
            # Start next chunk with overlap: carry the tail of the previous
            # chunk forward so a concept split across paragraphs isn't lost
            # at the boundary.
            tail = "\n\n".join(current)[-overlap:]
            current = [tail] if tail.strip() else []
            current_len = len(tail)

        current.append(para)
        current_len += len(para) + 2

    flush()
    return [c for c in chunks if c["text"]]
