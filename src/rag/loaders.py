"""
Document loaders for the RAG ingestion pipeline.
Supports .docx, .pdf, .txt, .md — extracts plain text, one loader per format.
"""
from pathlib import Path


def load_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    # Tables often hold structured FAQ/eligibility data — include them as
    # pipe-separated rows so the chunker/embedder still sees the content.
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def load_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


_LOADERS = {
    ".docx": load_docx,
    ".pdf":  load_pdf,
    ".txt":  load_text,
    ".md":   load_text,
}

SUPPORTED_EXTENSIONS = tuple(_LOADERS.keys())


def load_document(path: Path) -> str:
    """Dispatch to the right loader based on file extension."""
    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader(path)
