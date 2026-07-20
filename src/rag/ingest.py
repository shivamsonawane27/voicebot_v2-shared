"""
RAG ingestion pipeline: data/kb_docs/*.{docx,pdf,txt,md} → chunked, embedded,
persisted to a local ChromaDB store (data/rag_store/).

Run via: python run_ingest.py

Embedding model is cross-lingual (LaBSE) deliberately — source docs are
expected to be English, but customer queries arrive in Hindi/Marathi/
Gujarati/Bengali/etc. via STT, sometimes fully in native script (not
Hinglish/code-mixed). A plain English-only embedder would NOT bridge that
gap. LaBSE (Language-agnostic BERT Sentence Embedding) is trained on a
translation-pair ranking objective specifically so a sentence and its
translation land close together in vector space — benchmarked directly
against intfloat/multilingual-e5-base (the previous model here) and two
other candidates (MiniLM, IBM Granite-97m) across English/Hindi/Marathi/
Gujarati/Bengali queries against this project's real KB content: LaBSE won
on accuracy in every language tested (16/18 vs e5-base's 12/18) and was
also faster at query time. No "query: "/"passage: " prefix convention here
(that's e5-specific) — LaBSE embeds text as-is.
"""
import sys
from pathlib import Path
from typing import List

from src.rag.loaders import load_document, SUPPORTED_EXTENSIONS
from src.rag.chunker import chunk_text

EMBEDDING_MODEL = "sentence-transformers/LaBSE"
COLLECTION_NAME = "kb_docs"


def _get_chroma_collection(store_dir: str):
    import chromadb
    client = chromadb.PersistentClient(path=store_dir)
    # Fresh collection each ingest run — simplest way to guarantee stale
    # chunks from a deleted/renamed source doc don't linger in the index.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return client.create_collection(COLLECTION_NAME)


def ingest(
    docs_dir: str = "./data/kb_docs",
    store_dir: str = "./data/rag_store",
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> int:
    from sentence_transformers import SentenceTransformer

    docs_path = Path(docs_dir)
    files = [
        p for p in sorted(docs_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and p.stem.lower() != "readme"
    ]
    if not files:
        print(f"[ingest] No supported files found in {docs_dir} "
              f"(looking for {', '.join(SUPPORTED_EXTENSIONS)})")
        return 0

    print(f"[ingest] Loading embedding model {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    all_texts: List[str] = []        # stored as the document, returned as KB_CONTEXT
    all_embed_texts: List[str] = []  # what actually gets embedded (question, if detected)
    all_ids: List[str] = []
    all_metadatas: List[dict] = []

    for fpath in files:
        try:
            text = load_document(fpath)
        except Exception as e:
            print(f"[ingest]  ✗ {fpath.name} — failed to load: {e}")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
        if not chunks:
            print(f"[ingest]  ✗ {fpath.name} — no extractable text")
            continue

        for i, chunk in enumerate(chunks):
            all_texts.append(chunk["text"])
            all_embed_texts.append(chunk["embed_text"])
            all_ids.append(f"{fpath.name}::{i}")
            all_metadatas.append({"source": fpath.name, "chunk_index": i})

        print(f"[ingest]  ✓ {fpath.name} — {len(chunks)} chunks")

    if not all_texts:
        print("[ingest] Nothing to index.")
        return 0

    print(f"[ingest] Embedding {len(all_texts)} chunks...")
    embeddings = model.encode(all_embed_texts, show_progress_bar=True, normalize_embeddings=True)

    collection = _get_chroma_collection(store_dir)
    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_texts,
        metadatas=all_metadatas,
    )

    print(f"[ingest] Done — {len(all_texts)} chunks from {len(files)} files "
          f"indexed to {store_dir}")
    return len(all_texts)


if __name__ == "__main__":
    ingest()
