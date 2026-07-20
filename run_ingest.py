"""
Builds/rebuilds the local RAG index from documents in data/kb_docs/.
Run this after adding, removing, or editing any source document.
"""
from dotenv import load_dotenv
load_dotenv()   # picks up HF_HUB_OFFLINE and other settings from .env

from src.rag.ingest import ingest

if __name__ == "__main__":
    ingest()
