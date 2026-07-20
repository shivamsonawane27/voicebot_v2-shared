"""
Standalone RAG retrieval test — query the local index directly without
running the full voice bot. Run python run_ingest.py first.

Usage:
    python test_rag.py                        # interactive prompt loop
    python test_rag.py "sip pause kya hai"     # single query
"""
import sys
from dotenv import load_dotenv
load_dotenv()   # picks up HF_HUB_OFFLINE and other settings from .env

from src.rag.retriever import RAGRetriever


def print_result(retriever: RAGRetriever, query: str):
    print(f"\nQuery: {query!r}")
    if retriever.is_ambiguous(query):
        print("  -> AMBIGUOUS / no confident match")
    hits = retriever.get_kb_context(query, k=3)
    if not hits:
        print("  (no hits above threshold)")
    for h in hits:
        preview = h["text"][:200].replace("\n", " ")
        print(f"  [{h['distance']:.3f}] ({h['source']}) {preview}...")


def main():
    retriever = RAGRetriever()
    if not retriever.is_ready:
        print("No RAG index found or index is empty. Run: python run_ingest.py")
        return

    if len(sys.argv) > 1:
        print_result(retriever, " ".join(sys.argv[1:]))
        return

    print("RAG test — type a query, empty line to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print_result(retriever, q)


if __name__ == "__main__":
    main()
