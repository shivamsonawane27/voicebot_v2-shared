"""
RAG retriever — queries the ChromaDB store built by ingest.py.

Interface deliberately mirrors src/faq/router.py's FAQRouter so it can slot
into the orchestrator the same way.
"""
import re
from typing import Dict, List

from src.rag.ingest import EMBEDDING_MODEL, COLLECTION_NAME

# IMPORTANT: this is Chroma's default distance space (squared L2), NOT raw
# cosine distance — Chroma defaults to squared-L2 for a collection created
# without an explicit `metadata={"hnsw:space": "cosine"}` (see ingest.py's
# _get_chroma_collection, which doesn't set this). For normalized
# embeddings, squared-L2 = 2 * (1 - cosine_similarity) = 2 * cosine_distance
# — exactly double what you'd compute by hand with `1 - (a @ b)`. Confirmed
# directly against this collection's real output before setting the number
# below; don't recalibrate this threshold from a hand-rolled cosine-distance
# script without doubling it first.
#
# LaBSE's distance distribution is NOT comparable to e5-base's (the previous
# model here used ~0.25-0.45 on this same squared-L2 scale for correct
# matches). LaBSE's correct-match distances measured directly against this
# project's real KB ranged ~0.92-1.45 across English/Hindi/Marathi/Gujarati/
# Bengali queries — and that range OVERLAPS with the only two negative-
# control samples tested (off-topic "what's the weather" queries, both
# landing at ~1.35, inside the correct-match range). With just two negative
# examples there isn't enough data to place a threshold that's cleanly safe
# on both sides. 1.30 below is a deliberately conservative choice: it keeps
# every SIP-pause/-cancel hit tested (all <=1.30) and correctly rejects both
# negative controls (both >1.30), at the cost of missing one real "Download
# Centre" query (1.374, just above the cutoff) — a miss falls back to
# handoff (a safe failure mode), which is preferable to the LLM confidently
# answering an off-topic question, per the "ALWAYS use KB_CONTEXT"
# instruction in llm_json_instructions.txt. Test with more real queries
# (both topics and negatives) via test_rag.py before trusting this fully.
RAG_DISTANCE_THRESHOLD = 1.30

# Same stopword-based vagueness gate used in src/faq/router.py. Score-margin
# based ambiguity detection (comparing top-1 vs top-2 distance, the fuzzy-
# matcher's approach) does NOT transport to embeddings: confirmed live that
# a specific, clearly-answerable query ("how to pause an SIP") and genuinely
# vague queries ("what is SIP", "help me with my SIP") produced the SAME
# tightly-clustered top-k distance pattern (margins of ~0.03-0.06 in both
# cases) — multiple chunks from the same document are just naturally similar
# to each other, so a small margin doesn't mean the query is ambiguous, it's
# normal. The content-word count is a much more reliable signal: it looks at
# the QUERY itself, not at how the embedding space happens to score.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
    "can", "could", "will", "would", "shall", "should", "may", "might",
    "do", "does", "did", "have", "has", "had",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours",
    "with", "for", "of", "to", "in", "on", "at", "by", "about", "and", "or",
    "help", "please", "hi", "hello", "hey", "tell", "know", "want",
    "mera", "meri", "mujhe", "mujhko", "aap", "aapka", "aapki", "aapke",
    "hai", "hain", "ho", "hoga", "karo", "karna", "kar", "kijiye", "chahiye",
    "batao", "bataiye",
}
MIN_CONTENT_WORDS_FOR_CONFIDENT_MATCH = 2


def _content_word_count(text: str) -> int:
    # \w is Unicode-aware in Python 3 str patterns — matches Devanagari/
    # Gujarati/Bengali/etc. letters too, not just ASCII. A plain [a-z0-9]+
    # regex here would count ZERO content words for any query written
    # entirely in a non-Latin script, permanently forcing is_ambiguous()
    # to True for those queries regardless of how confident the actual
    # embedding match is — harmless with a weak cross-lingual embedder
    # (which rarely found real hits for such queries anyway) but a real
    # problem once the embedder actually retrieves them correctly.
    tokens = re.findall(r"\w+", text.lower())
    return len([t for t in tokens if t not in _STOPWORDS and len(t) > 1])


class RAGRetriever:
    def __init__(self, store_dir: str = "./data/rag_store"):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBEDDING_MODEL)
        client = chromadb.PersistentClient(path=store_dir)
        try:
            self.collection = client.get_collection(COLLECTION_NAME)
        except Exception:
            self.collection = None   # no index built yet — run_ingest.py first

    @property
    def is_ready(self) -> bool:
        return self.collection is not None and self.collection.count() > 0

    def _query(self, user_text: str, k: int):
        if not self.is_ready:
            return None
        query_emb = self.model.encode([user_text], normalize_embeddings=True)
        return self.collection.query(
            query_embeddings=query_emb.tolist(),
            n_results=k,
        )

    def get_kb_context(self, user_text: str, k: int = 3) -> List[Dict]:
        """Top-k chunks below the distance threshold, closest first."""
        result = self._query(user_text, k)
        if result is None or not result["documents"][0]:
            return []
        hits = []
        for doc_id, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            if dist <= RAG_DISTANCE_THRESHOLD:
                hits.append({
                    # Chroma's own document id (source::chunk_index, set at
                    # ingest time — see ingest.py's all_ids) — a real,
                    # stable identifier, unlike asking the LLM to invent a
                    # plausible-looking faq_id from the chunk text alone.
                    "faq_id": doc_id,
                    "source": meta.get("source", ""),
                    "text": doc,
                    "distance": dist,
                })
        return hits

    def is_ambiguous(self, user_text: str) -> bool:
        """
        True when the query is too vague to confidently answer from — either
        it has too few real content words ("help with my SIP" could mean
        pause, cancel, status, anything), or nothing crosses the confidence
        threshold at all. Does NOT use top1-vs-top2 score margin — see the
        module-level comment on why that doesn't work for embeddings here.
        """
        if _content_word_count(user_text) < MIN_CONTENT_WORDS_FOR_CONFIDENT_MATCH:
            return True
        result = self._query(user_text, k=1)
        if result is None or not result["documents"][0]:
            return True
        distances = result["distances"][0]
        return not distances or distances[0] > RAG_DISTANCE_THRESHOLD

    def get_topic_titles(self, user_text: str, k: int = 4) -> List[str]:
        """
        Best-effort "topic" list for the ambiguous-query clarifying-question
        prompt. Raw chunks don't have curated titles the way FAQRouter's
        FAQ entries do, so this falls back to distinct source filenames —
        good enough to let the LLM say "are you asking about X or Y" when
        each topic lives in its own document.
        """
        result = self._query(user_text, k=max(k, 4))
        if result is None or not result["documents"][0]:
            return []
        seen = []
        for meta in result["metadatas"][0]:
            source = meta.get("source", "")
            if source and source not in seen:
                seen.append(source)
            if len(seen) >= k:
                break
        return seen

    def format_hit(self, h: Dict) -> str:
        """Render one get_kb_context() hit as a line for the LLM prompt."""
        return f"  [source: {h['source']}]\n  {h['text']}"
