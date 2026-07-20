import re
from rapidfuzz import fuzz
from typing import Dict, List, Tuple
from src.core.transliterate import normalize_for_matching

KB_CONFIDENCE_THRESHOLD = 0.45

# Generic connector/filler words — used only to measure how "specific" a
# query is (see _content_word_count), NOT as an input to fuzzy scoring.
# Stripping these before scoring was tried and made things worse: short
# queries like "pause sip" then match many FAQ entries at a perfect 1.0
# (token_set_ratio treats "all my words are present" as a full match
# regardless of extra context in the example), which broke previously
# well-working matches like "how do i pause my sip".
_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
    "can", "could", "will", "would", "shall", "should", "may", "might",
    "do", "does", "did", "have", "has", "had",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours",
    "with", "for", "of", "to", "in", "on", "at", "by", "about", "and", "or",
    "help", "please", "hi", "hello", "hey", "tell", "know", "want",
    # Hinglish equivalents
    "mera", "meri", "mujhe", "mujhko", "aap", "aapka", "aapki", "aapke",
    "hai", "hain", "ho", "hoga", "karo", "karna", "kar", "kijiye", "chahiye",
    "batao", "bataiye",
}

# If the top-1 and top-2 scores are this close AND top-1 itself isn't a
# strong match, treat it as ambiguous — a razor-thin win between two
# middling scores isn't a confident answer. A small margin alone isn't
# enough to flag ambiguity though: this FAQ set has many same-topic
# sub-variants ("SIP Pause — what", "SIP Pause — duration") that legitimately
# score close together for a clear query like "how do i pause my sip"
# (confirmed live: margin 0.042, top1 0.875) — that's a confident pause
# match, not an ambiguous one, so KB_HIGH_CONFIDENCE bypasses the margin
# check when top-1 is strong enough on its own.
KB_AMBIGUITY_MARGIN = 0.10
KB_HIGH_CONFIDENCE = 0.80
# Below this margin it's a near-exact tie regardless of how high top-1 is —
# e.g. "what is sip" scored 1.0 against BOTH "what is SIP pause" and "what
# is SIP cancel" (genuinely ambiguous — the query doesn't say which).
KB_TIE_EPSILON = 0.02

# A query with this few content words (after stripping fillers) is too
# generic to confidently pin to one specific FAQ regardless of fuzzy score —
# e.g. "can you help me with my sip" reduces to just {"sip"}, which
# incidentally scores highest against "SIP Pause" purely because of shared
# filler words, not because it's actually asking about pausing.
MIN_CONTENT_WORDS_FOR_CONFIDENT_MATCH = 2


def _content_word_count(text: str) -> int:
    tokens = re.findall(r"[a-z0-9]+", normalize_for_matching(text).lower())
    return len([t for t in tokens if t not in _STOPWORDS])


class FAQRouter:
    def __init__(self, faqs: list):
        self.faqs = faqs

    def _score_all(self, user_text: str) -> List[Tuple[dict, float]]:
        ut = normalize_for_matching(user_text)
        scored = []
        for f in self.faqs:
            best = max(
                (fuzz.token_set_ratio(ut, ex.lower()) / 100.0
                 for ex in f.get("examples", [])),
                default=0.0,
            )
            if best >= KB_CONFIDENCE_THRESHOLD:
                scored.append((f, best))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def get_kb_context(self, user_text: str, k: int = 2) -> List[Dict]:
        """
        Score KB entries against user_text and return top-k above threshold.
        Transliterates Devanagari to Roman before matching so Hindi speech
        ("सिप पॉज़ क्या है") matches Hinglish examples ("sip pause kya hai").
        """
        scored = self._score_all(user_text)
        return [
            {
                "faq_id":   f.get("faq_id", ""),
                "question": f.get("title", ""),
                "answer":   f.get("answer", ""),
            }
            for f, _ in scored[:k]
        ]

    def is_ambiguous(self, user_text: str) -> bool:
        """
        True when the query is too vague to confidently route to one FAQ —
        either because it has too few real content words ("help with my
        sip" — could mean pause, cancel, status, anything), or because the
        top match doesn't clearly beat the runner-up. Callers should have
        the bot ask a clarifying question rather than confidently answering
        from the top pick.
        """
        if _content_word_count(user_text) < MIN_CONTENT_WORDS_FOR_CONFIDENT_MATCH:
            return True
        scored = self._score_all(user_text)
        if len(scored) < 2:
            return False
        top1, top2 = scored[0][1], scored[1][1]
        margin = top1 - top2
        if margin < KB_TIE_EPSILON:
            return True   # near-exact tie, regardless of top1's absolute score
        return top1 < KB_HIGH_CONFIDENCE and margin < KB_AMBIGUITY_MARGIN

    def get_topic_titles(self, user_text: str, k: int = 4) -> List[str]:
        """Titles only (no answers) for the ambiguous-query clarifying-question prompt."""
        scored = self._score_all(user_text)
        return [f.get("title", "") for f, _ in scored[:k]]

    def format_hit(self, h: Dict) -> str:
        """
        Render one get_kb_context() hit as a line for the LLM prompt.
        A separate method (rather than inlining this in orchestrator.py) so
        KB_PROVIDER=json/rag can be swapped without the orchestrator needing
        to know each provider's hit-dict shape — RAGRetriever implements the
        same method for its own (differently-shaped) hits.
        """
        return f"  [{h['faq_id']}] Q: {h['question']}\n  A: {h['answer']}"
