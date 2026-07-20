"""
OrchestratorV2 — KB-only, no script_blocks.

Per-turn flow:
  1. Record utterance
  2. STT → transcript + detected language
  3. Update TTS language
  4. KB router (FAQRouter or RAGRetriever, see KB_PROVIDER in .env) → top
     matches injected into LLM prompt
  5. LLM → intent + natural language response in user's language
  6. TTS → speak response
"""
import time
import queue
import random
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from rich.console import Console
from rich.rule import Rule

from src.core.state import ConversationState
from src.core.utils import read_text, safe_json_loads
from src.context.template import render_template
from src.core.handover import transfer
from src.core.summariser import ConversationSummariser
from src.core.logger import EventLogger
from src.analytics.transcript import ConversationTranscript
from src.analytics.analytics import ConversationAnalytics
from src.core.audio_mixer import load_sfx_clips, mix_background, load_single_clip, AmbientLoopPlayer

console = Console()

LANG_DISPLAY = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
}

# Substring-matched against the customer's message to skip playing a filler —
# a "let me check that for you..." filler before a closing remark or plain
# acknowledgement sounds obviously wrong (there's nothing to check). This is
# a fast heuristic gate BEFORE the LLM call, not a replacement for the LLM's
# own intent classification (see end_call/smalltalk rules in
# llm_json_instructions.txt, which these overlap with intentionally).
NO_FILLER_PATTERNS = [
    # English — closing / plain acknowledgement
    "that's it", "thats it", "that's all", "thats all", "no that's all",
    "nothing else", "i don't need anything else", "i dont need anything else",
    "no thanks", "no thank you", "thank you", "thanks", "bye", "goodbye",
    "okay", "ok", "alright", "got it", "sounds good", "no i'm good", "no im good",
    # Hindi/Hinglish
    "bas itna hi", "kuch nahi chahiye", "theek hai bye", "dhanyavad", "shukriya",
    "nahi chahiye", "theek hai", "bas",
]


def _should_skip_filler(user_text: str) -> bool:
    t = user_text.strip().lower()
    return any(p in t for p in NO_FILLER_PATTERNS)


class OrchestratorV2:
    def __init__(
        self,
        audio,
        stt,
        llm,
        tts,
        router,   # FAQRouter or RAGRetriever — selected by KB_PROVIDER in .env
        system_prompt_path: str,
        llm_json_instructions_path: str,
        customer_context: Dict[str, Any],
        logger: EventLogger,
        greeting_prompt_path: str = "./config/prompts/greeting.txt",
        llm_max_words: int = 50,
        llm_context_turns: int = 5,
        kb_top_k: int = 2,
        summarise_every: int = 3,
        silence_timeout_sec: int = 8,
        silence_max_prompts: int = 2,
        llm_tts_streaming: bool = False,
        event_sink=None,   # optional callable(type, data) for browser events
        transcript: Optional[ConversationTranscript] = None,
        analytics: Optional[ConversationAnalytics] = None,
        fallback_on_stt_error: bool = True,
        fallback_on_llm_error: bool = True,
        fallback_on_tts_error: bool = True,
        enable_fillers: bool = True,
        filler_probability: float = 0.4,
        filler_phrases_path: str = "./config/filler_phrases.json",
        system_messages_path: str = "./config/system_messages.json",
        jargon_glossary_path: str = "./config/jargon_glossary.json",
        typing_sfx_dir: str = "./data/sfx/typing",
        typing_sfx_volume: float = 0.07,
        ambient_noise_path: str = "",
        ambient_noise_volume: float = 0.03,
    ):
        self.audio = audio
        self.stt   = stt
        self.llm   = llm
        self.tts   = tts

        self.router = router
        self.logger = logger
        self.state  = ConversationState()

        self.transcript = transcript
        self.analytics  = analytics

        self.system_prompt         = render_template(read_text(system_prompt_path), customer_context or {})
        self.llm_json_instructions  = read_text(llm_json_instructions_path)
        # Build greeting context — customer_name_greeting is " Shivam" if known, "" if unknown
        _ctx = customer_context or {}
        _name = (_ctx.get("customer_name") or "").strip()
        _greeting_ctx = {**_ctx, "customer_name_greeting": f" {_name}" if _name else ""}
        _raw_greeting = render_template(read_text(greeting_prompt_path), _greeting_ctx)
        # Strip any remaining unresolved {placeholders} so they never reach TTS
        import re as _re
        self.greeting = _re.sub(r'\{[^}]+\}', '', _raw_greeting).strip()
        self.llm_max_words          = llm_max_words
        self.llm_context_turns      = llm_context_turns
        self.kb_top_k               = kb_top_k
        self.summariser             = ConversationSummariser(llm, summarise_every=summarise_every)
        # Detect mode — streaming STT has a different run loop.
        # Any STT provider exposing start()/send_audio()/stop() + on_utterance
        # is treated as streaming, so new providers plug in without touching
        # this check (see stt_deepgram.DeepgramStreamingSTT, stt_sarvam.SarvamStreamingSTT).
        self._streaming_mode = (
            hasattr(stt, "start") and hasattr(stt, "send_audio") and hasattr(stt, "stop")
        )
        self.silence_timeout_sec    = silence_timeout_sec
        self.silence_max_prompts    = silence_max_prompts
        self.llm_tts_streaming      = llm_tts_streaming
        self._event_sink             = event_sink
        self.customer_context     = customer_context or {}

        self.fallback_on_stt_error = fallback_on_stt_error
        self.fallback_on_llm_error = fallback_on_llm_error
        self.fallback_on_tts_error = fallback_on_tts_error

        self.enable_fillers    = enable_fillers
        self.filler_probability = filler_probability
        self.filler_phrases    = self._load_filler_phrases(filler_phrases_path)
        self.system_messages   = self._load_system_messages(system_messages_path)
        self._jargon_terms, self._jargon_prompt_block, self._jargon_regex_pairs = \
            self._load_jargon_glossary(jargon_glossary_path)
        self.typing_sfx_volume = typing_sfx_volume
        self.typing_sfx_clips  = load_sfx_clips(typing_sfx_dir, console=console)
        if self.typing_sfx_clips:
            console.print(f"[cyan]  Filler SFX → {len(self.typing_sfx_clips)} clip(s) from {typing_sfx_dir}[/cyan]")

        # Ambient office-noise loop — separate dedicated audio stream, not
        # mixed into individual TTS clips like typing SFX, since it needs
        # to keep playing continuously through silence/listening periods
        # too, not just while the bot is speaking.
        self.ambient_player = None
        ambient_pcm = load_single_clip(ambient_noise_path, console=console)
        if ambient_pcm:
            self.ambient_player = AmbientLoopPlayer(ambient_pcm, volume=ambient_noise_volume)
            console.print(f"[cyan]  Ambient noise → {ambient_noise_path} (volume={ambient_noise_volume})[/cyan]")

        self._current_language = "en-IN"
        self._last_kb_state = "none"   # set in _prepare_kb_context: "grounded" | "ambiguous" | "none" | "skipped"
        self._last_kb_top_faq_id = None

        self._latency_totals = {
            "stt": 0.0, "llm": 0.0,
            "tts_first_chunk": 0.0, "tts_playback": 0.0, "total": 0.0,
        }
        self._turn_count = 0

    def _emit(self, event_type: str, data: dict):
        """Send event to browser frontend if event_sink is set."""
        if self._event_sink:
            try:
                self._event_sink(event_type, data)
            except Exception:
                pass

    # ─────────────────────────────────────────────────────────────────────────
    # Language
    # ─────────────────────────────────────────────────────────────────────────

    def _update_language(self, detected: str):
        if detected == self._current_language:
            return
        prev = LANG_DISPLAY.get(self._current_language, self._current_language)
        curr = LANG_DISPLAY.get(detected, detected)
        console.print(f"  [dim]🌐 Language: {prev} → {curr}[/dim]")
        self._current_language = detected
        if hasattr(self.tts, "set_language"):
            self.tts.set_language(detected)

    # ─────────────────────────────────────────────────────────────────────────
    # Live fillers — spoken via TTS each turn (not pre-cached), in whatever
    # language the customer just used, looping to a fresh phrase if the LLM
    # is still working. (An earlier version pre-synthesized one clip at
    # startup and reused it for the whole call, frozen in one language/
    # accent — that approach was removed in favor of this one.)
    # ─────────────────────────────────────────────────────────────────────────

    def _load_filler_phrases(self, path: str) -> Dict[str, List[str]]:
        import json
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if not k.startswith("_") and v}
        except Exception as e:
            console.print(f"[yellow]  Warning: couldn't load filler phrases from {path}: {e} "
                          f"— falling back to a minimal built-in set[/yellow]")
            return {"en-IN": ["Sure, let me check that for you.", "One moment please."]}

    def _load_system_messages(self, path: str) -> Dict[str, Dict[str, List[str]]]:
        """
        Loads config/system_messages.json — per-language phrasing variants
        for the small set of hardcoded bot utterances (silence prompts,
        fallback, handoff confirm/decline) that aren't LLM-generated.
        """
        import json
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return {k: v for k, v in data.items() if not k.startswith("_") and v}
        except Exception as e:
            console.print(f"[yellow]  Warning: couldn't load system messages from {path}: {e} "
                          f"— falling back to a minimal built-in set[/yellow]")
            return {
                "silence_prompt":   {"en-IN": ["Are you still there?"]},
                "silence_farewell": {"en-IN": ["Due to no response I'm ending the call. Thank you!"]},
                "fallback":         {"en-IN": ["I'm sorry, I didn't quite get that. Could you say it again?"]},
                "handoff_confirm":  {"en-IN": ["I don't have that information right now, but a senior "
                                                "representative might be able to help. Would you like me "
                                                "to transfer you to them?"]},
                "handoff_decline":  {"en-IN": ["Okay, no problem. Is there anything else I can help you with?"]},
            }

    def _load_jargon_glossary(self, path: str) -> Tuple[List[Dict], str, List[Tuple]]:
        """
        Loads config/jargon_glossary.json — platform-specific terms (RTA,
        ARN, KYC, eSign, ...) pulled from data/kb_docs/, each with known STT
        mishearings (e.g. RTA -> "RTI"). Returns:
          - the raw term list (unused today outside this method, kept for
            introspection/debugging)
          - a compact prompt block listing each term + its confusions, fed
            to _classify_query so the LLM corrects unlisted mishearings too
            and keeps these terms in Roman script even when replying in
            Hindi/other languages (translating them breaks the match
            against the English KB docs)
          - compiled (regex, term) pairs for a deterministic correction
            pass in _prepare_kb_context — a safety net that doesn't depend
            on the LLM reliably following the prompt instruction above
        """
        import json
        import re as _re
        try:
            with open(path, encoding="utf-8") as f:
                terms = [t for t in json.load(f).get("terms", []) if t.get("term")]
        except Exception as e:
            console.print(f"[yellow]  Warning: couldn't load jargon glossary from {path}: {e} "
                          f"— STT mishearing correction disabled[/yellow]")
            return [], "", []

        prompt_lines = []
        regex_pairs = []
        for t in terms:
            term = t["term"]
            confusions = [c for c in t.get("stt_confusions", []) if c]
            if confusions:
                prompt_lines.append(f"  - {term} (sometimes misheard as: {', '.join(confusions)})")
            else:
                prompt_lines.append(f"  - {term}")
            # Longest confusions first so e.g. "R T A" matches before a
            # shorter partial pattern could. Word-boundary, case-insensitive.
            for confusion in sorted(confusions, key=len, reverse=True):
                pattern = _re.compile(r'(?<!\w)' + _re.escape(confusion) + r'(?!\w)', _re.IGNORECASE)
                regex_pairs.append((pattern, term))

        prompt_block = "\n".join(prompt_lines)
        return terms, prompt_block, regex_pairs

    def _apply_jargon_corrections(self, text: str) -> str:
        """Deterministic safety net — see _load_jargon_glossary."""
        for pattern, term in self._jargon_regex_pairs:
            text = pattern.sub(term, text)
        return text

    def _pick_message(self, key: str, language: str = None) -> str:
        """
        Returns a random phrasing variant for a system message (see
        config/system_messages.json), in the given language (defaults to
        self._current_language) — falling back to en-IN if that language
        or the message key itself isn't present.
        """
        language = language or self._current_language
        variants = self.system_messages.get(key, {})
        pool = variants.get(language) or variants.get("en-IN") or []
        if not pool:
            return ""
        return random.choice(pool)

    def _play_live_fillers(self, llm_done_event: threading.Event, language: str,
                            barge_evt, mic_muted) -> None:
        """
        Synthesizes and plays filler phrases one at a time (full PCM per
        phrase, not chunk-streamed like the real answer) until llm_done_event
        fires. Full-PCM synthesis is required here — mixing in the typing
        SFX (see audio_mixer.mix_background) needs the whole speech buffer
        up front, not chunks arriving incrementally.
        """
        phrases = self.filler_phrases.get(language) or self.filler_phrases.get("en-IN") or []
        if not phrases:
            return
        pool = phrases[:]
        random.shuffle(pool)
        max_phrases = 4   # safety cap in case the LLM call hangs unusually long

        for i in range(max_phrases):
            if llm_done_event.is_set():
                return
            phrase = pool[i % len(pool)]
            try:
                pcm = b"".join(self.tts.stream(phrase))
            except Exception as e:
                console.print(f"[red][Filler Error] {e}[/red]")
                return

            if not pcm:
                return
            # Play it even if llm_done_event fired while we were synthesizing
            # — the synthesis cost is already sunk, and discarding it here
            # produces exactly the bug this comment used to cause: the
            # console announces "🎵 filler…" but nothing audible plays,
            # because filler synthesis can occasionally take longer than a
            # fast LLM response (confirmed live: a 701ms LLM call raced
            # against filler synthesis and silently lost). We just won't
            # start a NEW phrase after this one (checked at the loop's next
            # iteration and after playback below).

            if self.typing_sfx_clips:
                pcm = mix_background(pcm, random.choice(self.typing_sfx_clips),
                                     self.typing_sfx_volume)

            try:
                if mic_muted:
                    mic_muted.clear()
                if barge_evt:
                    barge_evt.clear()
                self.audio.play_tts_stream(
                    stream_iter=iter([pcm]),
                    sample_rate=self.audio.sample_rate,
                    external_stop_event=barge_evt,
                    on_playback_start=lambda p=phrase: self._emit("filler", {"text": p}),
                )
                if mic_muted:
                    mic_muted.set()
                if barge_evt and barge_evt.is_set():
                    return
            except Exception as e:
                console.print(f"[red][Filler Error] {e}[/red]")
                return

    # ─────────────────────────────────────────────────────────────────────────
    # LLM
    # ─────────────────────────────────────────────────────────────────────────

    def _classify_query(self, user_text: str) -> Tuple[bool, str]:
        """
        Fast pre-pass before the main LLM call and before any KB retrieval.
        Decides two things in one small/cheap LLM call:
          1. needs_kb — is this turn actually asking a factual question that
             needs a KB lookup at all? (false for smalltalk, thanks, yes/no
             answers, etc.) Retrieval used to run unconditionally on every
             turn using completely raw STT text — wasteful on non-KB turns,
             and the direct cause of retrieval failures on profane or
             heavily code-mixed/transliterated questions (confirmed live:
             the same question, profanity removed, retrieved correctly;
             with profanity, it did not — the raw text was what got
             embedded either way).
          2. clean_query — if needs_kb, a self-contained, cleaned-up
             rewrite of the question (disfluencies/filler words/profanity
             stripped, prior-turn references like "how do I do that"
             resolved), used for the actual KB retrieval instead of raw
             STT text.

        Runs on raw STT output since nothing has cleaned it up yet at this
        point in the turn. Latency cost is real (~one more LLM round trip)
        but is expected to be masked by the existing filler mechanism,
        which already covers the main LLM call's latency the same way.
        """
        recent_user_turns = [
            h["text"] for h in self.state.history
            if h["role"] == "user"
        ][-self.llm_context_turns:]
        context_block = "\n".join(recent_user_turns[:-1]) if len(recent_user_turns) > 1 else ""

        lang_name = LANG_DISPLAY.get(self._current_language, self._current_language)
        prompt = (
            "You are a query classifier for a mutual fund customer support bot. "
            "Given the customer's latest message (and brief recent context), decide:\n"
            "1. needs_kb: true if this message is asking a factual question about "
            "mutual fund products, SIPs, accounts, or processes that would need "
            "looking up in a knowledge base. false for greetings, thanks, yes/no "
            "answers, small talk, or anything not actually asking for information.\n"
            "2. clean_query: if needs_kb is true, rewrite the message as a clear, "
            "self-contained question in the SAME language it was asked in "
            f"({lang_name}) — resolve any references to earlier context (e.g. \"how "
            "do I do that\" -> the actual action), remove filler words, disfluencies, "
            "and any profanity/abusive language, but keep all the actual substance "
            "and financial terms (SIP, cancel, pause, etc.) intact. If needs_kb is "
            "false, set clean_query to an empty string.\n"
            "3. The message came from speech-to-text and may have misheard these "
            "platform-specific terms — if a word sounds like one of the listed "
            "mishearings (or is clearly a near-miss of the term itself), correct it "
            "to the exact spelling shown in clean_query. Always keep these terms in "
            "Roman/English script in clean_query even when the rest of the sentence "
            "is in Hindi or another language — translating or transliterating them "
            "means they won't match our English knowledge base.\n"
            + (f"PLATFORM TERMS:\n{self._jargon_prompt_block}\n\n" if self._jargon_prompt_block else "\n")
            + "Output ONLY valid JSON: {\"needs_kb\": boolean, \"clean_query\": string}\n\n"
            + (f"RECENT CONTEXT:\n{context_block}\n\n" if context_block else "")
            + f"LATEST MESSAGE: {user_text}"
        )

        try:
            raw = self.llm.complete([{"role": "user", "content": prompt}])
            result = safe_json_loads(raw)
            needs_kb = bool(result.get("needs_kb"))
            clean_query = (result.get("clean_query") or "").strip()
            if needs_kb and not clean_query:
                clean_query = user_text   # don't silently drop a real question
            return needs_kb, clean_query
        except Exception as e:
            self.logger.log("query_classify_error", {"error": str(e)})
            # Fail open — safer to attempt retrieval on raw text than to
            # silently skip a real question because this pre-pass errored.
            return True, user_text

    def _prepare_kb_context(self, clean_query: str, needs_kb: bool) -> str:
        """
        Runs KB retrieval (if needs_kb) using the already-cleaned query from
        _classify_query, and returns the KB_CONTEXT/KB_CONTEXT_AMBIGUOUS
        block to splice into the main LLM prompt (empty string if none).
        Sets self._last_kb_state / self._last_kb_query as a side effect —
        used by _call_llm's grounding guard and by debug logging.
        """
        lang_name = LANG_DISPLAY.get(self._current_language, self._current_language)

        if not needs_kb:
            self._last_kb_query = ""
            self._last_kb_top_faq_id = None
            self._last_kb_state = "skipped"
            console.print("  [dim]🔎 KB: skipped — not a KB question[/dim]")
            self.logger.log("kb_lookup", {"query": "", "state": "skipped"})
            return ""

        # Deterministic safety net on top of _classify_query's own LLM-side
        # correction — see _load_jargon_glossary. Catches known STT
        # mishearings (RTA -> "RTI" etc.) even if the LLM step missed one.
        clean_query = self._apply_jargon_corrections(clean_query)
        self._last_kb_query = clean_query
        self._last_kb_top_faq_id = None   # only set below if a grounded hit is found this turn

        kb_hits = self.router.get_kb_context(clean_query, k=self.kb_top_k)
        if kb_hits and self.router.is_ambiguous(clean_query):
            # Top candidates are too close together (or the query is too
            # generic) to confidently answer from — e.g. "can you help me
            # with my sip" scored 0.714 vs 0.667 against SIP Pause vs a
            # pause/cancel-where entry, no real winner. Show titles only
            # (not the answers) and tell the LLM to ask which one, instead
            # of the old behavior of silently answering from the top pick
            # regardless of whether it actually matched the question asked.
            titles = self.router.get_topic_titles(clean_query, k=4)
            kb_block = (
                "\n\nKB_CONTEXT_AMBIGUOUS: The question is too general to answer "
                "confidently — it could relate to any of these topics:\n"
                + "\n".join(f"  - {t}" for t in titles)
                + f"\nAsk a brief clarifying question in {lang_name} naming these "
                "options, instead of guessing which one they meant. Use intent=\"kb\"."
            )
            self._last_kb_state = "ambiguous"
            console.print(f"  [dim]🔎 KB: ambiguous — candidates: {', '.join(titles) or '(none)'}[/dim]")
            self.logger.log("kb_lookup", {"query": clean_query, "state": "ambiguous", "candidates": titles})
            return kb_block
        elif kb_hits:
            kb_lines = "\n".join(self.router.format_hit(h) for h in kb_hits)
            kb_block = (
                f"\n\nKB_CONTEXT (paraphrase naturally in {lang_name} if relevant):\n"
                + kb_lines
            )
            self._last_kb_state = "grounded"
            # Real id from the top (closest) hit, not the LLM's own guess —
            # see _call_llm, which overrides plan["faq_id"] with this after
            # the main LLM call returns.
            self._last_kb_top_faq_id = kb_hits[0].get("faq_id")
            _hit_labels = [h.get("faq_id") or h.get("source") or "?" for h in kb_hits]
            console.print(f"  [dim]🔎 KB: {len(kb_hits)} hit(s) — {', '.join(_hit_labels)}[/dim]")
            self.logger.log("kb_lookup", {"query": clean_query, "state": "grounded", "hits": _hit_labels})
            return kb_block
        else:
            self._last_kb_state = "none"
            console.print("  [dim]🔎 KB: no match — nothing above the confidence threshold[/dim]")
            self.logger.log("kb_lookup", {"query": clean_query, "state": "none"})
            return ""

    def _build_messages(self, user_text: str, kb_block: str) -> List[Dict[str, str]]:
        lang_name = LANG_DISPLAY.get(self._current_language, self._current_language)
        context_compact = {k: v for k, v in self.customer_context.items() if v}

        # Inject current word limit into instructions
        instructions = self.llm_json_instructions.replace(
            "{LLM_MAX_WORDS}", str(self.llm_max_words)
        )

        # Build recent conversation history for LLM context (last 3 turns)
        recent_history = self.state.history[-(self.llm_context_turns * 2):]  # each turn = 2 entries (user+bot)
        history_text = ""
        if len(recent_history) > 2:  # only include if there's prior context
            lines = []
            for h in recent_history[:-1]:  # exclude current turn (sent as user message)
                prefix = "Customer" if h["role"] == "user" else "Bot"
                lines.append(f"{prefix}: {h['text']}")
            history_text = "\n\nRECENT_CONVERSATION:\n" + "\n".join(lines)

        system = (
            self.system_prompt
            + self.summariser.get_context_block()
            + "\n\nINSTRUCTIONS:\n"
            + instructions
            + f"\n\nCUSTOMER_CONTEXT: {context_compact}"
            + f"\nDETECTED_LANGUAGE: {self._current_language} ({lang_name})"
            + f"\nREPLY_IN: {lang_name} — always reply in this language."
            + ("\n  → Customer spoke Hindi. Respond in Hinglish (natural Hindi+English mix)."
               if self._current_language == "hi-IN" else
               "\n  → Customer spoke English. Respond in natural Indian English.")
            + history_text
            + kb_block
        )
        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_text},
        ]

    def _call_llm(self, user_text: str) -> Dict[str, Any]:
        needs_kb, clean_query = self._classify_query(user_text)
        kb_block = self._prepare_kb_context(clean_query, needs_kb)

        try:
            raw  = self.llm.complete(self._build_messages(user_text, kb_block))
            self.logger.log("llm_raw", {"raw": raw})
            plan = safe_json_loads(raw)
        except Exception as e:
            self.logger.log("llm_error", {"error": str(e)})
            if not self.fallback_on_llm_error:
                raise
            plan = {"intent": "fallback", "say": ""}

        # Code-level grounding guard — do NOT rely on the prompt instructions
        # alone to stop the LLM from answering "kb" using its own pretrained
        # knowledge. Confirmed live: even with an explicit "NEVER set
        # intent=kb without a KB_CONTEXT block" rule in the prompt, Groq's
        # llama-3.3-70b-versatile still answered a SIP-pause question with a
        # fabricated faq_id and an invented process when RAG genuinely found
        # nothing relevant (KB_PROVIDER=rag, doc didn't cover it). Since
        # self._last_kb_state is set deterministically by _prepare_kb_context
        # (not by anything the LLM can influence), override here regardless
        # of what the model claims. Covers both "none" (retrieval ran, found
        # nothing) and "skipped" (classifier decided this wasn't a KB
        # question at all) — either way, no real KB_CONTEXT was given, so
        # the main LLM has no grounded basis to answer "kb".
        if plan.get("intent") == "kb" and self._last_kb_state in ("none", "skipped"):
            lang = self._current_language
            plan["intent"] = "handoff"
            plan["faq_id"] = None
            plan["say"] = (
                "यह जानकारी मेरे पास नहीं है, लेकिन एक senior representative आपकी मदद कर सकते हैं।"
                if lang == "hi-IN" else
                "I don't have that information, but a senior representative can help."
            )

        # faq_id is a real lookup key (FAQRouter's curated ids, or RAGRetriever's
        # source::chunk_index — see retriever.py:get_kb_context), not something
        # the LLM should be trusted to invent from the KB_CONTEXT text it was
        # just handed. Override with the actual top-hit id whenever this turn
        # was genuinely grounded AND the LLM actually used it — not when the
        # LLM inspected KB_CONTEXT and correctly rejected it as off-topic
        # (see the handoff rule in llm_json_instructions.txt), which would
        # otherwise tag a rejected turn with a faq_id as if it were a match.
        if self._last_kb_state == "grounded" and plan.get("intent") == "kb":
            plan["faq_id"] = self._last_kb_top_faq_id

        say = (plan.get("say") or "").strip()
        if not say:
            plan["say"] = self._pick_message("fallback")

        return plan

    # ─────────────────────────────────────────────────────────────────────────
    # TTS prefetch
    # ─────────────────────────────────────────────────────────────────────────

    def _prefetch_tts(self, text: str, chunk_queue: queue.Queue,
                      latencies: dict, t0: float, error_box: list):
        first = True
        try:
            for chunk in self.tts.stream(text):
                if first:
                    latencies["tts_first_chunk"] = time.time() - t0
                    first = False
                chunk_queue.put(chunk)
        except Exception as e:
            error_box.append(e)
        finally:
            chunk_queue.put(None)

    # ─────────────────────────────────────────────────────────────────────────
    # Terminal display
    # ─────────────────────────────────────────────────────────────────────────

    def _print_turn_header(self, turn: int):
        console.print()  # ensure we start on a fresh line after partials
        console.print(Rule(f"[bold white] Turn {turn} [/bold white]", style="dim"))

    def _print_latency(self, latencies: Dict[str, float]):
        def _col(ms):
            if ms < 400:   return f"[green]{ms:.0f}ms[/green]"
            elif ms < 800: return f"[yellow]{ms:.0f}ms[/yellow]"
            else:          return f"[red]{ms:.0f}ms[/red]"

        stt_ms  = latencies.get("stt", 0)             * 1000
        llm_ms  = latencies.get("llm", 0)             * 1000
        # In streaming STT mode, stt=0 — show actual utterance lag if available
        stt_ms  = latencies.get("stt_actual", stt_ms)
        # True TTS latency: time from request sent to first audio bytes back
        # (excludes actual audio playback duration, which scales with reply
        # length and isn't something we can "speed up").
        tts_ms  = latencies.get("tts_first_chunk", 0) * 1000
        play_ms = latencies.get("tts_playback", 0)    * 1000
        tot_ms  = latencies.get("total", 0)            * 1000

        mode_tag = "[dim](stream)[/dim]" if self._streaming_mode else ""
        if tts_ms > 0:
            console.print(
                f"  [dim]⏱  STT[/dim] {_col(stt_ms)}  "
                f"[dim]LLM[/dim] {_col(llm_ms)}  "
                f"[dim]TTS[/dim] {_col(tts_ms)}  "
                f"[dim]Play[/dim] {play_ms:.0f}ms  "
                f"[dim]│ Total[/dim] [bold]{tot_ms:.0f}ms[/bold] {mode_tag}"
            )
        else:
            # Provider/path doesn't report first-chunk latency separately
            # (e.g. batch TTS without prefetch) — fall back to the combined figure.
            console.print(
                f"  [dim]⏱  STT[/dim] {_col(stt_ms)}  "
                f"[dim]LLM[/dim] {_col(llm_ms)}  "
                f"[dim]TTS+Play[/dim] {_col(play_ms)}  "
                f"[dim]│ Total[/dim] [bold]{tot_ms:.0f}ms[/bold] {mode_tag}"
            )

    def _print_avg_stats(self):
        if self._turn_count == 0:
            return
        n = self._turn_count
        tts_avg = self._latency_totals['tts_first_chunk'] / n * 1000
        play_avg = self._latency_totals['tts_playback'] / n * 1000
        if tts_avg > 0:
            console.print(
                f"\n[bold cyan]📊 Avg latency over {n} turn(s):[/bold cyan]  "
                f"STT {self._latency_totals['stt']/n*1000:.0f}ms  "
                f"LLM {self._latency_totals['llm']/n*1000:.0f}ms  "
                f"TTS {tts_avg:.0f}ms  "
                f"Play {play_avg:.0f}ms  "
                f"Total {self._latency_totals['total']/n*1000:.0f}ms"
            )
        else:
            console.print(
                f"\n[bold cyan]📊 Avg latency over {n} turn(s):[/bold cyan]  "
                f"STT {self._latency_totals['stt']/n*1000:.0f}ms  "
                f"LLM {self._latency_totals['llm']/n*1000:.0f}ms  "
                f"TTS+Play {play_avg:.0f}ms  "
                f"Total {self._latency_totals['total']/n*1000:.0f}ms"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Queue helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _wait_for_first_chunk(self, q: queue.Queue, timeout: float = 3.0):
        try:
            q._peeked = q.get(timeout=timeout)  # type: ignore[attr-defined]
        except queue.Empty:
            pass

    def _drain_queue(self, q: queue.Queue) -> Iterator[bytes]:
        peeked = getattr(q, "_peeked", None)
        if peeked is not None:
            q._peeked = None  # type: ignore[attr-defined]
            yield peeked
        while True:
            try:
                chunk = q.get(timeout=5.0)
                if chunk is None:
                    break
                yield chunk
            except queue.Empty:
                break

    # ─────────────────────────────────────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────────────────────
    # Streaming run loop
    # ─────────────────────────────────────────────────────────────────────────

    def _run_streaming(self) -> None:
        """
        Streaming STT run loop.
        Audio streams continuously to Deepgram. When speech_final fires,
        the on_utterance callback queues the transcript for processing.
        """
        import queue as _queue
        utterance_queue: _queue.Queue = _queue.Queue()
        stop_event      = threading.Event()
        speech_active   = threading.Event()  # set while partials are arriving
        barge_in_event  = threading.Event()  # set when customer speaks during playback

        def on_utterance(transcript: str, language: str) -> None:
            speech_active.clear()
            barge_in_event.clear()
            utterance_queue.put((transcript, language))

        def on_partial(text: str) -> None:
            speech_active.set()
            _bot_spk = getattr(self, "_bot_speaking_event", None)
            if not barge_in_event.is_set():
                # First partial in this burst — log context
                if _bot_spk and _bot_spk.is_set():
                    console.print(f"\n  [yellow]⚡ Barge-in triggered during bot speech: '{text}'[/yellow]")
                else:
                    console.print(f"\n  [dim]Partial during silence: '{text}'[/dim]")
            barge_in_event.set()
            console.print(f"\r  [dim]…{text}[/dim]          ", end="")
            self._emit("partial", {"text": text})

        # Wire callback and start WebSocket
        self.stt.on_utterance    = on_utterance
        self.stt.on_partial      = on_partial
        bot_speaking             = threading.Event()  # tracks when bot TTS is playing
        mic_muted                = threading.Event()  # set to pause mic → Deepgram during TTS
        self._barge_in_event     = barge_in_event   # used by _process_turn
        self._bot_speaking_event = bot_speaking      # used by _process_turn
        self._mic_muted          = mic_muted         # used by _process_turn
        self.stt.start()
        console.print("[dim]  STT WebSocket connected[/dim]")

        # Start mic streaming in background thread
        mic_thread = threading.Thread(
            target=self.audio.stream_to_stt,
            args=(self.stt, stop_event, mic_muted),
            daemon=True,
        )
        mic_thread.start()

        try:
            while True:
                try:
                    # Wait for next utterance (with silence timeout check)
                    try:
                        user_text, detected_lang = utterance_queue.get(
                            timeout=self.silence_timeout_sec
                        )
                        self._silence_strikes = 0
                        speech_active.clear()
                    except _queue.Empty:
                        # Only count as silence if no partials are arriving
                        if speech_active.is_set():
                            speech_active.clear()
                            continue   # customer was speaking — reset and wait again
                        # Genuine silence timeout
                        self._silence_strikes = getattr(self, "_silence_strikes", 0) + 1
                        if self._silence_strikes >= self.silence_max_prompts:
                            _farewell = self._pick_message("silence_farewell")
                            console.print(f"  [bold green]Bot :[/bold green] {_farewell}  [dim](silence — ending call)[/dim]")
                            barge_in_event.clear()
                            mic_muted.set()
                            self.audio.play_tts_stream(
                                stream_iter=self.tts.stream(_farewell),
                                sample_rate=self.audio.sample_rate,
                                external_stop_event=barge_in_event,
                                on_playback_start=lambda: self._emit(
                                    "bot_text", {"text": _farewell, "intent": "silence_timeout", "faq_id": None}),
                            )
                            break
                        else:
                            _prompt = self._pick_message("silence_prompt")
                            console.print(f"  [bold green]Bot :[/bold green] {_prompt}  [dim](silence prompt {self._silence_strikes}/{self.silence_max_prompts})[/dim]")
                            barge_in_event.clear()
                            mic_muted.set()
                            self.audio.play_tts_stream(
                                stream_iter=self.tts.stream(_prompt),
                                sample_rate=self.audio.sample_rate,
                                external_stop_event=barge_in_event,
                                on_playback_start=lambda: self._emit(
                                    "bot_text", {"text": _prompt, "intent": "silence_prompt", "faq_id": None}),
                            )
                            mic_muted.clear()
                            continue

                    self._process_turn(user_text, detected_lang,
                                         utterance_queue=utterance_queue)

                except KeyboardInterrupt:
                    break
                except Exception as e:
                    self.logger.log("unexpected_error", {"error": str(e)})
                    console.print(f"[red][Error] {e}[/red]")

        finally:
            stop_event.set()
            self.stt.stop()
            self._finalize_session()

    def _process_turn(self, user_text: str, detected_lang: str,
                       utterance_queue=None) -> None:
        """Process a single turn — shared by both batch and streaming loops."""
        turn_start = time.time()
        latencies: Dict[str, float] = {}

        self._update_language(detected_lang)
        self.state.history.append({"role": "user", "text": user_text})
        self.state.turn += 1
        lang_tag = LANG_DISPLAY.get(self._current_language, self._current_language)
        self._print_turn_header(self.state.turn)
        console.print(f"  [bold cyan]You :[/bold cyan] {user_text}  [dim]({lang_tag})[/dim]")
        self._emit("user_text", {"text": user_text, "language": self._current_language})

        self.logger.log("user_text", {"turn": self.state.turn, "text": user_text,
                                      "language": self._current_language})
        if self.transcript:
            self.transcript.log_user_message(user_text)
        if self.analytics:
            self.analytics.increment_turn()
            self.analytics.log_user_message(user_text)

        # Filler + LLM
        # Live fillers: instead of a pre-cached clip frozen in one language/
        # accent, speak natural call-center phrases ("let me check that for
        # you...") live via TTS, in whatever language the customer just
        # used, looping to a new phrase if the LLM is still working —
        # reuses stream_synthesize's per-sentence pipeline (same barge-in /
        # mic-mute / WASAPI-drain handling as the real answer) by feeding it
        # a generator that stops yielding once llm_done_event fires.
        llm_done_event    = threading.Event()
        filler_done_event = threading.Event()
        filler_thread = None
        if (self.enable_fillers and random.random() <= self.filler_probability
                and not _should_skip_filler(user_text)):
            _barge_evt  = getattr(self, "_barge_in_event", None)
            _mic_muted  = getattr(self, "_mic_muted", None)
            def _run_filler():
                try:
                    self._play_live_fillers(llm_done_event, self._current_language,
                                            _barge_evt, _mic_muted)
                finally:
                    filler_done_event.set()   # always set — wait_before_play below has no timeout
            filler_thread = threading.Thread(target=_run_filler, daemon=True)
            filler_thread.start()
            console.print("  [dim]🎵 filler…[/dim]")
        else:
            filler_done_event.set()

        t0   = time.time()
        plan = self._call_llm(user_text)
        latencies["llm"] = time.time() - t0
        self.logger.log("plan", {"turn": self.state.turn, "plan": plan,
                                  "kb_state": self._last_kb_state})

        self.state.last_intent = plan.get("intent")
        self.state.last_faq_id = plan.get("faq_id")
        final_text = plan["say"]

        # Signal the filler to stop after its CURRENT phrase (not cut off
        # mid-word) — but don't block here waiting for it. The real TTS
        # call below starts its network request immediately, concurrently
        # with the filler's tail-end playback, and only gates actual
        # *playback* on filler_done_event (via wait_before_play) — this is
        # what was causing the audible gap after the filler: previously the
        # real TTS request only started once the filler had fully finished,
        # so its ~250-350ms first-chunk network latency was fully exposed
        # instead of overlapping with the filler's remaining speech.
        #
        # Note: filler_thread is deliberately never explicitly joined here.
        # This is safe (not a leaked/dangling thread) because turns are
        # processed strictly sequentially by the caller (_run_streaming's
        # while loop blocks on utterance_queue.get() until the current turn
        # returns) and this method itself blocks on stream_synthesize()
        # below, which internally waits on filler_done_event before playing
        # — by the time that wait unblocks, _play_live_fillers has already
        # returned and set filler_done_event in its finally, so filler_thread
        # is already finished or finishing by construction. If this
        # sequential-processing assumption ever changes (e.g. concurrent
        # turns), this reasoning would need to be revisited.
        llm_done_event.set()

        # Handoff — skip TTS entirely, _handle_handoff speaks everything
        if plan.get("intent") == "handoff":
            intent_label = plan.get("intent", "?")
            console.print(f"  [bold green]Bot :[/bold green] {final_text}  [dim]({intent_label})[/dim]")
            self.state.history.append({"role": "bot", "text": final_text})
            self.summariser.maybe_summarise(self.state.history)
            if self.transcript:
                self.transcript.log_bot_message(final_text)
            # Unlike the main KB-answer path below, _handle_handoff calls
            # play_tts_stream directly with no wait_before_play mechanism of
            # its own — without this wait, a still-synthesizing filler
            # phrase (full-sentence, non-streamed, so it can take longer
            # than the LLM call) can lose the race for self.audio's play
            # lock and end up playing AFTER the handoff question, reversing
            # the audible order. Block here so the filler always finishes
            # first, exactly like the KB-answer path already guarantees.
            filler_done_event.wait()
            should_end_call = self._handle_handoff(user_text, utterance_queue=utterance_queue)
            if should_end_call:
                raise KeyboardInterrupt
            return

        # Customer signaled they're done — speak the sign-off then actually
        # end the call, instead of just replying "have a great day" and
        # continuing to listen (which is what plain "smalltalk" farewells do).
        if plan.get("intent") == "end_call":
            console.print(f"  [bold green]Bot :[/bold green] {final_text}  [dim](end_call)[/dim]")
            self.state.history.append({"role": "bot", "text": final_text})
            if self.transcript:
                self.transcript.log_bot_message(final_text)
            # Same race as the handoff branch above — wait for the filler
            # to genuinely finish before this sign-off can start playing.
            filler_done_event.wait()
            # Same as the handoff branch — route through the orchestrator's
            # STT-partial-based barge-in event and mute the mic during
            # synthesis, otherwise this falls back to AudioIO's naive raw-
            # VAD monitor, which can self-interrupt on ambient noise/mic
            # bleed and cut the farewell before it's ever heard.
            _barge_evt = getattr(self, "_barge_in_event", None)
            _mic_muted = getattr(self, "_mic_muted", None)
            if _barge_evt:
                _barge_evt.clear()
            if _mic_muted:
                _mic_muted.set()
            self.audio.play_tts_stream(
                stream_iter=self.tts.stream(final_text),
                sample_rate=self.audio.sample_rate,
                external_stop_event=_barge_evt,
                on_playback_start=lambda: self._emit(
                    "bot_text", {"text": final_text, "intent": "end_call", "faq_id": None}),
            )
            raise KeyboardInterrupt

        intent_label = plan.get("intent", "?")
        faq_label    = f" [{plan.get('faq_id')}]" if plan.get("faq_id") else ""
        console.print(f"  [bold green]Bot :[/bold green] {final_text}  "
                      f"[dim]({intent_label}{faq_label})[/dim]")
        # NOT emitted here — emitting "bot_text" now would show it on a
        # frontend transcript up to ~250-350ms (TTS network latency) before
        # the audio actually starts, or even longer if a filler is still
        # playing. Emitted instead from on_playback_start below, right when
        # audio genuinely begins, so a transcript UI stays in sync with what
        # the customer actually hears. (console.print above is unaffected —
        # only the frontend event timing changes.)
        def _emit_bot_text() -> None:
            self._emit("bot_text", {"text": final_text, "intent": intent_label,
                                    "faq_id": plan.get("faq_id")})

        # Barge-in event (streaming mode only — None in batch mode)
        _barge_evt     = getattr(self, "_barge_in_event", None)
        _bot_speaking  = getattr(self, "_bot_speaking_event", None)
        _mic_muted     = getattr(self, "_mic_muted", None)
        if _barge_evt:
            _barge_evt.clear()
        if _bot_speaking:
            _bot_speaking.set()
        if _mic_muted:
            _mic_muted.set()   # mute during synthesis only

        try:
            t_play = time.time()
            if self.llm_tts_streaming:
                # Streaming: fire TTS per sentence, play in parallel
                import re as _re
                _SPLIT = _re.compile(r'(?<=[.!?।])\s+')
                def _sentence_iter(text):
                    parts = _SPLIT.split(text.strip())
                    for i, p in enumerate(parts):
                        yield p + (' ' if i < len(parts) - 1 else '')
                def _on_first_audio(secs: float) -> None:
                    latencies["tts_first_chunk"] = secs
                self.tts.stream_synthesize(
                    token_iter=_sentence_iter(final_text),
                    audio_io=self.audio,
                    barge_in_event=_barge_evt,
                    mic_muted=_mic_muted,
                    on_first_audio=_on_first_audio,
                    # Synthesis starts immediately; only playback of the
                    # first chunk waits on the filler finishing — see the
                    # comment above where llm_done_event is set.
                    wait_before_play=filler_done_event,
                    on_playback_start=_emit_bot_text,
                )
            else:
                # Batch: prefetch full TTS then play
                chunk_queue: queue.Queue = queue.Queue(maxsize=32)
                tts_error_box: list = []
                tts_t0 = time.time()
                tts_thread = threading.Thread(
                    target=self._prefetch_tts,
                    args=(final_text, chunk_queue, latencies, tts_t0, tts_error_box),
                    daemon=True,
                )
                tts_thread.start()
                if not filler_thread:
                    self._wait_for_first_chunk(chunk_queue, timeout=3.0)
                self.audio.play_tts_stream(
                    stream_iter=self._drain_queue(chunk_queue),
                    sample_rate=self.audio.sample_rate,
                    external_stop_event=_barge_evt,
                    on_playback_start=_emit_bot_text,
                )
            latencies["tts_playback"] = time.time() - t_play

        except Exception as e:
            console.print(f"[red][TTS Error] {e}[/red]")
        finally:
            if _bot_speaking:
                _bot_speaking.clear()
            if _mic_muted:
                _mic_muted.clear()  # unmute mic — customer can speak again

        self.state.history.append({"role": "bot", "text": final_text})
        self.summariser.maybe_summarise(self.state.history)

        if self.transcript:
            self.transcript.log_bot_message(final_text)
        if self.analytics:
            self.analytics.log_bot_message(final_text)



        latencies["total"] = time.time() - turn_start
        self._print_latency(latencies)
        self._emit("latency", {"llm": latencies.get("llm"), "tts": latencies.get("tts_playback"), "total": latencies.get("total")})
        self._turn_count += 1
        for k in ("stt", "llm", "tts_first_chunk", "tts_playback", "total"):
            self._latency_totals[k] += latencies.get(k, 0.0)
        console.print()

    # ─────────────────────────────────────────────────────────────────────────
    # Run loop
    # ─────────────────────────────────────────────────────────────────────────

    def run_loop(self):
        """
        Entry point for a call. Requires a streaming-capable STT provider
        (one implementing start()/send_audio()/stop() — see
        _streaming_mode above) — main.py validates this at startup and
        fails fast with a clear error otherwise. A non-streaming batch
        turn-processing loop (for STT_PROVIDER=whisper, or
        DEEPGRAM_STT_MODE=batch) used to live here but was removed since
        it duplicated most of _process_turn's logic and wasn't used by
        this app's actual configuration; _prefetch_tts/_wait_for_first_chunk/
        _drain_queue below are NOT leftovers from that removal — they're
        still used by _process_turn's own LLM_TTS_STREAMING=0 fallback,
        a separate, unrelated "batch vs streamed" choice about TTS
        playback, not STT input.
        """
        if self.ambient_player:
            self.ambient_player.start()

        # Play greeting immediately on call start
        console.print(f"  [bold green]Bot :[/bold green] {self.greeting}  [dim](greeting)[/dim]")
        self.state.history.append({"role": "bot", "text": self.greeting})
        if self.transcript:
            self.transcript.log_bot_message(self.greeting)
        self.audio.play_tts_stream(
            stream_iter=self.tts.stream(self.greeting),
            sample_rate=self.audio.sample_rate,
            on_playback_start=lambda: self._emit("greeting", {"text": self.greeting}),
        )
        console.print("\n[dim]Listening…[/dim]\n")

        self._run_streaming()

    # ─────────────────────────────────────────────────────────────────────────
    # Finalise
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_handoff(self, reason: str, utterance_queue=None) -> bool:
        """
        Speak confirmation question, listen for yes/no, then transfer or decline.
        utterance_queue: pass the live queue in streaming mode so we read from
        the WebSocket stream rather than fighting over the mic.

        Returns True if the call should end (customer confirmed and was
        transferred, or an error forced a fallback transfer), False if the
        customer declined and the call should keep going.
        """
        lang = self._current_language

        # Route through the orchestrator's own STT-partial-based barge-in
        # mechanism (external_stop_event + muting the mic during synthesis),
        # same as the main answer path. Without this, play_tts_stream falls
        # back to AudioIO's own internal monitor, which runs a raw VAD
        # directly on the (unmuted) mic — ambient noise or TTS bleeding
        # back into the mic (no headset) gets misread as the customer
        # barging in, aborting this question almost instantly, often
        # before any audio is even written — which is why it could play
        # silently with no audio and no transcript event at all.
        _barge_evt = getattr(self, "_barge_in_event", None)
        _mic_muted = getattr(self, "_mic_muted", None)
        if _barge_evt:
            _barge_evt.clear()
        if _mic_muted:
            _mic_muted.set()

        _confirm_q = self._pick_message("handoff_confirm", lang)
        console.print("  [dim]Speaking handoff confirmation question...[/dim]")
        self.audio.play_tts_stream(
            stream_iter=self.tts.stream(_confirm_q),
            sample_rate=self.audio.sample_rate,
            external_stop_event=_barge_evt,
            on_playback_start=lambda: self._emit(
                "bot_text", {"text": _confirm_q, "intent": "handoff_confirm", "faq_id": None}),
        )
        # Without this, the LLM has no memory that it just asked "would you
        # like me to transfer you?" — a bare "no" on the next turn then
        # looks like an unanswerable fresh question instead of a reply to
        # this question, sending it straight into another handoff loop.
        self.state.history.append({"role": "bot", "text": _confirm_q})
        console.print("  [dim]Waiting for handoff confirmation...[/dim]")

        try:
            if self._streaming_mode and utterance_queue is not None:
                import queue as _q
                # Flush any stale utterances queued before the confirmation question
                while not utterance_queue.empty():
                    try:
                        utterance_queue.get_nowait()
                    except _q.Empty:
                        break
                # Unmute mic so customer can answer
                _mc = getattr(self, "_mic_muted", None)
                if _mc:
                    _mc.clear()
                try:
                    confirm_text, _ = utterance_queue.get(timeout=10)
                except _q.Empty:
                    confirm_text = ""
            else:
                # Batch: record directly from mic
                pcm16, sr = self.audio.record_utterance()
                confirm_text, _ = (
                    self.stt.transcribe_with_language(pcm16, sr) if pcm16 else ("", "")
                )

            console.print(f"  [bold cyan]You :[/bold cyan] {confirm_text}  [dim](handoff confirmation)[/dim]")
            self._emit("user_text", {"text": confirm_text, "language": lang})
            self.state.history.append({"role": "user", "text": confirm_text})

            confirm_lower = confirm_text.lower().strip()
            console.print(f"  [dim]Confirmation heard: '{confirm_lower}'[/dim]")

            # English + Hindi verified against real usage; the other 6
            # languages are best-effort (not verified by a native speaker),
            # same caveat as config/system_messages.json. Covers all 9
            # languages the app supports (LANG_DISPLAY) since the customer's
            # confirmation could come in any of them, not just whichever
            # language self._current_language happens to be tracking.
            yes_words = {
                # English
                "yes", "yeah", "sure", "okay", "ok", "please",
                "transfer", "connect", "go ahead", "do it", "yes please",
                # Hindi (romanized + Devanagari)
                "haan", "han", "ha", "haa", "ji", "ji haan", "ji han",
                "bilkul", "zaroor", "theek", "theek hai", "kar do",
                "haan ji", "acha", "achha",
                "हां", "हाँ", "जी", "जी हाँ", "जी हां",
                "ज़रूर", "बिल्कुल", "ठीक है", "करो", "कर दो",
                # Marathi (romanized + Devanagari) — "हो" uses a different
                # vowel sign than Hindi "हां"/"हा", so it needs its own entry
                "ho", "hoy", "theek aahe", "chalel",
                "हो", "व्हय", "ठीक आहे", "चालेल",
                # Gujarati
                "ha bhale", "saru", "barabar",
                "હા", "ભલે", "સારું", "બરાબર",
                # Bengali
                "thik ache", "accha", "cholbe",
                "হ্যাঁ", "ঠিক আছে", "চলবে",
                # Tamil
                "aama", "sari", "seri",
                "ஆமா", "சரி",
                # Telugu
                "avunu", "sare",
                "అవును", "సరే",
                # Kannada
                "howdu", "aagali",
                "ಹೌದು", "ಆಗಲಿ",
                # Malayalam
                "athe", "sheri",
                "അതെ", "ശരി",
            }
            confirmed = any(w in confirm_lower for w in yes_words)

            if confirmed:
                # transfer() is currently just a console-log placeholder
                # (see handover.py) — without a spoken line here, the
                # customer would hear nothing at all before the call ends.
                confirmed_msg = self._pick_message("handoff_confirmed", lang)
                console.print(f"  [bold green]Bot :[/bold green] {confirmed_msg}  [dim](handoff confirmed)[/dim]")
                if _barge_evt:
                    _barge_evt.clear()
                if _mic_muted:
                    _mic_muted.set()
                self.audio.play_tts_stream(
                    stream_iter=self.tts.stream(confirmed_msg),
                    sample_rate=self.audio.sample_rate,
                    external_stop_event=_barge_evt,
                    on_playback_start=lambda: self._emit(
                        "bot_text", {"text": confirmed_msg, "intent": "handoff_confirmed", "faq_id": None}),
                )
                self.state.history.append({"role": "bot", "text": confirmed_msg})
                transfer(customer_context=self.customer_context, reason=reason)
                return True
            else:
                # Declining a handoff isn't the same as ending the call —
                # keep the conversation going instead of signing off.
                decline_msg = self._pick_message("handoff_decline", lang)
                console.print(f"  [bold green]Bot :[/bold green] {decline_msg}  [dim](handoff declined)[/dim]")
                if _barge_evt:
                    _barge_evt.clear()
                if _mic_muted:
                    _mic_muted.set()
                self.audio.play_tts_stream(
                    stream_iter=self.tts.stream(decline_msg),
                    sample_rate=self.audio.sample_rate,
                    external_stop_event=_barge_evt,
                    on_playback_start=lambda: self._emit(
                        "bot_text", {"text": decline_msg, "intent": "handoff_declined", "faq_id": None}),
                )
                self.state.history.append({"role": "bot", "text": decline_msg})
                if _mic_muted:
                    _mic_muted.clear()
                return False

        except Exception as e:
            print(f"[Handoff] Confirmation error: {e}")
            transfer(customer_context=self.customer_context, reason=reason)
            return True


    def _finalize_session(self):
        if self.ambient_player:
            self.ambient_player.stop()
        if self.analytics:
            self.analytics.update_from_component_stats("audio", self.audio.get_stats())
            self.analytics.update_from_component_stats("stt",   self.stt.get_stats())
            self.analytics.update_from_component_stats("llm",   self.llm.get_stats())
            self.analytics.update_from_component_stats("tts",   self.tts.get_stats())
        if self.transcript:
            self.transcript.finalize()
            console.print(f"\n[cyan]Transcript saved to:[/cyan] {self.transcript.get_filepath()}")
        if self.analytics:
            self.analytics.finalize()
            console.print(f"[cyan]Analytics:[/cyan] {self.analytics.get_summary()}")
        self._print_avg_stats()

        # Save call summary
        if self.state.history:
            filepath = self.summariser.save_call_summary(
                self.state.history, self.customer_context
            )
            console.print(f"[cyan]Call summary saved to:[/cyan] {filepath}")

    def reset_session(self) -> None:
        """
        Clears per-call state so run_loop() can be invoked again for a
        fresh call in the same process — used by run_frontend.py's
        Start-Call-again flow, so the demo doesn't require restarting the
        whole Python process between calls. Does NOT touch component-level
        cumulative stats (self._latency_totals, self._turn_count) — those
        intentionally keep accumulating across calls for print_stats().
        """
        self.state = ConversationState()
        self._current_language = "en-IN"
        self._last_kb_state = "none"
        self._last_kb_top_faq_id = None
        self._silence_strikes = 0