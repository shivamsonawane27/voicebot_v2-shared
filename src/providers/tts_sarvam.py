"""
Sarvam AI TTS Provider
Indian-language-first TTS, built for Hinglish and Indian-accented English.
Togglable via TTS_PROVIDER=sarvam in .env

Models:
  bulbul:v3 (recommended) — 35+ voices, temperature control, max 2500 chars
      Speakers (all lowercase — confirmed via live API error response, NOT
      capitalized as older Sarvam docs/blog posts suggest): anushka, abhilash,
      manisha, vidya, arya, karun, hitesh, aditya, ritu, priya, neha, rahul,
      pooja, rohan, simran, kavya, amit, dev, ishita, shreya, ratan, varun,
      manan, sumit, roopa, kabir, aayan, shubh, ashutosh, advait, anand,
      tanya, tarun, sunny, mani, gokul, vijay, shruti, suhani, mohit,
      kavitha, rehan, soham, rupali
      Supports: pace (0.5–2.0), temperature (0.01–2.0)
      Does NOT support: pitch, loudness, enable_preprocessing

  bulbul:v2 (legacy) — fewer voices, pitch/loudness control, max 1500 chars
      Speakers (lowercase): anushka, manisha, vidya, arya (F); abhilash, karun, hitesh (M)
      Supports: pitch (-0.75–0.75), loudness (0.3–3.0), pace (0.3–3.0), enable_preprocessing
      Does NOT support: temperature
"""
import os
import ssl
import time
import base64
import requests
from typing import Iterator, Optional


class SarvamTTS:
    """
    Sarvam AI TTS client.
    Payload is built dynamically based on the model version to avoid 400 errors.
    """

    def __init__(
        self,
        enabled: bool = True,
        api_key: str = "",
        model: str = "bulbul:v2",
        speaker: str = "anushka",  # v2 is 2.7x faster than v3
        language: str = "en-IN",
        # v2-only params
        pitch: float = 0.0,
        loudness: float = 1.5,
        enable_preprocessing: bool = True,
        # shared param
        pace: float = 1.1,
        # v3-only param
        temperature: float = 0.6,
        timeout: float = 20.0,
        enable_async: bool = True,
    ):
        if enabled and not api_key:
            raise RuntimeError("SARVAM_API_KEY is missing in .env")

        self.enabled = enabled
        self.api_key = api_key
        self.model = model
        self.speaker = speaker
        self.language = language
        self.pitch = pitch
        self.loudness = loudness
        self.enable_preprocessing = enable_preprocessing
        self.pace = pace
        self.temperature = temperature
        self.timeout = timeout
        self.enable_async = enable_async

        self._is_v3 = model == "bulbul:v3"

        # v3 has a 2500 char limit, v2 has 1500
        self._max_chars = 2490 if self._is_v3 else 1490

        self._url = "https://api.sarvam.ai/text-to-speech"

        self._stats = {
            "synthesized": 0,
            "total_chars": 0,
            "total_time_sec": 0.0,
            "errors": 0,
        }

    def _build_payload(self, text: str) -> dict:
        """
        Build request payload based on model version.
        v3 and v2 support different parameters — mixing them causes 400 errors.
        """
        base = {
            "text": text,                        # single string, NOT a list
            "target_language_code": self.language,
            "speaker": self.speaker,
            "speech_sample_rate": 16000,
            "model": self.model,
            "pace": self.pace,
        }

        if self._is_v3:
            # bulbul:v3 — pitch, loudness, enable_preprocessing are NOT supported
            base["temperature"] = self.temperature
        else:
            # bulbul:v2 — temperature is NOT supported
            base["pitch"] = self.pitch
            base["loudness"] = self.loudness
            base["enable_preprocessing"] = self.enable_preprocessing

        return base

    def stream(self, text: str) -> Iterator[bytes]:
        """
        Synthesize text and yield PCM chunks as they arrive.

        Used for one-off fixed strings (greeting, silence prompts, farewell,
        handoff messages) — all separate from the per-sentence LLM→TTS
        pipeline in stream_synthesize(). Delegates to the WebSocket path
        (synthesize_stream) so these get the same ~250-350ms first-chunk
        latency instead of the REST path's multi-second wait — the greeting
        was still on REST until this change, which is why it looked like it
        "didn't play": it was just taking 3-4+ seconds before any audio came out.

        Args:
            text: Text to synthesize (English, Hindi, or Hinglish)

        Yields:
            Raw PCM16 audio chunks at 16000 Hz
        """
        if not self.enabled:
            return

        if not text or not text.strip():
            return

        # synthesize_stream() sends the whole text in one websocket message —
        # guard against exceeding the per-model char limit the same way
        # _synthesize()/_split_text() does for the REST path.
        for part in self._split_text(text, max_chars=self._max_chars):
            yield from self.synthesize_stream(part)

    def _synthesize(self, text: str) -> Optional[bytes]:
        """Call Sarvam API and return raw PCM16 bytes."""
        start_time = time.time()

        chunks = self._split_text(text, max_chars=self._max_chars)
        all_audio = b""

        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }

        for chunk in chunks:
            payload = self._build_payload(chunk)

            try:
                response = requests.post(
                    self._url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                result = response.json()

                audios = result.get("audios", [])
                if not audios:
                    print("[SarvamTTS] No audio in response")
                    continue

                # Response is base64-encoded WAV; strip 44-byte header for raw PCM
                wav_bytes = base64.b64decode(audios[0])
                pcm_bytes = self._strip_wav_header(wav_bytes)
                all_audio += pcm_bytes

            except Exception as e:
                self._stats["errors"] += 1
                print(f"[SarvamTTS] Error: {e}")
                raise

        if all_audio:
            processing_time = time.time() - start_time
            self._stats["synthesized"] += 1
            self._stats["total_chars"] += len(text)
            self._stats["total_time_sec"] += processing_time

        return all_audio if all_audio else None

    def _strip_wav_header(self, wav_bytes: bytes) -> bytes:
        """Strip standard 44-byte WAV header to get raw PCM16 data."""
        if len(wav_bytes) > 44 and wav_bytes[:4] == b"RIFF":
            return wav_bytes[44:]
        return wav_bytes

    def synthesize_stream(self, text: str) -> Iterator[bytes]:
        """
        Synthesize via Sarvam's TTS WebSocket, yielding raw PCM16 chunks as
        they arrive instead of waiting for the full clip.

        The REST endpoint (_synthesize) waits for the entire audio to be
        generated before responding — confirmed live to take ~3.4-3.7s for a
        ~130-char bulbul:v3 sentence. The WebSocket endpoint streams chunks
        as they're generated; the first chunk arrives in ~200-250ms
        regardless of total sentence length, since generation and delivery
        overlap. output_audio_codec must be "linear16" — the default (no
        codec specified) is MP3, and "wav"/"pcm_s16le"/"LINEAR16" were all
        rejected or wrong (confirmed via live 422 errors / LAME MP3 header
        bytes in the returned audio) — only the literal "linear16" value
        returns clean headerless raw PCM (content_type: audio/pcm).

        CAVEAT (confirmed live, not yet resolved): sustained chunk delivery
        for a full sentence can run slower than real-time — a ~9.4s-audio
        sentence took ~40s wall-clock to fully arrive, vs. first-chunk at
        ~250-300ms. Playback starts fast, but a long reply could stutter
        mid-sentence if AudioIO consumes chunks faster than they arrive.
        Watch for this on longer replies; if it happens, the fix is likely
        pre-buffering N chunks before playback starts, or falling back to
        the REST path (_synthesize) for long sentences.
        """
        import json as _json
        import websocket as _ws_lib

        if not self.enabled or not text or not text.strip():
            return

        # send_completion_event=true is required to get an explicit "event"
        # message marking the end of this sentence's audio — without it, no
        # completion signal ever arrives (confirmed live: omitting it left
        # the read loop with nothing to break on) and the connection would
        # otherwise only ever end via the ~60s idle-timeout error.
        url = f"wss://api.sarvam.ai/text-to-speech/ws?model={self.model}&send_completion_event=true"
        # Use a longer timeout than the REST self.timeout — recv() gaps can
        # exceed 20s on longer sentences given the delivery-pacing caveat
        # above; a too-short timeout here would truncate audio mid-sentence.
        connect_kwargs = {}
        # Corporate proxies (e.g. Zscaler) MITM TLS and re-sign with a root
        # CA that isn't in Python's trust store, even though it's trusted by
        # the OS/browser — causes CERTIFICATE_VERIFY_FAILED. Set
        # SARVAM_WS_SSL_VERIFY=0 in .env on those machines to skip
        # verification for this websocket only.
        if os.getenv("SARVAM_WS_SSL_VERIFY", "1") == "0":
            connect_kwargs["sslopt"] = {"cert_reqs": ssl.CERT_NONE}
        ws = _ws_lib.create_connection(
            url,
            header=[f"Api-Subscription-Key: {self.api_key}"],
            timeout=max(self.timeout, 45.0),
            **connect_kwargs,
        )
        try:
            config = {
                "model": self.model,
                "target_language_code": self.language,
                "speaker": self.speaker,
                "pace": self.pace,
                "speech_sample_rate": 16000,
                "output_audio_codec": "linear16",
            }
            if self._is_v3:
                config["temperature"] = self.temperature
            else:
                config["pitch"] = self.pitch
                config["loudness"] = self.loudness

            ws.send(_json.dumps({"type": "config", "data": config}))
            ws.send(_json.dumps({"type": "text", "data": {"text": text}}))
            ws.send(_json.dumps({"type": "flush"}))

            # Sarvam auto-closes a connection after ~60s without a *client*
            # message (confirmed live: two back-to-back real sentences both
            # died mid-stream with "Websocket was left open without any
            # messages for too long", losing the tail of the audio, even
            # though the server was still actively sending chunks to us —
            # it's an outbound-silence timeout, not a real disconnect). A
            # short recv() timeout lets us interleave a ping every ~20s to
            # keep the connection alive through slow/long syntheses.
            ws.settimeout(5.0)
            last_ping = time.time()
            start_time = time.time()
            got_audio = False
            # Hard safety cap: send_completion_event=true should make the
            # "event" break below fire reliably, but pings now suppress the
            # server's own idle-timeout that used to be the fallback exit —
            # this bounds worst case so a missing/renamed event can never
            # hang the pipeline indefinitely again.
            max_wait_sec = 45.0
            while True:
                if time.time() - start_time > max_wait_sec:
                    print("[SarvamTTS] Stream safety timeout — ending sentence")
                    break
                try:
                    raw = ws.recv()
                except _ws_lib.WebSocketTimeoutException:
                    if time.time() - last_ping > 20.0:
                        try:
                            ws.send(_json.dumps({"type": "ping"}))
                            last_ping = time.time()
                        except Exception:
                            break
                    continue
                except Exception:
                    break   # real connection close — stop gracefully
                if not raw:
                    break
                try:
                    msg = _json.loads(raw)
                except Exception:
                    continue

                msg_type = msg.get("type", "")
                if msg_type == "audio":
                    b64 = msg.get("data", {}).get("audio", "")
                    if b64:
                        got_audio = True
                        yield base64.b64decode(b64)
                elif msg_type == "event":
                    break   # sentence finished (final/completion event)
                elif msg_type == "error":
                    print(f"[SarvamTTS] Stream error: {msg.get('data')}")
                    break

            if got_audio:
                self._stats["synthesized"] += 1
                self._stats["total_chars"] += len(text)
                self._stats["total_time_sec"] += time.time() - start_time
        finally:
            try:
                ws.close()
            except Exception:
                pass

    def _split_text(self, text: str, max_chars: int):
        """Split long text into chunks at sentence boundaries."""
        if len(text) <= max_chars:
            return [text]

        chunks = []
        sentences = text.replace("। ", "।\n").replace(". ", ".\n").split("\n")
        current = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(current) + len(sentence) + 1 <= max_chars:
                current = (current + " " + sentence).strip()
            else:
                if current:
                    chunks.append(current)
                current = sentence

        if current:
            chunks.append(current)

        return chunks if chunks else [text[:max_chars]]

    def set_language(self, language_code: str):
        """
        Dynamically switch TTS language per turn.
        Called by the orchestrator when STT detects a language change.
        language_code: BCP-47 code e.g. 'hi-IN', 'en-IN'
        """
        supported = [
            "hi-IN", "en-IN", "ta-IN", "te-IN", "kn-IN",
            "ml-IN", "mr-IN", "bn-IN", "gu-IN", "od-IN", "pa-IN",
        ]
        if language_code in supported:
            self.language = language_code
        else:
            # Fallback: try prefix match (e.g. 'en' -> 'en-IN')
            prefix = language_code.split("-")[0]
            matched = next((s for s in supported if s.startswith(prefix)), None)
            self.language = matched if matched else "en-IN"

    def get_stats(self) -> dict:
        stats = self._stats.copy()
        if stats["synthesized"] > 0:
            stats["avg_time_sec"] = stats["total_time_sec"] / stats["synthesized"]
            stats["avg_chars"] = stats["total_chars"] / stats["synthesized"]
        return stats

    def reset_stats(self):
        self._stats = {
            "synthesized": 0,
            "total_chars": 0,
            "total_time_sec": 0.0,
            "errors": 0,
        }

    def get_config(self) -> dict:
        return {
            "enabled": self.enabled,
            "model": self.model,
            "speaker": self.speaker,
            "language": self.language,
            "pace": self.pace,
            "timeout": self.timeout,
        }
    def stream_synthesize(
        self,
        token_iter,
        audio_io,
        barge_in_event=None,
        mic_muted=None,
        on_first_audio=None,
        wait_before_play=None,
        on_playback_start=None,
    ):
        """
        Streaming LLM→TTS pipeline.

        Consumes tokens from token_iter, detects sentence boundaries,
        fires a Sarvam TTS call per sentence, and plays audio in real time.
        Sentence 2 TTS call starts while sentence 1 is still playing.

        Args:
            token_iter:      Iterator yielding text tokens (from llm.stream_complete)
            audio_io:        AudioIO instance for playback
            barge_in_event:  threading.Event — if set, stop playback immediately
            on_first_audio:  optional callable(seconds) — called once with the
                             request→response latency of the *first* sentence's
                             TTS call (true TTS latency, excludes playback time).
                             Fires at SYNTHESIS-complete time, which can be
                             well before audio is actually heard if
                             wait_before_play is still waiting (e.g. a filler
                             still talking) — do NOT use this to drive a
                             transcript UI; use on_playback_start for that.
            wait_before_play: optional threading.Event — if given, playback of
                             the *first* sentence waits on this before writing
                             to the audio device (synthesis still starts
                             immediately regardless). Used so a still-draining
                             filler and the real TTS request overlap instead
                             of running sequentially — synthesis happens
                             during the filler's tail instead of after it.
            on_playback_start: optional callable() — called once, right
                             before the *first* sentence's audio is actually
                             written to the output device (i.e. after
                             wait_before_play has been satisfied). This is
                             the correct hook for anything that needs to be
                             synced with when the customer actually starts
                             hearing the response (e.g. a live transcript UI).
        """
        import re
        import queue
        import threading

        SPLIT_RE  = re.compile(r'(?<=[.!?।])\s+')
        MIN_CHARS = 12   # don't fire TTS on very short fragments

        # Two-stage pipeline:
        #   sentence_queue → [synth worker] → pcm_queue → [play worker]
        # Sentence 2 synthesis starts while sentence 1 is still playing.
        sentence_queue = queue.Queue(maxsize=8)
        pcm_queue      = queue.Queue(maxsize=4)
        stopped        = threading.Event()
        full_text      = []
        _first_synth   = threading.Event()   # guards on_first_audio to fire once

        def synth_worker():
            """
            Converts sentence text → a per-sentence chunk queue, pushed onto
            pcm_queue as a single item so play_worker calls play_tts_stream()
            once per sentence (not once per tiny websocket chunk — that would
            toggle mic-mute/barge-in state dozens of times per sentence and
            likely cause audio glitches between chunks).
            """
            while True:
                item = sentence_queue.get()
                if item is None:
                    pcm_queue.put(None)   # propagate stop signal
                    sentence_queue.task_done()
                    break
                if stopped.is_set():
                    sentence_queue.task_done()
                    continue
                try:
                    chunk_q: queue.Queue = queue.Queue()
                    pcm_queue.put(chunk_q)   # play_worker can start draining immediately
                    t_req = time.time()
                    # Chunks are pushed as they arrive over the websocket
                    # instead of waiting for the whole sentence — this is
                    # what makes TTS latency ~200-300ms instead of the
                    # multi-second wait _synthesize()'s REST call needs.
                    for chunk in self.synthesize_stream(item):
                        if stopped.is_set():
                            break
                        if on_first_audio and not _first_synth.is_set():
                            _first_synth.set()
                            on_first_audio(time.time() - t_req)
                        chunk_q.put(chunk)
                    chunk_q.put(None)   # end of this sentence's audio
                except Exception as e:
                    print(f"[TTS stream] Synth error: {e}")
                finally:
                    sentence_queue.task_done()

        def _drain_chunk_queue(chunk_q: "queue.Queue"):
            while True:
                chunk = chunk_q.get()
                if chunk is None:
                    break
                yield chunk

        def play_worker():
            """Plays each sentence's chunk queue in order, streaming as chunks arrive."""
            first_sentence = True
            while True:
                item = pcm_queue.get()
                if item is None:
                    pcm_queue.task_done()
                    break
                if stopped.is_set():
                    pcm_queue.task_done()
                    continue
                try:
                    _is_first = first_sentence
                    if first_sentence and wait_before_play:
                        # Bounded defensively — the caller (orchestrator.py)
                        # guarantees this event via a try/finally, so it
                        # should always fire quickly, but an unbounded
                        # wait() here would hang playback forever if that
                        # guarantee were ever broken by a future change.
                        if not wait_before_play.wait(timeout=30.0):
                            print("[TTS stream] wait_before_play timed out after 30s — "
                                  "playing anyway")
                    first_sentence = False
                    # Unmute mic during playback — barge-in is live
                    if mic_muted:
                        mic_muted.clear()
                    # Clear any stale barge-in from synthesis phase
                    if barge_in_event:
                        barge_in_event.clear()
                    # on_playback_start is passed through to play_tts_stream
                    # itself (only for the first sentence) — NOT fired here.
                    # play_tts_stream fully buffers stream_iter into memory
                    # BEFORE opening the audio device (see its own docstring),
                    # so firing a callback here — before that buffering even
                    # starts — would be just as premature as the old bug this
                    # mechanism was built to fix. audio_io.py is the only
                    # place that actually knows when device output begins.
                    audio_io.play_tts_stream(
                        stream_iter=_drain_chunk_queue(item),
                        sample_rate=audio_io.sample_rate,
                        external_stop_event=barge_in_event,
                        on_playback_start=on_playback_start if _is_first else None,
                    )
                    # Remute after playback before next synthesis
                    if mic_muted:
                        mic_muted.set()
                    if barge_in_event and barge_in_event.is_set():
                        stopped.set()
                except Exception as e:
                    print(f"[TTS stream] Play error: {e}")
                finally:
                    pcm_queue.task_done()

        synth_t = threading.Thread(target=synth_worker, daemon=True)
        play_t  = threading.Thread(target=play_worker,  daemon=True)
        synth_t.start()
        play_t.start()

        # ── Token consumer + sentence splitter ───────────────────────────────
        buffer = ''
        try:
            for token in token_iter:
                if stopped.is_set():
                    break
                buffer     += token
                full_text.append(token)

                # Check for sentence boundary
                parts = SPLIT_RE.split(buffer)
                if len(parts) > 1:
                    for sentence in parts[:-1]:
                        sentence = sentence.strip()
                        if sentence and len(sentence) >= MIN_CHARS:
                            sentence_queue.put(sentence)
                    buffer = parts[-1]  # remainder

            # Fire any remaining text
            if buffer.strip() and len(buffer.strip()) >= MIN_CHARS and not stopped.is_set():
                sentence_queue.put(buffer.strip())
            elif buffer.strip() and not stopped.is_set():
                # Too short on its own — append to last sentence if possible
                # or fire anyway
                sentence_queue.put(buffer.strip())

        finally:
            sentence_queue.put(None)   # stop signal
            synth_t.join()
            play_t.join()

        return ''.join(full_text).strip()