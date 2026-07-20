"""
Sarvam AI Streaming STT Provider.

WebSocket streaming STT with native multi-Indian-language auto-detection
(Hindi, English, Tamil, Telugu, Kannada, Malayalam, Marathi, Bengali,
Gujarati, Punjabi, Odia, Assamese) — no script-counting hacks needed,
Sarvam returns a real detected language_code per utterance.

Same public interface as DeepgramStreamingSTT (start/send_audio/stop +
on_utterance callback), so it's a drop-in swap via STT_PROVIDER=sarvam
in .env — orchestrator.py only needs to recognize this class as a
"streaming" STT (see _STREAMING_STT_CLASSES in orchestrator.py).

NOTE: Sarvam's public docs pages were unreachable at the time this was
written (404s), so the message schema below (message.type == "data" /
"events") was inferred from Sarvam's official Python SDK usage in
third-party integrations (pipecat-ai, avr-asr-sarvam). Verify against
real traffic (set SARVAM_STT_DEBUG=1) before relying on this in
production — field names may need adjusting.
"""
import base64
import json
import os
import ssl
import struct
import threading
import time
from typing import Callable, Optional


def _pcm16_to_wav(pcm16: bytes, sample_rate: int, channels: int = 1) -> bytes:
    """Wrap raw PCM16 bytes in a minimal WAV (RIFF) header.

    Sarvam's streaming endpoint only accepts encoding == "audio/wav"
    (a pydantic enum, confirmed via a live "Input should be 'audio/wav'"
    validation error) — plain "audio/pcm_s16le" is rejected even though
    the docs mention it as a supported value. Every frame is re-wrapped
    as a standalone WAV file since each websocket message is decoded
    independently server-side.
    """
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    data_len = len(pcm16)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_len, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, 16,
        b"data", data_len,
    )
    return header + pcm16


class SarvamStreamingSTT:
    """
    WebSocket streaming STT via Sarvam AI (saarika:v2.5 — auto-detects
    language across all supported Indian languages).

    Usage:
        stt = SarvamStreamingSTT(api_key=..., on_utterance=my_callback)
        stt.start()                    # open WebSocket
        stt.send_audio(pcm16_frame)    # call from audio callback
        stt.stop()                     # close WebSocket

    on_utterance(transcript: str, language: str) is called when Sarvam
    signals end-of-speech — equivalent to record_utterance() returning.
    """

    WS_URL_TEMPLATE = (
        "wss://api.sarvam.ai/speech-to-text/ws"
        "?language-code={language_code}"
        "&model={model}"
        "&vad_signals=true"
        "&high_vad_sensitivity={high_vad_sensitivity}"
    )

    def __init__(
        self,
        enabled: bool = True,
        api_key: str = "",
        model: str = "saarika:v2.5",
        language_code: str = "unknown",   # 'unknown' = auto-detect
        sample_rate: int = 16000,
        high_vad_sensitivity: bool = True,
        send_chunk_ms: int = 200,
        on_utterance: Optional[Callable[[str, str], None]] = None,
        on_partial: Optional[Callable[[str], None]] = None,
        debug: bool = False,
    ):
        if enabled and not api_key:
            raise RuntimeError("SARVAM_API_KEY is missing in .env")

        self.enabled               = enabled
        self.api_key               = api_key
        self.model                 = model
        self.language_code         = language_code
        self.sample_rate           = sample_rate
        self.high_vad_sensitivity  = high_vad_sensitivity
        # AudioIO calls send_audio() once per ~20ms mic frame, but Sarvam's
        # endpoint never returns a transcript for frames that small — each
        # gets stuck after START_SPEECH forever (confirmed by feeding
        # synthesized audio through in 20ms vs 200ms chunks: 20ms chunks
        # produced zero transcripts even after a 10s wait, 200ms chunks
        # worked immediately). Frames are buffered here and flushed in
        # send_chunk_ms batches instead of forwarding each one individually.
        self._send_chunk_bytes     = int(sample_rate * 2 * send_chunk_ms / 1000)
        self._send_buffer          = bytearray()
        self._send_lock            = threading.Lock()
        self.on_utterance          = on_utterance
        self.on_partial            = on_partial
        self.debug                 = debug

        self._ws              = None
        self._ws_thread       = None
        self._connected       = threading.Event()
        self._last_language   = "en-IN"

        self._stats = {
            "transcriptions": 0,
            "total_duration_sec": 0.0,
            "total_processing_sec": 0.0,
            "errors": 0,
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> bool:
        """Open WebSocket connection. Returns True when connected."""
        if not self.enabled:
            return False
        try:
            import websocket
        except ImportError:
            raise RuntimeError("websocket-client not installed. Run: pip install websocket-client")

        url = self.WS_URL_TEMPLATE.format(
            language_code=self.language_code,
            model=self.model,
            high_vad_sensitivity="true" if self.high_vad_sensitivity else "false",
        )
        self._ws = websocket.WebSocketApp(
            url,
            header={"api-subscription-key": self.api_key},
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        run_forever_kwargs = {"ping_interval": 10}
        # Corporate proxies (e.g. Zscaler) MITM TLS and re-sign with a root
        # CA that isn't in Python's trust store, even though it's trusted by
        # the OS/browser — causes CERTIFICATE_VERIFY_FAILED. Set
        # SARVAM_WS_SSL_VERIFY=0 in .env on those machines to skip
        # verification for this websocket only.
        if os.getenv("SARVAM_WS_SSL_VERIFY", "1") == "0":
            run_forever_kwargs["sslopt"] = {"cert_reqs": ssl.CERT_NONE}
        self._ws_thread = threading.Thread(
            target=self._ws.run_forever,
            kwargs=run_forever_kwargs,
            daemon=True,
        )
        self._ws_thread.start()
        connected = self._connected.wait(timeout=5.0)
        if not connected:
            raise RuntimeError("[SarvamStreamingSTT] Connection timed out")
        return True

    def send_audio(self, pcm16_frame: bytes) -> None:
        """Buffer a raw PCM16 audio frame and flush to Sarvam once enough
        audio has accumulated. Call from sounddevice callback.

        Sarvam's WS endpoint rejects binary frames — audio must be sent as a
        JSON text frame with base64-encoded audio (confirmed via a live
        "Invalid request: binary websocket frames are not supported" error),
        and "encoding" only accepts the literal "audio/wav" (confirmed via a
        live pydantic enum validation error) — so each flushed chunk is
        wrapped in a WAV header before encoding. Frames are batched (see
        send_chunk_ms in __init__) rather than sent individually — see note
        there on why per-frame sends never produced a transcript.
        """
        if not (self._ws and self._connected.is_set()):
            return
        with self._send_lock:
            self._send_buffer.extend(pcm16_frame)
            if len(self._send_buffer) < self._send_chunk_bytes:
                return
            chunk = bytes(self._send_buffer)
            self._send_buffer.clear()
        # _send_chunk (the actual ws.send()) intentionally runs OUTSIDE the
        # lock — only the buffer append/flush needs to be atomic. This is
        # safe only because send_audio() is called from a single thread
        # today (the sounddevice mic callback); if that ever changes,
        # websocket-client's send() is not guaranteed thread-safe against
        # concurrent callers and would need its own lock.
        self._send_chunk(chunk)

    def _send_chunk(self, pcm16_chunk: bytes) -> None:
        try:
            wav_bytes = _pcm16_to_wav(pcm16_chunk, self.sample_rate)
            payload = {
                "audio": {
                    "data": base64.b64encode(wav_bytes).decode("ascii"),
                    "encoding": "audio/wav",
                    "sample_rate": self.sample_rate,
                }
            }
            self._ws.send(json.dumps(payload))
        except Exception:
            pass

    def stop(self) -> None:
        """Close WebSocket connection cleanly."""
        with self._send_lock:
            if self._send_buffer and self._ws and self._connected.is_set():
                self._send_chunk(bytes(self._send_buffer))
            self._send_buffer.clear()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        self._connected.clear()

    # ── WebSocket handlers ────────────────────────────────────────────────────

    def _on_open(self, ws):
        self._connected.set()

    def _on_message(self, ws, message):
        try:
            # Binary frames aren't expected from Sarvam; skip defensively.
            if isinstance(message, (bytes, bytearray)):
                return

            data     = json.loads(message)
            msg_type = data.get("type", "")

            if self.debug:
                print(f"[SarvamStreamingSTT] << {message}")

            if msg_type == "events":
                # END_SPEECH is not used to trigger utterances — "data" is
                # the source of truth for finalized transcripts (see below).
                # START_SPEECH fires the instant speech begins, well before
                # "data" arrives (with HIGH_VAD_SENSITIVITY=0, "data" can be
                # several seconds delayed since it waits for a long pause).
                # It's used as the fast barge-in / speech-detected signal —
                # without it, the orchestrator's barge-in check (on_partial)
                # only fired once an utterance was already finalized, so
                # talking over the bot never interrupted playback in time
                # (observed live: two sentences spoken over the bot both got
                # queued and processed as separate turns *after* the bot
                # finished speaking on its own, instead of interrupting it).
                signal = data.get("data", {}).get("signal_type", "")
                if signal == "START_SPEECH" and self.on_partial:
                    self.on_partial("")

            elif msg_type == "data":
                payload    = data.get("data", {})
                transcript = (payload.get("transcript") or "").strip()
                language   = payload.get("language_code") or self._last_language
                if language:
                    self._last_language = language
                if transcript:
                    if self.on_partial:
                        self.on_partial(transcript)
                    self._fire_utterance(transcript)

        except Exception as e:
            print(f"[SarvamStreamingSTT] Message error: {e}")

    def _fire_utterance(self, transcript: str) -> None:
        """Call on_utterance with a finalized segment transcript."""
        full_transcript = transcript.strip()
        if not full_transcript or len(full_transcript) <= 1:
            return

        duration = len(full_transcript) / 10   # rough estimate
        self._stats["transcriptions"]     += 1
        self._stats["total_duration_sec"] += duration

        if self.on_utterance:
            self.on_utterance(full_transcript, self._last_language)

    def _on_error(self, ws, error):
        err = str(error)
        if "opcode=8" in err or "fin=1" in err:
            return   # normal close — not an error
        print(f"[SarvamStreamingSTT] Error: {error}")
        self._stats["errors"] += 1

    def _on_close(self, ws, code, msg):
        self._connected.clear()

    # ── Stats (same interface as other STT providers) ───────────────────────

    def get_stats(self) -> dict:
        return self._stats.copy()

    def reset_stats(self):
        self._stats = {"transcriptions": 0, "total_duration_sec": 0.0,
                       "total_processing_sec": 0.0, "errors": 0}

    def get_config(self) -> dict:
        return {
            "enabled":               self.enabled,
            "model":                 self.model,
            "language_code":         self.language_code,
            "high_vad_sensitivity":  self.high_vad_sensitivity,
        }
