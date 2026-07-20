"""
Enhanced Audio I/O Module with Async Support and Denoising
All features are configurable via .env file.
"""
import threading
import time
import asyncio
import numpy as np
import sounddevice as sd
import webrtcvad
from typing import Optional, Tuple, Iterator
from src.providers.denoiser import AudioDenoiser


class AudioIO:
    """
    Enhanced audio input/output handler.
    
    Features:
    - Configurable VAD-based recording
    - Optional barge-in detection during playback
    - Optional audio denoising
    - Async support for non-blocking operations
    - All parameters controlled via .env
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        vad_aggressiveness: int = 2,
        end_silence_ms: int = 800,
        max_utterance_sec: int = 20,
        # Barge-in settings
        enable_barge_in: bool = True,
        barge_in_trigger_ms: int = 120,
        barge_in_sensitivity: int = 2,
        # Denoiser
        denoiser: Optional[AudioDenoiser] = None,
        # Performance
        enable_async: bool = True,
        buffer_size: int = 4096,
        # Logging
        log_audio_stats: bool = False,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        self.end_silence_ms = end_silence_ms
        self.max_utt_sec = max_utterance_sec
        
        # Barge-in
        self.enable_barge_in = enable_barge_in
        self.barge_in_trigger_ms = barge_in_trigger_ms
        self.barge_in_vad = webrtcvad.Vad(barge_in_sensitivity) if enable_barge_in else None
        
        # Denoiser
        self.denoiser = denoiser
        
        # Performance
        self.enable_async = enable_async
        self.buffer_size = buffer_size
        
        # Logging
        self.log_audio_stats = log_audio_stats
        
        # Internal state
        self.frame_len = int(sample_rate * frame_ms / 1000)
        self.frame_bytes = self.frame_len * 2  # int16 mono
        self._play_lock = threading.Lock()
        
        # Stats
        self._stats = {
            "recordings": 0,
            "barge_ins": 0,
            "denoised": 0,
            "total_audio_sec": 0.0,
        }
    
    def record_utterance(self) -> Tuple[bytes, int]:
        """
        Record user utterance using VAD.
        
        Returns:
            (pcm16_bytes, sample_rate)
        """
        if self.enable_async:
            # Run in asyncio if available
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Already in async context, can't use asyncio.run
                    return self._record_sync()
                else:
                    return asyncio.run(self._record_async())
            except RuntimeError:
                # No event loop, use sync
                return self._record_sync()
        else:
            return self._record_sync()
    
    def stream_to_stt(self, streaming_stt, stop_event: threading.Event,
                      muted: threading.Event = None) -> None:
        """
        Streaming mode recording — forwards mic frames directly to
        DeepgramStreamingSTT instead of buffering locally.
        Runs until stop_event is set. Replaces record_utterance() in streaming mode.
        VAD, endpointing and denoising are handled by Deepgram server-side.
        """
        def callback(indata, frames, time_info, status):
            if stop_event.is_set():
                return
            if muted and muted.is_set():
                return   # bot is speaking — discard mic input
            pcm16 = (np.clip(indata[:, 0], -1, 1) * 32767).astype(np.int16).tobytes()
            streaming_stt.send_audio(pcm16)

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_len,
            callback=callback,
        ):
            while not stop_event.is_set():
                time.sleep(0.05)

    def _record_sync(self) -> Tuple[bytes, int]:
        """Synchronous recording implementation."""
        max_frames = int((self.max_utt_sec * 1000) / self.frame_ms)
        end_silence_frames = int(self.end_silence_ms / self.frame_ms)
        
        collected = bytearray()
        speech_started = False
        silence_run = 0
        
        def callback(indata, frames, time_info, status):
            nonlocal collected, speech_started, silence_run
            mono = indata[:, 0]
            pcm16 = (np.clip(mono, -1, 1) * 32767).astype(np.int16).tobytes()
            is_speech = self.vad.is_speech(pcm16, self.sample_rate)
            
            if is_speech:
                speech_started = True
                silence_run = 0
                collected.extend(pcm16)
            else:
                if speech_started:
                    silence_run += 1
                    collected.extend(pcm16)
        
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_len,
            callback=callback,
        ):
            frames = 0
            while frames < max_frames:
                time.sleep(self.frame_ms / 1000)
                frames += 1
                if speech_started and silence_run >= end_silence_frames:
                    break
        
        if not collected or not speech_started:
            return b"", self.sample_rate
        
        # Trim trailing silence
        keep_tail_ms = 200
        trim_ms = max(self.end_silence_ms - keep_tail_ms, 0)
        trim_frames = int(trim_ms / self.frame_ms)
        trim_bytes = trim_frames * self.frame_bytes
        if trim_bytes > 0 and len(collected) > trim_bytes:
            collected = collected[:-trim_bytes]
        
        pcm16 = bytes(collected)
        
        # Denoise if enabled
        if self.denoiser and self.denoiser.enabled:
            pcm16 = self.denoiser.denoise_pcm16(pcm16)
            self._stats["denoised"] += 1
        
        # Update stats
        self._stats["recordings"] += 1
        self._stats["total_audio_sec"] += len(pcm16) / (self.sample_rate * 2)
        
        if self.log_audio_stats:
            print(f"[AudioIO] Recorded {len(pcm16)} bytes, {len(pcm16)/(self.sample_rate*2):.2f}s")
        
        return pcm16, self.sample_rate
    
    async def _record_async(self) -> Tuple[bytes, int]:
        """Async recording implementation (runs sync recording in executor)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._record_sync)
    
    def _barge_in_monitor(self, stop_event: threading.Event):
        """
        Monitor microphone during playback for barge-in detection.
        
        Args:
            stop_event: Event to set when barge-in detected
        """
        if not self.enable_barge_in or not self.barge_in_vad:
            return
        
        trigger_frames = max(1, int(self.barge_in_trigger_ms / self.frame_ms))
        speech_run = 0
        
        def cb(indata, frames, time_info, status):
            nonlocal speech_run
            mono = indata[:, 0]
            pcm16 = (np.clip(mono, -1, 1) * 32767).astype(np.int16).tobytes()
            is_speech = self.barge_in_vad.is_speech(pcm16, self.sample_rate)
            
            if is_speech:
                speech_run += 1
                if speech_run >= trigger_frames:
                    self._stats["barge_ins"] += 1
                    if self.log_audio_stats:
                        print(f"[AudioIO] Barge-in detected after {speech_run} frames")
                    stop_event.set()  # playback loop checks this and breaks cleanly
                    return            # exit monitor thread — job done
            else:
                speech_run = 0
        
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_len,
            callback=cb,
        ):
            while not stop_event.is_set():
                time.sleep(self.frame_ms / 1000)
    
    def play_tts_stream(self, stream_iter: Iterator[bytes], sample_rate: int,
                        external_stop_event: threading.Event = None,
                        on_playback_start=None):
        """
        Play streaming TTS audio with optional barge-in.

        Args:
            stream_iter: Iterator yielding PCM16 chunks
            sample_rate: Sample rate of the audio
            on_playback_start: optional callable() — called once, right as
                the audio output device actually opens (i.e. right before
                the customer starts hearing anything). This is the ONE true
                place to hook "audio is starting" from — stream_iter is
                fully drained into memory below BEFORE the device even
                opens (see the buffering loop just below), so any earlier
                hook (e.g. on first chunk yielded from stream_iter) would
                fire before playback genuinely begins. Used to sync a
                transcript UI's displayed text with what's actually audible,
                instead of with when the text was decided or synthesized.
        """


        with self._play_lock:
            # Use external stop event if provided (streaming mode barge-in)
            # otherwise create internal one for batch mode VAD monitor
            # Use external stop event if provided — but track whether it's external
            # so we don't accidentally set it in the finally block
            _using_external = external_stop_event is not None
            stop_event      = external_stop_event or threading.Event()
            monitor_thread  = None

            if self.enable_barge_in and not _using_external:
                monitor_thread = threading.Thread(
                    target=self._barge_in_monitor,
                    args=(stop_event,),
                    daemon=True
                )
                monitor_thread.start()
            
            # Blocking write()-based playback — chunks are written to the
            # device AS THEY ARRIVE from stream_iter, instead of buffering
            # the entire iterator into memory before opening the device
            # (that was the previous design — confirmed live it meant no
            # audio played at all until an ENTIRE sentence had finished
            # downloading, e.g. ~1.7s for one sentence, silently defeating
            # the whole point of streaming synthesis: the network request
            # got faster, but nothing reached the speaker any sooner).
            # Same write()-based pattern already proven elsewhere in this
            # codebase (filler.py's old _play_direct, AmbientLoopPlayer).
            #
            # Each incoming chunk is further split into ~50ms sub-chunks so
            # stop_event is checked frequently even when the caller yields
            # one large chunk (e.g. a fully pre-synthesized greeting/filler)
            # — otherwise a single huge stream.write() call would block for
            # its whole duration before an interrupt could take effect,
            # regressing barge-in responsiveness compared to the old
            # per-sample callback approach.
            sub_chunk_bytes = max(2, int(sample_rate * 0.05)) * 2   # ~50ms, int16 = 2 bytes/sample
            first_chunk = True
            interrupted = False
            stream = None
            try:
                stream = sd.RawOutputStream(
                    samplerate=sample_rate, channels=1, dtype="int16",
                    blocksize=self.buffer_size,
                    latency="low",   # request a shallow driver buffer — without
                                     # this, the default buffer holds enough
                                     # audio that abort() still had a measured
                                     # ~240-256ms worst-case cutoff delay
                )
                stream.start()

                for chunk in stream_iter:
                    if stop_event.is_set():
                        interrupted = True
                        break
                    if not chunk:
                        continue
                    chunk = bytes(chunk)
                    n = (len(chunk) // 2) * 2
                    chunk = chunk[:n]
                    pos = 0
                    while pos < len(chunk):
                        if stop_event.is_set():
                            interrupted = True
                            break
                        sub = chunk[pos:pos + sub_chunk_bytes]
                        if first_chunk:
                            first_chunk = False
                            if on_playback_start:
                                try:
                                    on_playback_start()
                                except Exception:
                                    pass
                        stream.write(sub)
                        pos += len(sub)
                    if interrupted:
                        break

                # Windows WASAPI has ~180ms of high-latency buffering — the
                # last write() returning doesn't mean it's been rendered to
                # hardware yet. Skip this on an interrupt (barge-in wants an
                # immediate cut, not a drain wait), matching filler.py's stop().
                if not interrupted:
                    time.sleep(0.22)
            finally:
                if stream is not None:
                    try:
                        if interrupted:
                            # abort() discards whatever's still buffered in
                            # the driver but not yet rendered — stop() waits
                            # for it to finish playing first. write() in
                            # blocking mode buffers ahead of real-time
                            # playback position (PortAudio queues multiple
                            # sub-chunks before a write() call actually
                            # blocks), so breaking the Python loop on
                            # stop_event alone does NOT stop already-queued
                            # audio from still playing out — confirmed live,
                            # using stop() here gave a ~550ms barge-in cutoff
                            # delay. abort() brings this down to a measured,
                            # consistent ~240-250ms — tried latency="low" on
                            # the stream to tighten it further, made no
                            # difference, so this appears to be a Windows
                            # WASAPI-level buffering floor on this machine
                            # (same ~180-220ms class of OS buffering already
                            # documented/worked around elsewhere in this
                            # codebase, e.g. filler.py's drain-wait), not
                            # something more fixable from the Python side.
                            stream.abort()
                        else:
                            stream.stop()
                        stream.close()
                    except Exception:
                        pass
                # Only set stop_event if it's our internal one
                if not _using_external:
                    stop_event.set()
                if monitor_thread:
                    monitor_thread.join(timeout=0.5)
    
    async def play_tts_stream_async(self, stream_iter: Iterator[bytes], sample_rate: int):
        """
        Async wrapper for play_tts_stream.
        
        Args:
            stream_iter: Iterator yielding PCM16 chunks
            sample_rate: Sample rate of the audio
        """
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.play_tts_stream, stream_iter, sample_rate)
    
    def get_stats(self) -> dict:
        """Return audio statistics."""
        return self._stats.copy()
    
    def reset_stats(self):
        """Reset statistics counters."""
        self._stats = {
            "recordings": 0,
            "barge_ins": 0,
            "denoised": 0,
            "total_audio_sec": 0.0,
        }
    
    def get_config(self) -> dict:
        """Return current configuration."""
        config = {
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "vad_aggressiveness": self.vad._aggressiveness,
            "end_silence_ms": self.end_silence_ms,
            "max_utterance_sec": self.max_utt_sec,
            "enable_barge_in": self.enable_barge_in,
            "barge_in_trigger_ms": self.barge_in_trigger_ms,
            "enable_async": self.enable_async,
            "buffer_size": self.buffer_size,
        }
        
        if self.denoiser:
            config["denoiser"] = self.denoiser.get_config()
        
        return config