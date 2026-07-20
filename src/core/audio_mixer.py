"""
Background SFX mixing — loads short ambient clips (e.g. keyboard typing)
and mixes them at low volume under filler speech, to give the impression
of an executive actively looking something up rather than just waiting.

WAV is decoded via the stdlib `wave` module (no external dependency). MP3
requires pydub + ffmpeg (same requirement the project already has for
DECODE_MP3) — if ffmpeg isn't installed, MP3 files are skipped with a clear
warning rather than crashing startup.
"""
import glob
import os
import threading
import wave
from typing import List, Optional

import numpy as np

TARGET_SAMPLE_RATE = 16000


def _resample_if_needed(samples: np.ndarray, orig_rate: int) -> np.ndarray:
    if orig_rate == TARGET_SAMPLE_RATE:
        return samples
    from scipy.signal import resample
    n_target = int(len(samples) * TARGET_SAMPLE_RATE / orig_rate)
    return resample(samples, n_target).astype(np.float32)


def _to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
    if channels <= 1:
        return samples
    return samples.reshape(-1, channels).mean(axis=1)


def _load_wav(path: str) -> Optional[bytes]:
    with wave.open(path, "rb") as wf:
        channels   = wf.getnchannels()
        sampwidth  = wf.getsampwidth()
        rate       = wf.getframerate()
        raw        = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        # Only 16-bit PCM supported directly — anything else would need
        # per-width decoding we don't have a use case for here.
        raise ValueError(f"unsupported sample width {sampwidth*8}-bit (need 16-bit PCM)")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    samples = _to_mono(samples, channels)
    samples = _resample_if_needed(samples, rate)
    return samples.astype(np.int16).tobytes()


def _load_mp3(path: str) -> Optional[bytes]:
    from pydub import AudioSegment
    audio = AudioSegment.from_mp3(path).set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE)
    samples = np.array(audio.get_array_of_samples()).astype(np.int16)
    return samples.tobytes()


def load_sfx_clips(folder: str, console=None) -> List[bytes]:
    """Loads every .wav/.mp3 in folder as 16-bit PCM mono 16kHz. Never raises — bad/missing files are skipped with a warning."""
    clips: List[bytes] = []
    if not os.path.isdir(folder):
        return clips
    paths = sorted(
        p for p in glob.glob(os.path.join(folder, "*"))
        if p.lower().endswith((".wav", ".mp3"))
    )
    for path in paths:
        try:
            if path.lower().endswith(".wav"):
                pcm = _load_wav(path)
            else:
                pcm = _load_mp3(path)
            if pcm:
                clips.append(pcm)
        except Exception as e:
            msg = f"  Warning: couldn't load SFX clip {path}: {e}"
            if console:
                console.print(f"[yellow]{msg}[/yellow]")
            else:
                print(msg)
    return clips


def mix_background(speech_pcm: bytes, sfx_clip: bytes, volume: float = 0.07) -> bytes:
    """
    Loops sfx_clip to cover speech_pcm's duration and mixes it in at low
    volume. volume is a linear amplitude multiplier — 0.07 is quiet enough
    to read as ambient background, not a competing sound.
    """
    if not sfx_clip:
        return speech_pcm

    speech = np.frombuffer(speech_pcm, dtype=np.int16).astype(np.float32)
    sfx    = np.frombuffer(sfx_clip, dtype=np.int16).astype(np.float32)
    if len(sfx) == 0 or len(speech) == 0:
        return speech_pcm

    reps = len(speech) // len(sfx) + 1
    sfx_tiled = np.tile(sfx, reps)[:len(speech)]

    mixed = speech + sfx_tiled * volume
    mixed = np.clip(mixed, -32768, 32767).astype(np.int16)
    return mixed.tobytes()


def load_single_clip(path: str, console=None) -> Optional[bytes]:
    """Loads one .wav/.mp3 file as 16-bit PCM mono 16kHz. Returns None (with a warning) instead of raising on failure/missing file."""
    if not path or not os.path.isfile(path):
        return None
    try:
        return _load_wav(path) if path.lower().endswith(".wav") else _load_mp3(path)
    except Exception as e:
        msg = f"  Warning: couldn't load audio clip {path}: {e}"
        if console:
            console.print(f"[yellow]{msg}[/yellow]")
        else:
            print(msg)
        return None


class AmbientLoopPlayer:
    """
    Loops a background ambience clip (e.g. office chatter) continuously at
    low volume on its OWN dedicated audio output stream, independent of
    whatever else is playing (filler speech, the real answer, or silence
    while listening) — confirmed live that this system's audio backend
    supports multiple simultaneous output streams, so this genuinely mixes
    underneath everything else rather than needing to be woven into each
    individual TTS call the way the typing SFX is.

    Usage:
        player = AmbientLoopPlayer(pcm, volume=0.03)
        player.start()   # call once, e.g. when the call starts
        ...
        player.stop()    # call once, e.g. when the call ends
    """

    def __init__(self, pcm: bytes, sample_rate: int = TARGET_SAMPLE_RATE,
                 volume: float = 0.03, chunk_ms: int = 100):
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * volume
        self._pcm = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
        self.sample_rate = sample_rate
        self._chunk_bytes = int(sample_rate * chunk_ms / 1000) * 2   # int16 = 2 bytes/sample
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()   # guards the check-then-start below

    def start(self) -> None:
        # Without this lock, two near-simultaneous start() calls could both
        # see "no thread running" before either assigns self._thread,
        # spawning two competing RawOutputStream writers to the same device.
        with self._start_lock:
            if not self._pcm or (self._thread and self._thread.is_alive()):
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        import sounddevice as sd
        stream = None
        try:
            stream = sd.RawOutputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16", blocksize=1024,
            )
            stream.start()
            n = len(self._pcm)
            pos = 0
            while not self._stop_event.is_set():
                end = pos + self._chunk_bytes
                if end >= n:
                    # Wrap around for a seamless loop instead of a silent gap at the boundary.
                    chunk = self._pcm[pos:] + self._pcm[:end - n]
                    pos = end - n
                else:
                    chunk = self._pcm[pos:end]
                    pos = end
                stream.write(chunk)
        except Exception as e:
            print(f"[AmbientLoopPlayer] Error: {e}")
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
