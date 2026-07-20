"""
Minimal local WebSocket broadcast server for the demo frontend.

Bridges OrchestratorV2's synchronous event_sink callback (called from
whatever thread the orchestrator happens to be running on at the time —
main loop, filler thread, TTS playback thread) into an async WebSocket
broadcast to any connected browser tab(s).

Audio never touches this server — mic capture and speaker playback stay
100% local via sounddevice (AudioIO), exactly as run_local_v2.py already
works. This server's only job is pushing transcript events (see
orchestrator.py's self._emit(...) call sites: user_text, bot_text,
greeting, filler, partial, latency) to the frontend for display. That's a
deliberately smaller scope than the old deleted server.py, which routed
mic/speaker audio through the browser via WebSocketAudioIO/BrowserTTS —
unnecessary complexity for a demo running on the same machine as the browser.
"""
import asyncio
import json
import threading
import time
from typing import Set

import websockets


class LocalEventServer:
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self._loop: asyncio.AbstractEventLoop = None
        self._clients: Set = set()
        self._thread: threading.Thread = None
        self._ready = threading.Event()
        self._server = None
        self._start_requested = threading.Event()
        self._settings: dict = None

    def start(self) -> None:
        """Starts the server in a background thread with its own asyncio event loop."""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise RuntimeError("LocalEventServer failed to start within 5s")

    def stop(self) -> None:
        if self._loop and self._server:
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)

    def event_sink(self, event_type: str, data: dict) -> None:
        """
        Pass this as OrchestratorV2's event_sink=. Thread-safe — safe to
        call from any thread, which matters here since orchestrator.py
        calls self._emit(...) from several different threads (main turn
        loop, filler playback thread, TTS playback callbacks).
        """
        if not self._loop:
            return
        message = json.dumps({"type": event_type, "data": data})
        asyncio.run_coroutine_threadsafe(self._broadcast(message), self._loop)

    def set_settings(self, data: dict) -> None:
        """
        Stores a read-only settings snapshot (STT/TTS provider+model+voice,
        barge-in, system prompt, greeting, ...) and pushes it to any
        already-connected clients. New clients also receive it immediately
        on connect (see handler in _serve below) — settings are static for
        the process lifetime, so unlike transcript events there's no risk
        of a client missing it due to connecting late.
        """
        self._settings = data
        self.event_sink("settings", data)

    def wait_for_start(self, timeout: float = None) -> bool:
        """
        Blocks the calling thread until a browser client sends a
        {"type": "start_call"} message, or timeout elapses. Used by
        run_frontend.py to launch subsequent calls in the same process
        after a previous call has ended, without a page reload.

        Polls in short slices rather than a single Event.wait(timeout) —
        on Windows, a blocking wait() with no/long timeout can swallow
        Ctrl+C for as long as it's blocked, since the console SIGINT isn't
        delivered until the underlying OS wait call returns on its own.
        Short slices give the interpreter frequent chances to raise
        KeyboardInterrupt so Ctrl+C here actually stops the process.
        """
        poll_interval = 0.25
        deadline = None if timeout is None else time.time() + timeout
        while True:
            slice_timeout = poll_interval if deadline is None else min(poll_interval, max(0.0, deadline - time.time()))
            if self._start_requested.wait(slice_timeout):
                self._start_requested.clear()
                return True
            if deadline is not None and time.time() >= deadline:
                return False

    # ── Internal ─────────────────────────────────────────────────────────

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        async def handler(websocket):
            self._clients.add(websocket)
            if self._settings is not None:
                try:
                    await websocket.send(json.dumps({"type": "settings", "data": self._settings}))
                except Exception:
                    pass
            try:
                async for raw in websocket:
                    try:
                        msg = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if msg.get("type") == "start_call":
                        self._start_requested.set()
            finally:
                self._clients.discard(websocket)

        self._server = await websockets.serve(handler, self.host, self.port)
        self._ready.set()
        await self._server.wait_closed()

    async def _broadcast(self, message: str) -> None:
        if not self._clients:
            return
        stale = set()
        for ws in list(self._clients):
            try:
                await ws.send(message)
            except Exception:
                stale.add(ws)
        self._clients -= stale

    async def _shutdown(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
