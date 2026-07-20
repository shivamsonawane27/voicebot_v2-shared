"""
Entry point for the local demo frontend — same call flow as run_local_v2.py
(mic/speaker stay 100% local via sounddevice), plus a WebSocket broadcast of
the conversation transcript to a browser tab for display.

Usage: python run_frontend.py
"""
import pathlib
import time
import webbrowser

from src.app.main import (
    console, load_config, print_configuration, validate_config_or_exit,
    initialize_components, build_bot, print_stats,
)
from src.app.local_server import LocalEventServer

FRONTEND_HTML = pathlib.Path(__file__).parent / "frontend_local" / "index.html"


def _build_settings_snapshot(config: dict, bot) -> dict:
    """
    A deliberately non-technical view of the bot's config for the frontend's
    read-only settings panel — provider/model/voice/barge-in plus the live
    system prompt and greeting (read from `bot`, not `config`, since those
    are rendered with customer_context and are the actual text the bot
    uses — see OrchestratorV2.system_prompt / .greeting).
    """
    stt_provider = config["stt_provider"]
    stt_model = {
        "deepgram": config["deepgram_model"],
        "sarvam": config["sarvam_stt_model"],
    }.get(stt_provider, "?")

    tts_provider = config["tts_provider"]
    tts_voice = {
        "elevenlabs": config["elevenlabs_voice_id"] or "(default)",
        "sarvam": config["sarvam_speaker"],
    }.get(tts_provider, "?")
    tts_model = {
        "elevenlabs": config["elevenlabs_model_id"],
        "sarvam": config["sarvam_model"],
    }.get(tts_provider, "?")

    return {
        "stt_provider": stt_provider,
        "stt_model": stt_model,
        "tts_provider": tts_provider,
        "tts_voice": tts_voice,
        "tts_model": tts_model,
        "barge_in_enabled": config["enable_barge_in"],
        "fillers_enabled": config["enable_fillers"],
        "system_prompt": bot.system_prompt,
        "greeting": bot.greeting,
    }


def run():
    console.print("[bold green]🚀 Voicebot V2 — Local Demo Frontend[/bold green]")
    console.print("Loading configuration from .env file...\n")

    config = load_config()
    print_configuration(config)
    validate_config_or_exit(config)

    console.print("[cyan]Starting local event server...[/cyan]")
    server = LocalEventServer()
    server.start()
    console.print(f"[cyan]  WebSocket → ws://{server.host}:{server.port}[/cyan]")

    console.print("[cyan]Initializing components...[/cyan]")
    components = initialize_components(config)
    bot = build_bot(config, components, event_sink=server.event_sink)
    server.set_settings(_build_settings_snapshot(config, bot))

    console.print("[bold green]✓ Ready![/bold green]")
    console.print(f"Customer context: {list(components['customer_context'].keys())}")

    if FRONTEND_HTML.exists():
        console.print(f"[cyan]Opening {FRONTEND_HTML}...[/cyan]")
        webbrowser.open(FRONTEND_HTML.as_uri())
    else:
        console.print(f"[bold red]Warning: {FRONTEND_HTML} not found — open it manually.[/bold red]")

    console.print("\n[yellow]Waiting for you to click 'Start Call' in the browser "
                  "— Ctrl+C here to stop and view statistics[/yellow]\n")

    # Loop across multiple calls in the same process — run_loop() returns
    # normally as soon as one call ends (end_call intent, silence timeout,
    # or Ctrl+C during a call all resolve inside the orchestrator itself).
    # Without this loop the process used to exit — and take the WebSocket
    # server down with it — the instant a call ended, which is why clicking
    # "Start Call" again in the browser did nothing. Now the server stays
    # alive and waits for the browser to request each call, including the
    # first one — nothing starts speaking until the button is clicked.
    try:
        first_call = True
        while True:
            console.print("\n[dim]Waiting for call to start "
                          "(click 'Start Call' in the browser)...[/dim]")
            server.wait_for_start()
            if not first_call:
                bot.reset_session()
            first_call = False
            bot.run_loop()
            server.event_sink("call_ended", {})
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping...[/yellow]")
        print_stats(components)
        console.print("[green]Goodbye![/green]")
    finally:
        server.stop()


if __name__ == "__main__":
    run()
