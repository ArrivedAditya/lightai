"""Typer CLI for LightAI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer

from lightai.ai import LightAI
from lightai.config import ProcessMode
from lightai.thread import Stage, Thread

app = typer.Typer(
    name="lightai",
    help="LightAI: combine smaller Sense, Processing, and Movement modules on a Thread.",
    no_args_is_help=True,
)

ConfigOpt = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to YAML config."),
]
TraceOpt = Annotated[
    bool,
    typer.Option("--trace", "-t", help="Print Thread execution trace."),
]


def _print_traces(thread: Thread) -> None:
    typer.echo("\n--- Thread Trace ---")
    for ev in thread.traces:
        line = (
            f"[{ev.step}] {ev.stage.value:7s} | {ev.module_id:<15s} | "
            f"{ev.action:<5s} | {ev.latency_ms:.1f}ms"
        )
        if ev.details:
            line += f" | {ev.details}"
        typer.echo(line)


@app.command()
def run(
    prompt: Annotated[str, typer.Argument(help="User stimulus/prompt to process.")],
    config: ConfigOpt = Path("lightai.example.yaml"),
    mode: Annotated[
        ProcessMode | None,
        typer.Option("--mode", "-m", help="Override process mode."),
    ] = None,
    trace: TraceOpt = False,
) -> None:
    """Run a single stimulus through Sense -> Processing -> Movement."""
    ai = LightAI.from_config(config)
    reply, thread = asyncio.run(ai.chat(prompt, process_mode=mode))
    typer.echo(reply)
    if trace:
        _print_traces(thread)


@app.command()
def chat(
    config: ConfigOpt = Path("lightai.example.yaml"),
    trace: TraceOpt = False,
) -> None:
    """Start an interactive multi-turn chat session over one shared Thread."""
    ai = LightAI.from_config(config)
    thread = ai.create_thread()
    typer.echo(f"LightAI ({ai.name}) ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            prompt = typer.prompt("you")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        start_idx = len(thread.traces)
        reply, thread = asyncio.run(ai.chat(prompt, thread=thread))
        typer.echo(f"\nlightai> {reply}\n")
        if trace:
            for ev in thread.traces[start_idx:]:
                typer.echo(f"  [{ev.step}] {ev.stage.value} | {ev.module_id} | {ev.latency_ms:.1f}ms")


@app.command()
def modules(
    config: ConfigOpt = Path("lightai.example.yaml"),
) -> None:
    """List registered Sense, Processing, and Movement modules and check health."""
    ai = LightAI.from_config(config)
    health = asyncio.run(ai.modules.health_check_all())
    for stage in (Stage.SENSE, Stage.REFLEX, Stage.PROCESS, Stage.MOVE):
        typer.echo(f"\n[{stage.value.upper()}]")
        mods = ai.modules.get_stage(stage, enabled_only=False)
        if not mods:
            typer.echo("  (none)")
            continue
        for mod in mods:
            status = "healthy" if health.get(mod.id) else "unreachable"
            state = "enabled" if mod.enabled else "disabled"
            typer.echo(f"  - {mod.id} ({mod.name}) | {state} | {status} | caps={mod.capabilities}")


@app.command()
def serve(
    config: ConfigOpt = Path("lightai.example.yaml"),
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
) -> None:
    """Start the optional OpenAI-compatible HTTP server."""
    try:
        import uvicorn

        from lightai.server import create_app
    except ImportError as exc:
        typer.echo(
            "Server dependencies not installed. Install with: uv sync --extra server",
            err=True,
        )
        raise typer.Exit(code=1) from exc

    ai = LightAI.from_config(config)
    fastapi_app = create_app(ai)
    uvicorn.run(fastapi_app, host=host, port=port)
