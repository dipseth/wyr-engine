"""CLI entry — `python -m src.main play [...]`.

Phase 1: a single command that runs one game to the terminal with rich output,
plus list/inspect commands for personas, scenarios, and prompts.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import click
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Walk up from cwd to locate the repo-root .env so a single .env serves the monorepo.
load_dotenv(find_dotenv(usecwd=True), override=False)

from . import personas, routing, scenarios  # noqa: E402
from .engine import build_engine  # noqa: E402
from .events import Event  # noqa: E402
from .prompts import P, warm_cache  # noqa: E402
from .storage import (  # noqa: E402
    fetch_game_events,
    init_turso_schema,
    list_recent_games,
    open_turso,
    sinks_status,
    turso_env,
)
from .tracing import flush_tracing, setup_tracing  # noqa: E402

console = Console()


# ── Rich event renderer ───────────────────────────────────────────────────

_PHASE_STYLE = {
    "init": "dim",
    "silent": "cyan",
    "questions": "yellow",
    "attest": "magenta",
    "reveal": "bold red",
    "tally": "bold green",
    "done": "dim",
}

_KIND_LABEL = {
    "game_started": ("⚡", "bold white"),
    "scenario_announced": ("🎤", "bold cyan"),
    "phase_changed": ("→", "dim"),
    "silent_thought": ("💭", "cyan"),
    "rule_violation": ("⚠️ ", "yellow"),
    "points_deducted": ("➖", "red"),
    "question_asked": ("❓", "yellow"),
    "question_answered": ("📣", "green"),
    "attestation": ("🗳️ ", "magenta"),
    "twist_revealed": ("🌀", "bold red"),
    "judgement": ("⚖️ ", "red"),
    "tally": ("🏆", "bold green"),
    "game_ended": ("✓", "dim"),
    "engine_error": ("✗", "bold red"),
}


def _render_event(evt: Event) -> None:
    icon, style = _KIND_LABEL.get(evt.kind, ("•", "white"))
    actor = f"[{evt.actor}]" if evt.actor else ""

    if evt.kind == "phase_changed":
        prev = evt.data.get("prev", "?")
        nxt = evt.data.get("next", "?")
        console.rule(f"[{_PHASE_STYLE.get(nxt, 'white')}]Phase: {prev} → {nxt}",
                     style=_PHASE_STYLE.get(nxt, "white"))
        return

    if evt.kind == "scenario_announced":
        console.print(Panel(
            Text(evt.data.get("scenario", ""), style="bold"),
            title="[bold cyan]Would You Rather…[/bold cyan]",
            border_style="cyan",
        ))
        return

    if evt.kind == "twist_revealed":
        console.print(Panel(
            Text(evt.data.get("twist", ""), style="italic"),
            title="[bold red]🌀 PLOT TWIST[/bold red]",
            border_style="red",
        ))
        return

    if evt.kind == "tally":
        console.print(Panel(
            Text(evt.data.get("narration", ""), style="bold"),
            title="[bold green]🏆 Tally[/bold green]",
            border_style="green",
        ))
        return

    if evt.kind == "attestation":
        console.print(
            f"  {icon} [{style}]{evt.data.get('name', evt.actor)}[/{style}] "
            f"chose [bold]{evt.data.get('choice', '?')}[/bold] "
            f"(conf {evt.data.get('confidence', '?')}/10) — "
            f"[italic]{evt.data.get('reasoning', '')}[/italic]"
        )
        return

    if evt.kind == "judgement":
        verdict = evt.data.get("verdict", "?")
        v_style = "green" if verdict == "right" else "red" if verdict == "wrong" else "yellow"
        console.print(
            f"  {icon} [{v_style}]{evt.data.get('name', '?')}: {verdict.upper()}[/{v_style}] "
            f"— {evt.data.get('reasoning', '')}"
        )
        return

    text_field = next(
        (evt.data[k] for k in ("text", "question", "answer", "narration", "evidence", "error")
         if k in evt.data),
        "",
    )
    console.print(f"  {icon} [{style}]{actor}[/{style}] {text_field}")


# ── CLI ───────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """Would You Rather agentic game engine."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")


@cli.command()
@click.option(
    "--personas", "personas_csv",
    default="captain_rocketpants,prof_skeptic",
    help="Comma-separated persona ids (see `list-personas`).",
)
@click.option(
    "--scenario", "scenario_id",
    default=None,
    help="Scenario id from the YAML directory. Default: random pick.",
)
@click.option(
    "--scenarios-dir",
    default=None,
    help="Override scenarios directory (also via WYR_SCENARIOS_DIR).",
)
@click.option(
    "--default-model", "--model", "default_model",
    default=None,
    help=(
        "Default model for all seats. Accepts a concrete LiteLLM model string "
        "(`anthropic/claude-sonnet-4-6`) or a profile alias (`smart`/`balanced`"
        "/`fast`/`creative`). `--model` is an alias. Default: WYR_DEFAULT_MODEL."
    ),
)
@click.option(
    "--mc-model",
    default=None,
    help="Override the MC seat's model (concrete string or profile alias).",
)
@click.option(
    "--persona-model", "persona_models",
    multiple=True,
    metavar="ID=MODEL",
    help=(
        "Per-persona model override. Repeatable. Example: "
        "--persona-model captain_rocketpants=creative "
        "--persona-model prof_skeptic=smart"
    ),
)
@click.option("--seed", type=int, default=None, help="Random seed for scenario pick.")
def play(personas_csv: str, scenario_id: str | None, scenarios_dir: str | None,
         default_model: str | None, mc_model: str | None,
         persona_models: tuple[str, ...], seed: int | None):
    """Run one round to the terminal."""
    setup_tracing()

    # Validate personas
    persona_ids = [p.strip() for p in personas_csv.split(",") if p.strip()]
    unknown = [p for p in persona_ids if p not in personas.list_ids()]
    if unknown:
        console.print(f"[bold red]Unknown personas:[/bold red] {unknown}")
        console.print(f"Known: {personas.list_ids()}")
        sys.exit(2)

    # Resolve model assignment: env baseline + CLI overrides
    try:
        assignment = routing.apply_cli_overrides(
            routing.from_env(),
            default_model=default_model,
            mc_model=mc_model,
            persona_pairs=persona_models,
        )
    except ValueError as e:
        console.print(f"[bold red]{e}[/bold red]")
        sys.exit(2)

    # Resolve scenario
    dir_path = Path(scenarios_dir).expanduser().resolve() if scenarios_dir else None
    try:
        scenario = (
            scenarios.get_by_id(scenario_id, dir_path) if scenario_id
            else scenarios.pick_random(dir_path, seed=seed)
        )
    except (KeyError, RuntimeError) as e:
        console.print(f"[bold red]{e}[/bold red]")
        sys.exit(2)

    # Surface prompt source so users can see Langfuse vs fallback at a glance
    cache = warm_cache()
    lf_count = sum(1 for v in cache.values() if v)
    fb_count = len(cache) - lf_count
    console.print(
        f"[dim]prompts: {lf_count} from Langfuse, {fb_count} from local fallback[/dim]"
    )
    if fb_count and lf_count == 0:
        console.print(
            "[yellow]No prompts found in Langfuse. "
            "Run `python -m scripts.upload_prompts` to upload candidate "
            "versions, then promote them to 'production' in the Langfuse UI.[/yellow]"
        )

    # Show the resolved model assignment before we build (so misconfig is visible)
    _render_assignment(assignment, persona_ids)

    try:
        engine, active_sinks = build_engine(
            persona_ids=persona_ids,
            scenario=scenario,
            assignment=assignment,
            on_event=_render_event,
        )
    except RuntimeError as e:
        console.print(f"[bold red]{e}[/bold red]")
        sys.exit(2)

    sinks_label = ", ".join(active_sinks) or "none"
    console.print(f"[dim]storage sinks: {sinks_label}[/dim]")
    console.print(
        f"[dim]game_id={engine.game_id}  scenario={scenario.id}  "
        f"log_paths={engine.log.paths or '<none>'}[/dim]\n"
    )

    try:
        asyncio.run(engine.run())
    finally:
        flush_tracing()


def _render_assignment(assignment: routing.ModelAssignment, persona_ids: list[str]) -> None:
    """Print the resolved model-per-seat table."""
    snap = assignment.snapshot(persona_ids)
    table = Table(title="Model assignment")
    table.add_column("seat", style="bold")
    table.add_column("resolved model")
    table.add_column("via", style="dim")
    # MC row
    mc_via = "explicit" if assignment.mc else "default"
    table.add_row("mc", snap["mc"], mc_via)
    for pid in persona_ids:
        via = "explicit" if pid in assignment.personas else "default"
        table.add_row(pid, snap[pid], via)
    console.print(table)


@cli.command("list-personas")
def list_personas_cmd():
    """List available persona ids."""
    table = Table(title="Personas")
    table.add_column("id", style="bold")
    table.add_column("name")
    table.add_column("costume")
    for pid in personas.list_ids():
        p = personas.get(pid)
        table.add_row(pid, p.name, p.costume)
    console.print(table)


@cli.command("list-scenarios")
@click.option("--scenarios-dir", default=None,
              help="Override scenarios directory (also via WYR_SCENARIOS_DIR).")
def list_scenarios_cmd(scenarios_dir: str | None):
    """List scenarios from the YAML directory."""
    dir_path = Path(scenarios_dir).expanduser().resolve() if scenarios_dir else None
    items = scenarios.load_all(dir_path)
    if not items:
        console.print(f"[yellow]No scenarios found in {dir_path or '<default>'}[/yellow]")
        return
    table = Table(title=f"Scenarios ({len(items)})")
    table.add_column("id", style="bold")
    table.add_column("text")
    table.add_column("tags", style="dim")
    for s in items:
        table.add_row(s.id, s.text, ", ".join(s.tags))
    console.print(table)


@cli.command("list-prompts")
def list_prompts_cmd():
    """Show all prompt names + which source serves each one right now."""
    setup_tracing()
    cache = warm_cache()
    table = Table(title="Prompts")
    table.add_column("name", style="bold")
    table.add_column("source")
    for name in P.all():
        src = "[green]Langfuse[/green]" if cache.get(name) else "[yellow]local fallback[/yellow]"
        table.add_row(name, src)
    console.print(table)


@cli.command("list-profiles")
def list_profiles_cmd():
    """Show the built-in model profile aliases (smart/balanced/fast/creative)."""
    table = Table(title="Model profiles")
    table.add_column("alias", style="bold")
    table.add_column("resolves to")
    table.add_column("provider env", style="dim")
    for alias, model in routing.PROFILES.items():
        env_var = routing.provider_env_for(model) or "—"
        present = "[green]✓[/green]" if env_var != "—" and os.getenv(env_var) else "[yellow]unset[/yellow]"
        table.add_row(alias, model, f"{env_var} {present}")
    console.print(table)


@cli.group()
def db():
    """Turso (libSQL) database commands."""
    pass


@db.command("init")
def db_init():
    """Create wyr_games + wyr_events tables (idempotent CREATE IF NOT EXISTS)."""
    status = sinks_status()
    if not status["turso_configured"]:
        console.print("[bold red]Turso not configured.[/bold red] "
                      "Set TURSO_DATABASE_URL + TURSO_AUTH_TOKEN in .env.")
        sys.exit(2)
    console.print(f"[dim]Connecting to {status['turso_url']} "
                  f"(via {status['turso_var_source']})…[/dim]")
    conn = open_turso()
    init_turso_schema(conn)
    console.print("[bold green]✓[/bold green] schema ready (wyr_games, wyr_events)")


@db.command("status")
def db_status():
    """Show storage sink configuration."""
    s = sinks_status()
    table = Table(title="Storage sinks")
    table.add_column("sink", style="bold")
    table.add_column("status")
    table.add_column("detail", style="dim")
    table.add_row(
        "jsonl",
        "[green]on[/green]" if s["jsonl_enabled"] else "[yellow]off[/yellow]",
        "writes to ./.wyr-runs/<game-id>.jsonl",
    )
    table.add_row(
        "turso",
        "[green]on[/green]" if s["turso_configured"] else "[yellow]off[/yellow]",
        f"{s['turso_url']} (via {s['turso_var_source']})" if s["turso_configured"]
        else "set TURSO_DATABASE_URL + TURSO_AUTH_TOKEN to enable",
    )
    console.print(table)


@cli.command("games")
@click.option("--limit", default=20, help="How many recent games to show.")
def games_cmd(limit: int):
    """List recent games stored in Turso (newest first)."""
    if not turso_env()[0]:
        console.print("[yellow]Turso not configured.[/yellow]")
        sys.exit(2)
    rows = list_recent_games(limit=limit)
    if not rows:
        console.print("[dim](no games yet — run `wyr play`)[/dim]")
        return
    table = Table(title=f"Recent games ({len(rows)})")
    table.add_column("id", style="bold")
    table.add_column("scenario", style="cyan")
    table.add_column("status")
    table.add_column("events", justify="right")
    table.add_column("started", style="dim")
    for r in rows:
        st_style = {"completed": "green", "in_progress": "yellow", "error": "red"}.get(r.status, "white")
        table.add_row(
            r.id,
            r.scenario_id,
            f"[{st_style}]{r.status}[/{st_style}]",
            str(r.n_events),
            r.started_at,
        )
    console.print(table)


@cli.command("show")
@click.argument("game_id")
def show_cmd(game_id: str):
    """Replay a stored game's events to the terminal."""
    if not turso_env()[0]:
        console.print("[yellow]Turso not configured. Open the JSONL log directly.[/yellow]")
        sys.exit(2)
    events = fetch_game_events(game_id)
    if not events:
        console.print(f"[red]No events for game {game_id}[/red]")
        sys.exit(1)
    console.print(f"[dim]{len(events)} events for {game_id}[/dim]\n")
    for evt in events:
        _render_event(evt)


if __name__ == "__main__":
    cli()
