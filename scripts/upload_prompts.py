"""Upload local prompts to Langfuse as CANDIDATE versions (not production).

This script:
  * Reads prompt bodies from `prompts_local/*.yaml`.
  * Creates a new version in Langfuse for each prompt that differs from the
    current `production` version (or that doesn't exist yet).
  * Labels the new versions with a non-production label (default: `candidate`).
  * DOES NOT touch the `production` label. Promotion to production is a
    manual step in the Langfuse UI.

Why: the old `seed_prompts.py` pushed straight to `production`, which made
it trivial to clobber hand-edits made in the Langfuse UI. That script has
been retired. Always review a candidate version in Langfuse before
promoting.

Usage:
    python -m scripts.upload_prompts                   # uploads all as 'candidate'
    python -m scripts.upload_prompts --label wip       # different non-prod label
    python -m scripts.upload_prompts --only wyr/mc/twist,wyr/mc/tally
    python -m scripts.upload_prompts --dry-run         # show would-be actions

Flags intentionally DISABLED:
    --label production   (rejected; promotion happens in the UI)
"""

from __future__ import annotations

import sys
from pathlib import Path

import click
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.table import Table

# Find repo-root .env (walks up from cwd) so a single .env serves the monorepo.
load_dotenv(find_dotenv(usecwd=True), override=False)

# Make `src.*` importable when run from the wyr-engine root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prompts import PROMPT_TEMPLATES, P  # noqa: E402
from src.tracing import get_langfuse  # noqa: E402

console = Console()

PRODUCTION_LABEL = "production"


def _diff_existing(lf, name: str, new_text: str, new_config: dict):
    """Return ('create' | 'update' | 'unchanged', existing_or_None).

    Compares against the CURRENT PRODUCTION version — if the local copy
    already matches what's live in Langfuse production, we skip the upload
    (no pointless new version).
    """
    try:
        existing = lf.get_prompt(name=name, label=PRODUCTION_LABEL, type="text")
    except Exception:
        return "create", None

    same_text = existing.prompt == new_text
    same_cfg = (existing.config or {}) == (new_config or {})
    return ("unchanged" if (same_text and same_cfg) else "update"), existing


@click.command()
@click.option(
    "--label",
    default="candidate",
    help=(
        "Label to apply to the new version (default: 'candidate'). "
        "Cannot be 'production' — promote in the Langfuse UI instead."
    ),
)
@click.option("--dry-run", is_flag=True, help="Show changes but do not write.")
@click.option(
    "--only",
    default=None,
    help="Comma-separated prompt names to push (default: all from PROMPT_TEMPLATES).",
)
def main(label: str, dry_run: bool, only: str | None):
    if label.lower() == PRODUCTION_LABEL:
        console.print(
            "[bold red]Refusing to upload with label 'production'.[/bold red]\n"
            "This script only uploads non-production candidate versions. "
            "To promote a version to production, open the Langfuse UI, "
            "review the candidate, and move the 'production' label manually."
        )
        sys.exit(2)

    lf = get_langfuse()
    if lf is None:
        console.print(
            "[bold red]Langfuse not configured.[/bold red] "
            "Set WYR_LANGFUSE_PUBLIC_KEY + WYR_LANGFUSE_SECRET_KEY in .env."
        )
        sys.exit(2)

    targets = list(PROMPT_TEMPLATES.keys())
    if only:
        wanted = {n.strip() for n in only.split(",") if n.strip()}
        unknown = wanted - set(targets)
        if unknown:
            console.print(f"[bold red]Unknown prompts:[/bold red] {sorted(unknown)}")
            console.print(f"Known: {sorted(targets)}")
            sys.exit(2)
        targets = [n for n in targets if n in wanted]

    table = Table(title=f"Uploading wyr prompts → label '{label}' (NOT production)")
    table.add_column("Name", style="bold")
    table.add_column("Action")
    table.add_column("Bytes")

    actions: list[tuple[str, str, str, dict]] = []

    for name in targets:
        spec = PROMPT_TEMPLATES[name]
        text = spec["text"]
        cfg = spec.get("config", {}) or {}
        action, _existing = _diff_existing(lf, name, text, cfg)
        actions.append((name, action, text, cfg))
        style = {
            "create": "green",
            "update": "yellow",
            "unchanged": "dim",
        }.get(action, "white")
        table.add_row(name, f"[{style}]{action}[/{style}]", str(len(text)))

    console.print(table)
    console.print(
        "[dim]'update' means the local body differs from the current "
        "Langfuse production — a new candidate version will be created "
        "but the production label will NOT move.[/dim]"
    )

    if dry_run:
        console.print("[dim]--dry-run: no changes written.[/dim]")
        return

    uploaded = 0
    for name, action, text, cfg in actions:
        if action == "unchanged":
            continue
        try:
            lf.create_prompt(
                name=name,
                type="text",
                prompt=text,
                labels=[label],
                config=cfg,
            )
            uploaded += 1
            console.print(
                f"  [green]✓[/green] uploaded [bold]{name}[/bold] "
                f"as candidate (label='{label}')"
            )
        except Exception as e:
            console.print(f"  [bold red]✗[/bold red] {name}: {e}")
            sys.exit(1)

    console.print(
        f"\n[bold green]Done.[/bold green] {uploaded} candidate version(s) "
        f"uploaded. Open Langfuse and promote to 'production' when ready."
    )


if __name__ == "__main__":
    main()
