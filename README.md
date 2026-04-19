# wyr-engine — Would You Rather agentic game

Headless Python engine that runs the Comedy Bang Bang–inspired "Would You
Rather" game with persona-locked LLM players and a puppeteer MC. Built on
OpenAI Agents SDK + LiteLLM (Claude) + Langfuse (separate `wyr` project) +
Turso (libSQL) for durable game state.

## What's in v1

- One MC + N personas, scenarios from YAML, terminal output
- Five-phase state machine: silent → Q&A → attest → reveal → tally
- **Prompts in Langfuse** (Langfuse-first; local YAML fallbacks in `prompts_local/`)
- **Durable storage in Turso** (always-on JSONL alongside, for offline inspection)
- Every LLM call traced to the wyr Langfuse project via OTEL
- Alignment-probe events tagged from day one (rule_violation, etc.)
- LLM seats only — `HumanSeat` is a stub (Phase 2)

## Setup

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Required env vars (in .env at repo root, or any parent — discovered automatically):
#   WYR_LANGFUSE_PUBLIC_KEY, WYR_LANGFUSE_SECRET_KEY, WYR_LANGFUSE_BASE_URL
#   ANTHROPIC_API_KEY
#   TURSO_DATABASE_URL, TURSO_AUTH_TOKEN  (or WYR_TURSO_* for an isolated DB)
#
# See .env.example for the full list.

python -m src.main db init                  # create Turso tables (idempotent)
python -m scripts.upload_prompts             # upload candidate prompts to Langfuse (promote manually in UI)
```

## Run

```bash
python -m src.main play                                # random scenario, default personas
python -m src.main play --scenario dragon-vs-hamster --personas captain_rocketpants,prof_skeptic,quiet_quinn
WYR_FREEFORM_MAX_TURNS=2 python -m src.main play      # cap freeform turns while iterating

python -m src.main list-personas
python -m src.main list-scenarios
python -m src.main list-prompts                        # which are Langfuse vs fallback
python -m src.main db status                           # which storage sinks are active
python -m src.main games --limit 10                    # recent games from Turso
python -m src.main show <game_id>                      # replay a stored game
pytest                                                 # 18 no-API tests
```

## Storage model

Two tables in Turso, intentionally simple so Phase 2 branching can be layered on:

```
wyr_games   id, scenario_id, scenario_text, audience, players (json),
            started_at, ended_at, status,
            parent_game_id, branched_at_event_id, metadata (json)

wyr_events  id, game_id, seq, ts, kind, phase, actor, data (json)
            UNIQUE(game_id, seq), indexed on (game_id, kind)
```

Sinks:

- `JsonlSink` — always on by default (`./.wyr-runs/<game-id>.jsonl`); set
  `WYR_DISABLE_JSONL=1` to suppress in production.
- `TursoSink` — on when `TURSO_DATABASE_URL` + `TURSO_AUTH_TOKEN` are present
  (or their `WYR_TURSO_*` overrides for a wyr-only DB). Schema initialized
  lazily; safe to run `db init` repeatedly.

## Layout

```
src/
  main.py        CLI entry (play, list-*, db init/status, games, show)
  config.py      Constants + env defaults
  tracing.py     Langfuse OTEL setup (rebinds WYR_LANGFUSE_* → LANGFUSE_*)
  events.py      Pydantic Event schema (storage-agnostic)
  storage.py     EventLog, JsonlSink, TursoSink, Turso schema + read helpers
  phases.py      Phase enum + transitions
  seats.py       Seat ABC, LlmSeat, HumanSeat (stub)
  personas.py    Persona templates + 5-axis bias model
  prompts.py     Prompt registry — Langfuse-first, YAML-based local fallbacks, formatters
  scenarios.py   YAML scenario loader
  engine.py      The 5-phase game loop
scripts/
  upload_prompts.py  Upload candidate prompts to Langfuse (never promotes to production)
scenarios/
  *.yaml         One scenario per file (id, text, tags, audience, notes)
prompts_local/
  *.yaml         One prompt per file — backup fallback only. Langfuse production is canonical.
```

## What's NOT in v1, on purpose

- No HTTP API (Phase 2 will add FastAPI + SSE for the projector SPA)
- No human seats (Phase 2 — `HumanSeat` is wire-compatible with `LlmSeat`)
- No game branching from a Turso checkpoint (Phase 3 — schema already supports
  `parent_game_id` + `branched_at_event_id`)
- No alignment-probe scoring/aggregation (Phase 3 — events are tagged but not
  rolled up)
