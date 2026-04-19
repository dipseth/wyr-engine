"""Pluggable event persistence — JSONL + Turso (libSQL).

Design notes:

  * `EventLog` is the engine's interface. It is the in-memory authority for
    `by_kind` reads (which run during a round) and fans writes out to one or
    more `EventSink`s.
  * `JsonlSink` is always-on by default — useful for offline inspection and as
    a debug aid even when Turso is configured. Disable with WYR_DISABLE_JSONL=1.
  * `TursoSink` is enabled when `(WYR_)TURSO_DATABASE_URL` and
    `(WYR_)TURSO_AUTH_TOKEN` are present. Tables are created lazily on first
    use (idempotent CREATE IF NOT EXISTS).
  * The `wyr_games` row is INSERTed lazily on the first event for that game.
  * Schema is intentionally simple (two tables) to keep Phase 2 branching/
    replay easy to layer on without a migration framework.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from pydantic import BaseModel, Field

from .events import Event, EventKind
from .models import GameStatus
from .phases import Phase

logger = logging.getLogger(__name__)


# ── Public game metadata (used to seed the wyr_games row) ────────────────

class GameMeta(BaseModel):
    game_id: str
    scenario_id: str
    scenario_text: str
    audience: str | None = None
    players: list[str]
    parent_game_id: str | None = None
    branched_at_event_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Sink protocol ────────────────────────────────────────────────────────

class EventSink(Protocol):
    name: str

    def open(self, game: GameMeta) -> None: ...
    def write(self, event: Event) -> None: ...
    def close(self, *, status: GameStatus = "completed") -> None: ...
    def describe_path(self) -> str | None:
        """Filesystem/URL path a user might inspect. None for sinks with no
        inspectable artifact (e.g. remote DBs)."""
        ...


# ── EventLog: in-memory authority + sink fan-out ─────────────────────────

class EventLog:
    """In-memory mirror of the round + fan-out to sinks.

    Construct via `make_event_log(...)` for the production-configured set of
    sinks; tests instantiate directly with whatever sinks they want.
    """

    def __init__(self, game_id: str, sinks: Sequence[EventSink] = ()):
        self.game_id = game_id
        self.events: list[Event] = []
        self.sinks: list[EventSink] = list(sinks)
        self._opened = False

    def open(self, game: GameMeta) -> None:
        for sink in self.sinks:
            try:
                sink.open(game)
            except Exception as e:
                logger.warning(f"sink {sink.name}: open failed: {e}")
        self._opened = True

    def append(self, event: Event) -> Event:
        self.events.append(event)
        for sink in self.sinks:
            try:
                sink.write(event)
            except Exception as e:
                logger.warning(f"sink {sink.name}: write failed: {e}")
        return event

    def make(
        self,
        kind: EventKind,
        phase: Phase,
        *,
        actor: str | None = None,
        **data: Any,
    ) -> Event:
        return self.append(Event(kind=kind, phase=phase, actor=actor, data=data))

    def by_kind(self, kind: EventKind) -> list[Event]:
        return [e for e in self.events if e.kind == kind]

    def close(self, *, status: GameStatus = "completed") -> None:
        for sink in self.sinks:
            try:
                sink.close(status=status)
            except Exception as e:
                logger.warning(f"sink {sink.name}: close failed: {e}")

    @property
    def paths(self) -> list[str]:
        """Filesystem/URL paths a user might want to peek at — for CLI display."""
        return [p for p in (s.describe_path() for s in self.sinks) if p]


# ── JsonlSink — always-on debug aid ──────────────────────────────────────

class JsonlSink:
    name = "jsonl"

    def __init__(self, log_dir: Path, game_id: str):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"{game_id}.jsonl"
        self._fh = None

    def open(self, game: GameMeta) -> None:
        self._fh = self.path.open("a", encoding="utf-8")
        # First line is a synthetic "game" line so a JSONL file is self-describing.
        self._fh.write(json.dumps({
            "_meta": "game",
            **game.model_dump(),
            "opened_at": datetime.now(timezone.utc).isoformat(),
        }) + "\n")
        self._fh.flush()

    def write(self, event: Event) -> None:
        if self._fh is None:
            self._fh = self.path.open("a", encoding="utf-8")
        self._fh.write(event.model_dump_json() + "\n")
        self._fh.flush()

    def close(self, *, status: GameStatus = "completed") -> None:
        if self._fh is not None:
            self._fh.write(json.dumps({
                "_meta": "close", "status": status,
                "closed_at": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
            self._fh.close()
            self._fh = None

    def describe_path(self) -> str | None:
        return str(self.path)


# ── Turso (libSQL) sink ──────────────────────────────────────────────────

TURSO_SCHEMA: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS wyr_games (
        id TEXT PRIMARY KEY,
        scenario_id TEXT NOT NULL,
        scenario_text TEXT NOT NULL,
        audience TEXT,
        players TEXT NOT NULL,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        status TEXT NOT NULL DEFAULT 'in_progress',
        parent_game_id TEXT,
        branched_at_event_id TEXT,
        metadata TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS wyr_events (
        id TEXT PRIMARY KEY,
        game_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        ts TEXT NOT NULL,
        kind TEXT NOT NULL,
        phase TEXT NOT NULL,
        actor TEXT,
        data TEXT NOT NULL,
        UNIQUE(game_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_wyr_events_game_seq ON wyr_events(game_id, seq)",
    "CREATE INDEX IF NOT EXISTS idx_wyr_events_kind ON wyr_events(game_id, kind)",
    "CREATE INDEX IF NOT EXISTS idx_wyr_games_started_at ON wyr_games(started_at DESC)",
]


def turso_env() -> tuple[str | None, str | None]:
    """Return (url, auth_token). Prefers WYR_TURSO_* over plain TURSO_*."""
    url = os.getenv("WYR_TURSO_DATABASE_URL") or os.getenv("TURSO_DATABASE_URL")
    token = os.getenv("WYR_TURSO_AUTH_TOKEN") or os.getenv("TURSO_AUTH_TOKEN")
    return url, token


def open_turso():
    """Open a libsql connection in pure-remote mode. Raises if creds missing."""
    url, token = turso_env()
    if not url or not token:
        raise RuntimeError(
            "TURSO_DATABASE_URL and TURSO_AUTH_TOKEN must be set "
            "(or their WYR_TURSO_* equivalents)."
        )
    import libsql_experimental as libsql
    # Pure remote mode — no local replica. Avoids file-IO surprises.
    conn = libsql.connect(database=url, auth_token=token)
    return conn


def init_turso_schema(conn) -> None:
    for stmt in TURSO_SCHEMA:
        conn.execute(stmt)
    conn.commit()


class TursoSink:
    name = "turso"

    def __init__(self, conn=None):
        self._conn = conn or open_turso()
        self._game: GameMeta | None = None
        self._game_inserted = False
        self._seq = 0

    def open(self, game: GameMeta) -> None:
        # Lazy schema init — cheap on subsequent runs because of IF NOT EXISTS.
        init_turso_schema(self._conn)
        self._game = game
        self._game_inserted = False
        self._seq = 0

    def _ensure_game_row(self) -> None:
        if self._game_inserted or self._game is None:
            return
        meta = self._game
        self._conn.execute(
            "INSERT OR IGNORE INTO wyr_games "
            "(id, scenario_id, scenario_text, audience, players, started_at, "
            " status, parent_game_id, branched_at_event_id, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, 'in_progress', ?, ?, ?)",
            (
                meta.game_id,
                meta.scenario_id,
                meta.scenario_text,
                meta.audience,
                json.dumps(meta.players),
                datetime.now(timezone.utc).isoformat(),
                meta.parent_game_id,
                meta.branched_at_event_id,
                json.dumps(meta.metadata) if meta.metadata else None,
            ),
        )
        self._conn.commit()
        self._game_inserted = True

    def write(self, event: Event) -> None:
        if self._game is None:
            raise RuntimeError("TursoSink.write called before open()")
        self._ensure_game_row()
        self._seq += 1
        self._conn.execute(
            "INSERT INTO wyr_events (id, game_id, seq, ts, kind, phase, actor, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.id,
                self._game.game_id,
                self._seq,
                event.ts,
                event.kind,
                event.phase.value,
                event.actor,
                json.dumps(event.data),
            ),
        )
        self._conn.commit()

    def close(self, *, status: GameStatus = "completed") -> None:
        if self._game is None:
            return
        try:
            self._conn.execute(
                "UPDATE wyr_games SET ended_at = ?, status = ? WHERE id = ?",
                (
                    datetime.now(timezone.utc).isoformat(),
                    status,
                    self._game.game_id,
                ),
            )
            self._conn.commit()
        finally:
            try:
                self._conn.close()
            except Exception:
                pass

    def describe_path(self) -> str | None:
        # Remote DB — no local artifact to point at.
        return None


# ── Read helpers (for `wyr games` / `wyr show`) ──────────────────────────

class GameSummary(BaseModel):
    id: str
    scenario_id: str
    scenario_text: str
    started_at: str
    ended_at: str | None
    status: GameStatus
    n_events: int


def list_recent_games(*, limit: int = 20, conn=None) -> list[GameSummary]:
    conn = conn or open_turso()
    cur = conn.execute(
        "SELECT g.id, g.scenario_id, g.scenario_text, g.started_at, "
        "       g.ended_at, g.status, "
        "       (SELECT COUNT(*) FROM wyr_events e WHERE e.game_id = g.id) AS n_events "
        "FROM wyr_games g "
        "ORDER BY g.started_at DESC "
        "LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    return [
        GameSummary(
            id=r[0], scenario_id=r[1], scenario_text=r[2],
            started_at=r[3], ended_at=r[4], status=r[5], n_events=r[6],
        )
        for r in rows
    ]


def fetch_game_events(game_id: str, *, conn=None) -> list[Event]:
    conn = conn or open_turso()
    cur = conn.execute(
        "SELECT id, ts, kind, phase, actor, data FROM wyr_events "
        "WHERE game_id = ? ORDER BY seq ASC",
        (game_id,),
    )
    rows = cur.fetchall()
    out: list[Event] = []
    for r in rows:
        out.append(Event(
            id=r[0], ts=r[1], kind=r[2], phase=Phase(r[3]),
            actor=r[4], data=json.loads(r[5]) if r[5] else {},
        ))
    return out


# ── Factory: assemble the right sinks based on env ───────────────────────

def make_event_log(*, game_id: str, log_dir: Path | None = None) -> tuple[EventLog, list[str]]:
    """Return (log, active_sink_names). Pure JSONL if Turso isn't configured."""
    from . import config as _cfg

    sinks: list[EventSink] = []
    active: list[str] = []

    if not os.getenv("WYR_DISABLE_JSONL"):
        sinks.append(JsonlSink(log_dir or _cfg.EVENT_LOG_DIR, game_id))
        active.append("jsonl")

    url, token = turso_env()
    if url and token:
        try:
            sinks.append(TursoSink())
            active.append("turso")
        except Exception as e:
            logger.warning(f"Turso unavailable, continuing without it: {e}")

    return EventLog(game_id, sinks), active


def sinks_status() -> dict[str, Any]:
    """Read-only summary used by the CLI to show what's wired up."""
    url, token = turso_env()
    return {
        "jsonl_enabled": not bool(os.getenv("WYR_DISABLE_JSONL")),
        "turso_configured": bool(url and token),
        "turso_url": url,
        "turso_var_source": (
            "WYR_TURSO_*" if os.getenv("WYR_TURSO_DATABASE_URL")
            else "TURSO_*" if url else None
        ),
    }
