"""Event schema — the contract that survives storage backend swaps.

Storage (JSONL, Turso, …) lives in `storage.py`. This module defines only the
shape of events that flow through the engine.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from .phases import Phase

EventKind = Literal[
    "game_started",
    "scenario_announced",
    "phase_changed",
    "silent_thought",
    "rule_violation",
    "points_deducted",
    "question_asked",
    "question_answered",
    "hand_raised",
    "hand_passed",
    "mc_picked_asker",
    "mc_advanced_phase",
    "reflection",
    "imagine_called",
    "attestation",
    "twist_revealed",
    "judgement",
    "tally",
    "game_ended",
    "engine_error",
]


class Event(BaseModel):
    id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    ts: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    kind: EventKind
    phase: Phase
    actor: str | None = None  # "mc", "<persona_id>", or None for engine
    data: dict[str, Any] = Field(default_factory=dict)
