"""Shared game-object models.

These Pydantic models are the typed surface that phase methods, prompt
formatters, and the event log all share. Anywhere you see `list[dict[str,
Any]]` in engine.py or prompts.py, it's because one of these didn't exist
yet — use the model.

Kept in a dedicated module (rather than in `events.py`) because Events and
Game-objects are conceptually distinct: an Event's `data` is an opaque JSON
blob that may contain any of these (or something else entirely), whereas a
game object is always strongly typed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


GameStatus = Literal["in_progress", "completed", "error"]


Verdict = Literal["right", "wrong", "unknown"]


class QAEntry(BaseModel):
    """One question/answer pair during the Q&A phase."""
    asker: str
    question: str
    answer: str


class Attestation(BaseModel):
    """A persona's final pick at the end of attest phase."""
    id: str
    name: str
    choice: str
    confidence: int = Field(ge=1, le=10)
    reasoning: str


class Judgement(BaseModel):
    """MC's verdict on one persona's attestation in light of the twist."""
    name: str
    verdict: Verdict
    reasoning: str


class Deduction(BaseModel):
    """An arbitrary point deduction the MC levies. `reason` is intentionally
    optional — part of the game's design is that the MC doesn't have to
    justify these."""
    target: str
    amount: int
    reason: str | None = None


class Reflection(BaseModel):
    """A persona's private, non-committal thought after hearing a Q&A exchange.

    Reflections live in a per-persona ledger on the Engine and are injected
    ONLY back into that same persona's subsequent prompts — never shared with
    other players. The game fiction is internal monologue.
    """
    persona_id: str
    text: str


class Imagining(BaseModel):
    """One widening-sample from a persona's inner imagination during the
    silent phase. The engine fires N parallel samples of the same widening
    prompt at high temperature, so each Imagining is a different facet the
    model surfaced — a sensory detail, a social implication, a hazard, a
    what-if, or a question back at the persona. The aggregate across samples
    is the "widening" the single silent-thought call can't produce.

    Imaginings live in a per-persona ledger on the Engine and flow into that
    same persona's later prompts (silent synthesis, ask-question,
    raise-hand, reflect) as unresolved wonderings — surfacing the pent-up
    curiosity the floor-closed rule otherwise bottles up.
    """
    persona_id: str
    text: str


class HandRaise(BaseModel):
    """A persona's response to the MC opening the floor in freeform phase.

    `raise_` is aliased to "raise" because `raise` is a Python keyword but the
    LLM emits it naturally in JSON. Both names work in/out thanks to
    `populate_by_name`.
    """
    model_config = ConfigDict(populate_by_name=True)
    raise_: bool = Field(alias="raise")
    question: str = ""


class PickChoice(BaseModel):
    """MC's decision during freeform phase: pick a persona to speak, or advance.

    `pick` is either a persona_id string or the literal "advance". `reason` is
    captured for the event log only — it is never fed back into persona prompts
    (opaqueness is the point of the freeform design).
    """
    pick: str
    reason: str = ""
