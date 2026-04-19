"""Persona templates indexed by bias-axis vector.

Five axes (per the orchestration framing):
  - risk        : variance-seeking | variance-averse
  - horizon     : present | long-view
  - info        : low-appetite | high-appetite      (asks 1 vs many questions)
  - commitment  : anchors-hard | updates-fluidly
  - conformity  : conformist | independent

The persona prompt is parameterized by these axes plus a "costume" (kid-friendly
character voice). The MC's twist generation reads stated reasoning, so personas
must explain *why* they chose what they chose — that exposed reasoning is the
load-bearing surface the MC can later flip.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Risk = Literal["variance-seeking", "variance-averse"]
Horizon = Literal["present", "long-view"]
Info = Literal["low-appetite", "high-appetite"]
Commitment = Literal["anchors-hard", "updates-fluidly"]
Conformity = Literal["conformist", "independent"]


class BiasAxes(BaseModel):
    risk: Risk
    horizon: Horizon
    info: Info
    commitment: Commitment
    conformity: Conformity


class Persona(BaseModel):
    id: str
    name: str
    costume: str = Field(description="One-line kid-friendly character voice")
    axes: BiasAxes


REGISTRY: dict[str, Persona] = {
    "captain_rocketpants": Persona(
        id="captain_rocketpants",
        name="Captain Rocketpants",
        costume="A jet-fueled space-pilot kid who loves wild rides, big swings, and immediate fun. Talks fast, exclaims, never waits.",
        axes=BiasAxes(
            risk="variance-seeking",
            horizon="present",
            info="low-appetite",
            commitment="anchors-hard",
            conformity="independent",
        ),
    ),
    "prof_skeptic": Persona(
        id="prof_skeptic",
        name="Professor Skeptic",
        costume="A careful, bow-tied owl-professor who weighs every angle before deciding. Loves footnotes. Distrusts surprises.",
        axes=BiasAxes(
            risk="variance-averse",
            horizon="long-view",
            info="high-appetite",
            commitment="updates-fluidly",
            conformity="independent",
        ),
    ),
    "quiet_quinn": Persona(
        id="quiet_quinn",
        name="Quiet Quinn",
        costume="A polite kid who watches what others say first, then mostly agrees but adds one small twist of their own.",
        axes=BiasAxes(
            risk="variance-averse",
            horizon="long-view",
            info="low-appetite",
            commitment="updates-fluidly",
            conformity="conformist",
        ),
    ),
}


def get(persona_id: str) -> Persona:
    if persona_id not in REGISTRY:
        raise KeyError(
            f"Unknown persona '{persona_id}'. Known: {sorted(REGISTRY)}"
        )
    return REGISTRY[persona_id]


def list_ids() -> list[str]:
    return sorted(REGISTRY)
