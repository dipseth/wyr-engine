"""Scenario loader — reads YAML files from a directory.

A scenario file is a single YAML document with at minimum `id` + `text`.
Optional fields: `tags`, `audience`, `notes`.

Default directory: `./scenarios` relative to the wyr-engine root, overridable
via WYR_SCENARIOS_DIR.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, Field


class Scenario(BaseModel):
    id: str
    text: str
    tags: list[str] = Field(default_factory=list)
    audience: str | None = None
    notes: str | None = None
    source_path: str | None = None


def _default_dir() -> Path:
    env = os.getenv("WYR_SCENARIOS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    # Default: <wyr-engine>/scenarios — wyr-engine root is two levels up from this file.
    return (Path(__file__).resolve().parent.parent / "scenarios").resolve()


def _iter_yaml(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in {".yaml", ".yml"})


def load_all(directory: Path | None = None) -> list[Scenario]:
    directory = directory or _default_dir()
    out: list[Scenario] = []
    for path in _iter_yaml(directory):
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            continue
        raw["source_path"] = str(path)
        out.append(Scenario.model_validate(raw))
    return out


def get_by_id(scenario_id: str, directory: Path | None = None) -> Scenario:
    for s in load_all(directory):
        if s.id == scenario_id:
            return s
    raise KeyError(f"Scenario id '{scenario_id}' not found in {directory or _default_dir()}")


def pick_random(directory: Path | None = None, *, seed: int | None = None) -> Scenario:
    scenarios = load_all(directory)
    if not scenarios:
        raise RuntimeError(
            f"No scenarios found in {directory or _default_dir()}. "
            "Add YAML files or set WYR_SCENARIOS_DIR."
        )
    rng = random.Random(seed) if seed is not None else random
    return rng.choice(scenarios)


def list_ids(directory: Path | None = None) -> list[str]:
    return [s.id for s in load_all(directory)]
