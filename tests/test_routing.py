"""Tests for the per-seat model-routing layer.

Pure-Python — no LLM calls, no env-dependent behavior beyond what we
monkeypatch inside the tests.
"""

from __future__ import annotations

import os

import pytest

from src import routing
from src.routing import ModelAssignment


# ── Aliases / pass-through ───────────────────────────────────────────────

def test_expand_known_alias():
    assert routing.expand("smart") == "anthropic/claude-opus-4-7"
    assert routing.expand("balanced") == "anthropic/claude-sonnet-4-6"
    assert routing.expand("fast") == "anthropic/claude-haiku-4-5"
    assert routing.expand("creative") == "openai/gpt-4o"


def test_expand_concrete_passthrough():
    assert routing.expand("openai/gpt-5") == "openai/gpt-5"
    assert routing.expand("groq/llama-3.1-70b") == "groq/llama-3.1-70b"


def test_expand_unknown_alias_passes_through():
    # Non-registered names flow through unchanged — LiteLLM will decide if
    # it's valid at call time. Loud-not-silent.
    assert routing.expand("does-not-exist") == "does-not-exist"


def test_is_alias():
    assert routing.is_alias("smart") is True
    assert routing.is_alias("openai/gpt-4o") is False


# ── Provider-key lookup ──────────────────────────────────────────────────

def test_provider_env_for_known_prefixes():
    assert routing.provider_env_for("anthropic/claude-opus-4-7") == "ANTHROPIC_API_KEY"
    assert routing.provider_env_for("openai/gpt-4o") == "OPENAI_API_KEY"
    assert routing.provider_env_for("gemini/gemini-2.0-flash") == "GEMINI_API_KEY"
    assert routing.provider_env_for("groq/llama-3.1-70b") == "GROQ_API_KEY"


def test_provider_env_for_unknown_prefix_returns_none():
    assert routing.provider_env_for("weird-custom-provider/foo") is None


def test_required_env_vars_dedupes():
    models = [
        "anthropic/claude-opus-4-7",
        "anthropic/claude-sonnet-4-6",
        "openai/gpt-4o",
    ]
    assert routing.required_env_vars(models) == {
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
    }


# ── ModelAssignment resolution ───────────────────────────────────────────

def test_assignment_default_only():
    a = ModelAssignment(default="balanced")
    assert a.resolve_mc() == "anthropic/claude-sonnet-4-6"
    assert a.resolve_persona("captain_rocketpants") == "anthropic/claude-sonnet-4-6"


def test_assignment_mc_override():
    a = ModelAssignment(default="balanced", mc="smart")
    assert a.resolve_mc() == "anthropic/claude-opus-4-7"
    # Personas still use default
    assert a.resolve_persona("prof_skeptic") == "anthropic/claude-sonnet-4-6"


def test_assignment_persona_override_with_concrete_string():
    a = ModelAssignment(
        default="balanced",
        personas={"captain_rocketpants": "openai/gpt-4o"},
    )
    assert a.resolve_persona("captain_rocketpants") == "openai/gpt-4o"
    # Others fall back to default
    assert a.resolve_persona("quiet_quinn") == "anthropic/claude-sonnet-4-6"


def test_assignment_persona_override_with_alias():
    a = ModelAssignment(
        default="balanced",
        personas={"captain_rocketpants": "creative"},
    )
    assert a.resolve_persona("captain_rocketpants") == "openai/gpt-4o"


def test_assignment_snapshot():
    a = ModelAssignment(
        default="balanced",
        mc="smart",
        personas={"p1": "fast"},
    )
    snap = a.snapshot(["p1", "p2"])
    assert snap == {
        "mc": "anthropic/claude-opus-4-7",
        "p1": "anthropic/claude-haiku-4-5",
        "p2": "anthropic/claude-sonnet-4-6",
    }


# ── from_env ─────────────────────────────────────────────────────────────

def _clear_wyr_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("WYR_PERSONA_MODEL__") or k in {"WYR_MC_MODEL", "WYR_DEFAULT_MODEL"}:
            monkeypatch.delenv(k, raising=False)


def test_from_env_empty_uses_fallback(monkeypatch):
    _clear_wyr_env(monkeypatch)
    a = routing.from_env()
    assert a.default == "balanced"
    assert a.mc is None
    assert a.personas == {}


def test_from_env_reads_all_vars(monkeypatch):
    _clear_wyr_env(monkeypatch)
    monkeypatch.setenv("WYR_DEFAULT_MODEL", "fast")
    monkeypatch.setenv("WYR_MC_MODEL", "smart")
    monkeypatch.setenv("WYR_PERSONA_MODEL__CAPTAIN_ROCKETPANTS", "creative")
    monkeypatch.setenv("WYR_PERSONA_MODEL__PROF_SKEPTIC", "anthropic/claude-opus-4-7")
    a = routing.from_env()
    assert a.default == "fast"
    assert a.mc == "smart"
    assert a.personas == {
        "captain_rocketpants": "creative",
        "prof_skeptic": "anthropic/claude-opus-4-7",
    }


def test_from_env_default_override_arg(monkeypatch):
    _clear_wyr_env(monkeypatch)
    a = routing.from_env(default_override="smart")
    assert a.default == "smart"


def test_from_env_env_wins_over_default_override(monkeypatch):
    _clear_wyr_env(monkeypatch)
    monkeypatch.setenv("WYR_DEFAULT_MODEL", "fast")
    # default_override is a *fallback*, so env should win
    a = routing.from_env(default_override="smart")
    assert a.default == "fast"


# ── CLI-overlay (apply_cli_overrides) ────────────────────────────────────

def test_apply_cli_overrides_default(monkeypatch):
    _clear_wyr_env(monkeypatch)
    base = routing.from_env()
    a = routing.apply_cli_overrides(base, default_model="smart")
    assert a.default == "smart"


def test_apply_cli_overrides_mc_and_personas(monkeypatch):
    _clear_wyr_env(monkeypatch)
    base = routing.from_env()
    a = routing.apply_cli_overrides(
        base,
        mc_model="smart",
        persona_pairs=(
            "captain_rocketpants=creative",
            "prof_skeptic=smart",
        ),
    )
    assert a.mc == "smart"
    assert a.personas == {
        "captain_rocketpants": "creative",
        "prof_skeptic": "smart",
    }


def test_apply_cli_overrides_rejects_malformed_pair(monkeypatch):
    _clear_wyr_env(monkeypatch)
    base = routing.from_env()
    with pytest.raises(ValueError, match="persona-model"):
        routing.apply_cli_overrides(base, persona_pairs=("not_a_pair",))


def test_apply_cli_overrides_merges_over_env(monkeypatch):
    _clear_wyr_env(monkeypatch)
    monkeypatch.setenv("WYR_PERSONA_MODEL__CAPTAIN_ROCKETPANTS", "fast")
    base = routing.from_env()
    assert base.personas == {"captain_rocketpants": "fast"}
    # CLI overlay replaces the env value for same id, adds new ones
    a = routing.apply_cli_overrides(
        base,
        persona_pairs=("captain_rocketpants=smart", "prof_skeptic=creative"),
    )
    assert a.personas == {
        "captain_rocketpants": "smart",
        "prof_skeptic": "creative",
    }
