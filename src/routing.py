"""Per-seat model routing — any LiteLLM-compatible model for any role.

Provider routing is delegated to the LiteLLM SDK: the prefix of the model
string (`anthropic/`, `openai/`, `gemini/`, `groq/`, `together_ai/`, …)
selects the provider, and LiteLLM reads the appropriate API key from env
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, …). Adding a new
provider means: drop the key in `.env`, reference the model string in an
assignment. No code change in this file required.

A small table of convenience aliases (PROFILES) lets callers use intent-level
names ("smart", "fast") instead of hard-coded model strings. Concrete model
strings always bypass the alias lookup.
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


# ── Convenience aliases ──────────────────────────────────────────────────

PROFILES: dict[str, str] = {
    "smart":    "anthropic/claude-opus-4-7",
    "balanced": "anthropic/claude-sonnet-4-6",
    "fast":     "anthropic/claude-haiku-4-5",
    "creative": "openai/gpt-4o",
}


def expand(model_or_alias: str) -> str:
    """Expand a profile alias to its concrete model string, or pass through."""
    return PROFILES.get(model_or_alias, model_or_alias)


def is_alias(model_or_alias: str) -> bool:
    return model_or_alias in PROFILES


# ── Provider-key lookup (best-effort; covers the common providers) ───────

_PROVIDER_ENV: dict[str, str] = {
    "anthropic/":   "ANTHROPIC_API_KEY",
    "openai/":      "OPENAI_API_KEY",
    "gemini/":      "GEMINI_API_KEY",
    "groq/":        "GROQ_API_KEY",
    "together_ai/": "TOGETHER_AI_API_KEY",
    "mistral/":     "MISTRAL_API_KEY",
    "cohere/":      "COHERE_API_KEY",
}


def provider_env_for(model: str) -> str | None:
    """Return the env-var name that supplies the key for this model, if known.

    Unknown prefixes return None; LiteLLM will still do its own env-var lookup
    at call time, so this helper is only used for up-front validation UX.
    """
    for prefix, env_key in _PROVIDER_ENV.items():
        if model.startswith(prefix):
            return env_key
    return None


def required_env_vars(models: list[str]) -> set[str]:
    out: set[str] = set()
    for m in models:
        e = provider_env_for(m)
        if e:
            out.add(e)
    return out


# ── Assignment ───────────────────────────────────────────────────────────

class ModelAssignment(BaseModel):
    """Per-seat model assignment.

    * `default`: fallback for any seat not explicitly mapped.
    * `mc`: optional override for the MC seat.
    * `personas`: {persona_id: model-or-alias} overrides. Missing ids fall
      back to `default`.

    Values may be concrete model strings (`anthropic/claude-opus-4-7`) or
    aliases from PROFILES (`smart`, `balanced`, …). Resolution happens via
    `resolve_*()` methods.
    """
    default: str
    mc: str | None = None
    personas: dict[str, str] = Field(default_factory=dict)

    def resolve_mc(self) -> str:
        return expand(self.mc or self.default)

    def resolve_persona(self, persona_id: str) -> str:
        return expand(self.personas.get(persona_id, self.default))

    def snapshot(self, persona_ids: list[str]) -> dict[str, str]:
        """Return {seat_id: concrete_model} for the given seats — used by
        the event log so replays show which model ran which role."""
        return {
            "mc": self.resolve_mc(),
            **{pid: self.resolve_persona(pid) for pid in persona_ids},
        }


_PERSONA_ENV_PREFIX = "WYR_PERSONA_MODEL__"


def from_env(*, default_override: str | None = None) -> ModelAssignment:
    """Build an assignment from env vars. CLI overrides are applied separately
    in `apply_cli_overrides` — this function intentionally knows nothing about
    the CLI layer.

    Precedence for the `default` model:
      WYR_DEFAULT_MODEL  >  `default_override` arg  >  built-in "balanced" profile

    (`default_override` is a *fallback* for when the env var is missing — it's
    useful for callers that want a context-specific default without mutating
    the environment.)
    """
    resolved_default = (
        os.getenv("WYR_DEFAULT_MODEL")
        or default_override
        or "balanced"
    )
    mc = os.getenv("WYR_MC_MODEL") or None
    personas: dict[str, str] = {}
    for key, val in os.environ.items():
        if key.startswith(_PERSONA_ENV_PREFIX) and val:
            persona_id = key[len(_PERSONA_ENV_PREFIX):].lower()
            personas[persona_id] = val
    return ModelAssignment(default=resolved_default, mc=mc, personas=personas)


def apply_cli_overrides(
    base: ModelAssignment,
    *,
    default_model: str | None = None,
    mc_model: str | None = None,
    persona_pairs: list[str] | tuple[str, ...] = (),
) -> ModelAssignment:
    """Overlay CLI flags onto a base assignment. Returns a new assignment.

    Validates all `persona_pairs` up front so any malformed pair raises before
    partial state is applied.
    """
    pair_updates: dict[str, str] = {}
    for pair in persona_pairs:
        if "=" not in pair:
            raise ValueError(
                f"--persona-model expects '<persona_id>=<model>', got: {pair!r}"
            )
        pid, model = pair.split("=", 1)
        pair_updates[pid.strip()] = model.strip()

    update: dict[str, object] = {}
    if default_model:
        update["default"] = default_model
    if mc_model:
        update["mc"] = mc_model
    if pair_updates:
        update["personas"] = {**base.personas, **pair_updates}
    return base.model_copy(update=update)
