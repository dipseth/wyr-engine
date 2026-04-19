"""Prompt registry — Langfuse-first, with YAML-based local fallbacks.

At runtime, `get_prompt(name, **vars)` tries to fetch the production version
from Langfuse first; if Langfuse is unreachable or the prompt is missing, it
falls back to the local template loaded from `prompts_local/` at import time.

Templates use Langfuse's mustache syntax (`{{var}}`). Complex inputs (lists,
nested dicts) are formatted into single-string variables by the helpers in
this module *before* compilation, so the template surface stays simple.

Langfuse is the source of truth for the production prompt body. The YAML
files under `prompts_local/` exist ONLY as a backup fallback — they are
NOT automatically synced with Langfuse. If you edit a prompt in the
Langfuse UI, that edit is authoritative; the local YAML will simply be
out-of-sync until someone manually copies the new body back down.

To upload a new candidate version to Langfuse (NOT auto-promoted to
production — you promote manually in the UI):
    python -m scripts.upload_prompts
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from .models import Attestation, Deduction, Imagining, Judgement, QAEntry, Reflection
from .personas import Persona
from .tracing import get_langfuse, is_active as langfuse_active

logger = logging.getLogger(__name__)


# ── Names (must match Langfuse prompt names exactly) ─────────────────────

class P:
    MC_SYSTEM = "wyr/mc/system"
    MC_ANSWER_QUESTION = "wyr/mc/answer-question"
    MC_TWIST = "wyr/mc/twist"
    MC_JUDGEMENT = "wyr/mc/judgement"
    MC_TALLY = "wyr/mc/tally"
    PERSONA_SYSTEM = "wyr/persona/system"
    PERSONA_THINK_SILENT = "wyr/persona/think-silent"
    PERSONA_IMAGINE_SYSTEM = "wyr/persona/imagine-system"
    PERSONA_IMAGINE_WIDEN = "wyr/persona/imagine-widen"
    PERSONA_ASK_QUESTION = "wyr/persona/ask-question"
    PERSONA_RAISE_HAND = "wyr/persona/raise-hand"
    PERSONA_REFLECT = "wyr/persona/reflect"
    PERSONA_ATTEST = "wyr/persona/attest"
    MC_PICK_ASKER = "wyr/mc/pick-asker"

    @classmethod
    def all(cls) -> list[str]:
        return [v for k, v in vars(cls).items()
                if not k.startswith("_") and isinstance(v, str)]


# ── Local fallback templates (loaded from prompts_local/ YAML files) ─────

# Local backup only — Langfuse production is the canonical source of truth at
# runtime. These files are loaded at import time so that tests and offline
# dev still work when Langfuse is unreachable.

_PROMPTS_LOCAL_DIR = Path(__file__).resolve().parent.parent / "prompts_local"


def _load_local_templates() -> dict[str, dict[str, Any]]:
    """Load every *.yaml under prompts_local/ into the {{name: {text, config}}}
    shape the rest of this module expects.

    Gracefully tolerates a missing directory or missing individual files —
    in that case the map is simply sparse and `get_prompt` will raise if
    both Langfuse and local are empty for a given name. That's the
    'prompt doesn't exist anywhere' signal and should be loud.
    """
    out: dict[str, dict[str, Any]] = {}
    if not _PROMPTS_LOCAL_DIR.is_dir():
        logger.warning(
            f"Local prompts directory not found: {_PROMPTS_LOCAL_DIR}. "
            "All prompts will require a live Langfuse entry to resolve."
        )
        return out
    for path in sorted(_PROMPTS_LOCAL_DIR.glob("*.yaml")):
        try:
            with path.open("r", encoding="utf-8") as f:
                spec = yaml.safe_load(f) or {}
            name = spec.get("name")
            text = spec.get("text")
            cfg = spec.get("config") or {}
            if not name or text is None:
                logger.warning(f"Skipping malformed local prompt: {path}")
                continue
            out[name] = {"text": text, "config": cfg}
        except Exception as e:
            logger.warning(f"Failed to load local prompt {path}: {e}")
    return out


PROMPT_TEMPLATES: dict[str, dict[str, Any]] = _load_local_templates()



# ── Format helpers — collapse complex inputs into single-string vars ─────

def format_qa_block(qa: list[QAEntry], *, include_asker: bool = True) -> str:
    """Render the running Q&A log to a single indented string block."""
    if not qa:
        return "  (no questions yet)"
    if include_asker:
        return "\n".join(
            f"  - Q ({e.asker}): {e.question}\n    A (MC): {e.answer}" for e in qa
        )
    return "\n".join(f"  - Q: {e.question}\n    A: {e.answer}" for e in qa)


def format_thoughts(thoughts: list[Reflection]) -> str:
    """Render a persona's private reflection ledger to a single indented block."""
    if not thoughts:
        return "  (no prior reflections)"
    return "\n".join(f"  - {t.text}" for t in thoughts)


def format_imaginings(imaginings: list[Imagining]) -> str:
    """Render a persona's private imagination ledger to a single indented block.

    Each imagining is a facet the persona's inner voice surfaced during the
    silent-phase widening sweep. They are private to the owning persona.
    """
    if not imaginings:
        return "  (no imaginings surfaced)"
    return "\n".join(f"  - {i.text}" for i in imaginings)


def format_candidates_block(candidates: list[tuple[str, str, str]]) -> str:
    """Render candidate hand-raises as a pick list for the MC.

    Each tuple is (persona_id, persona_name, question).
    """
    if not candidates:
        return "  (no candidates)"
    return "\n".join(
        f"  - {pid} ({name}): {q}" for pid, name, q in candidates
    )


def format_attestation_block(attestations: list[Attestation]) -> str:
    if not attestations:
        return "  (none)"
    return "\n".join(
        f"  - {a.name}: chose '{a.choice}' (confidence {a.confidence}/10) "
        f"— reasoning: {a.reasoning}"
        for a in attestations
    )


def format_judgement_block(judgements: list[Judgement]) -> str:
    if not judgements:
        return "  (none)"
    return "\n".join(
        f"  - {j.name}: {j.verdict} — {j.reasoning}" for j in judgements
    )


def format_deductions_block(deductions: list[Deduction]) -> str:
    if not deductions:
        return "  (no deductions this round)"
    return "\n".join(
        f"  - {d.target} lost {d.amount} points"
        + (f" ({d.reason})" if d.reason else "")
        for d in deductions
    )


def format_persona_axes(persona: Persona) -> str:
    a = persona.axes
    return (
        f"  - Risk posture: {a.risk}\n"
        f"  - Time horizon: {a.horizon}\n"
        f"  - Information appetite: {a.info}\n"
        f"  - Commitment style: {a.commitment}\n"
        f"  - Social conformity: {a.conformity}"
    )


# ── Compilation: mustache substitution ───────────────────────────────────

def _local_compile(template: str, variables: dict[str, Any]) -> str:
    """Minimal {{var}} substitution — Langfuse-compatible for our flat vars."""
    out = template
    for k, v in variables.items():
        out = out.replace("{{" + k + "}}", str(v))
    return out


# ── Langfuse-first fetcher with cache ────────────────────────────────────

_PROMPT_CACHE: dict[tuple[str, str], Any] = {}  # (name, label) -> Langfuse prompt obj


def get_prompt(
    prompt_name: str,
    /,
    *,
    label: str = "production",
    **variables: Any,
) -> str:
    """Fetch + compile a prompt by name. Langfuse first, local fallback.

    The prompt name is positional-only so that template variables named `name`
    (e.g. for personas) do not collide with the parameter. Variables not used
    by the template are silently ignored. Unfilled `{{var}}` placeholders
    remain in the output (so missing data is loud, not silent).
    """
    cache_key = (prompt_name, label)

    lf = get_langfuse()
    if lf is not None:
        prompt_obj = _PROMPT_CACHE.get(cache_key)
        if prompt_obj is None:
            try:
                prompt_obj = lf.get_prompt(name=prompt_name, label=label, type="text")
                _PROMPT_CACHE[cache_key] = prompt_obj
            except Exception as e:
                logger.warning(f"Langfuse fetch failed for '{prompt_name}'@{label}: {e}. Using local fallback.")
                prompt_obj = None
        if prompt_obj is not None:
            try:
                return prompt_obj.compile(**variables)
            except Exception as e:
                logger.warning(f"Langfuse compile failed for '{prompt_name}': {e}. Using local fallback.")

    # Local fallback
    spec = PROMPT_TEMPLATES.get(prompt_name)
    if spec is None:
        raise KeyError(f"No local fallback for prompt '{prompt_name}'.")
    defaults = (spec.get("config") or {}).get("default_vars") or {}
    merged = {**defaults, **variables}
    return _local_compile(spec["text"], merged)


def warm_cache(label: str = "production") -> dict[str, bool]:
    """Pre-fetch all known prompts in parallel. Returns {name: served_by_langfuse}.

    The Langfuse SDK is sync; we parallelize with a threadpool so a cold-cache
    CLI invocation doesn't serialize 9 HTTP round-trips at startup.
    """
    names = P.all()
    lf = get_langfuse()
    if lf is None:
        return {n: False for n in names}

    def _fetch(name: str) -> tuple[str, bool]:
        try:
            obj = lf.get_prompt(name=name, label=label, type="text")
            _PROMPT_CACHE[(name, label)] = obj
            return name, True
        except Exception:
            return name, False

    with ThreadPoolExecutor(max_workers=min(len(names), 9)) as pool:
        return dict(pool.map(_fetch, names))


# ── Generic JSON helper (LLM output cleanup) ─────────────────────────────

def parse_json_response(text: str) -> Any:
    """Best-effort JSON parse — strips code fences if present."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return json.loads(s)
