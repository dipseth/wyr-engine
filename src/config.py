"""Constants + env-driven settings for the WYR engine."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL = os.getenv("WYR_DEFAULT_MODEL", "anthropic/claude-sonnet-4-6")
FREEFORM_MAX_TURNS = int(os.getenv("WYR_FREEFORM_MAX_TURNS", "8"))
EVENT_LOG_DIR = Path(os.getenv("WYR_EVENT_LOG_DIR", "./.wyr-runs")).resolve()

# OpenAI Agents SDK runner caps
MC_MAX_TURNS = 8
PERSONA_MAX_TURNS = 4

# Silent-phase imagination sweep. Each persona gets N independent widening
# samples at high temperature; the samples aggregate into the private
# imagination ledger before the persona synthesizes their silent_thought.
IMAGINE_SAMPLES_PER_PERSONA = int(os.getenv("WYR_IMAGINE_SAMPLES", "3"))
IMAGINE_TEMPERATURE = float(os.getenv("WYR_IMAGINE_TEMPERATURE", "1.0"))

# Langfuse env-var rebinding — engine reads WYR_LANGFUSE_*; the SDK reads
# LANGFUSE_*. tracing.setup_tracing() rebinds them at boot.
WYR_LANGFUSE_KEYS = (
    "WYR_LANGFUSE_PUBLIC_KEY",
    "WYR_LANGFUSE_SECRET_KEY",
    "WYR_LANGFUSE_HOST",
)
