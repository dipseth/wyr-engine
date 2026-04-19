"""Langfuse v4 OTEL tracing for the wyr project.

The engine intentionally uses WYR_LANGFUSE_* env vars to keep traces in a
separate Langfuse project from chat (LANGFUSE_*) and bet-tracker
(BET_TRACKER_LANGFUSE_*). At boot we rebind WYR_LANGFUSE_* → LANGFUSE_* so
the Langfuse SDK and OpenInference instrumentors pick them up unchanged.

Single-source-of-truth contract: every module that wants the Langfuse
client goes through `get_langfuse()`. Every module that just needs to
answer "is tracing on?" goes through `is_active()`. No other file should
read `LANGFUSE_PUBLIC_KEY` directly.
"""

from __future__ import annotations

import atexit
import os

_langfuse_client = None
_instrumentors_installed = False


def _rebind_env() -> bool:
    """Copy WYR_LANGFUSE_* → LANGFUSE_*. Returns True if both keys present.

    Accepts either WYR_LANGFUSE_BASE_URL or WYR_LANGFUSE_HOST (the rest of
    the repo uses BASE_URL; the SDK reads LANGFUSE_HOST).
    """
    pk = os.getenv("WYR_LANGFUSE_PUBLIC_KEY")
    sk = os.getenv("WYR_LANGFUSE_SECRET_KEY")
    host = os.getenv("WYR_LANGFUSE_BASE_URL") or os.getenv("WYR_LANGFUSE_HOST")

    if not pk or not sk:
        return False

    os.environ["LANGFUSE_PUBLIC_KEY"] = pk
    os.environ["LANGFUSE_SECRET_KEY"] = sk
    if host:
        os.environ["LANGFUSE_HOST"] = host
        os.environ["LANGFUSE_BASE_URL"] = host
    return True


def setup_tracing() -> None:
    """Eagerly initialize Langfuse + OpenInference instrumentors.

    Idempotent. Call once at process start (the CLI does this). Other modules
    should use `get_langfuse()` which will lazily initialize if needed.
    """
    _init_client()


def _init_client():
    """Lazily construct the Langfuse client + install instrumentors on first
    use. No-op if keys aren't present or if already initialized."""
    global _langfuse_client, _instrumentors_installed

    if _langfuse_client is not None:
        return _langfuse_client

    if not _rebind_env():
        return None

    from langfuse import Langfuse

    _langfuse_client = Langfuse()

    if not _instrumentors_installed:
        from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor
        from openinference.instrumentation.litellm import LiteLLMInstrumentor

        OpenAIAgentsInstrumentor().instrument()
        LiteLLMInstrumentor().instrument()
        _instrumentors_installed = True

    atexit.register(flush_tracing)
    return _langfuse_client


def get_langfuse():
    """Return the Langfuse client (lazily constructed) or None if not configured."""
    return _init_client()


def is_active() -> bool:
    """True iff Langfuse tracing is configured + the client is live."""
    return _init_client() is not None


def flush_tracing() -> None:
    if _langfuse_client is not None:
        _langfuse_client.flush()


def shutdown_tracing() -> None:
    if _langfuse_client is not None:
        _langfuse_client.flush()
        _langfuse_client.shutdown()
