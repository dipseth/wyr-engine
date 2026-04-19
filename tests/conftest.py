"""Shared test fixtures.

`FakeSeat` is the stand-in for `LlmSeat` / `HumanSeat` when testing the Engine
without hitting a network. Its `respond` method is driven by a caller-supplied
async responder so tests can script exact outputs per (system, user) pair, and
every call is recorded for later assertions (e.g. "did reflection text from
persona A leak into persona B's prompt?").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable

import pytest

from src import prompts
from src.seats import Seat


@pytest.fixture(autouse=True)
def _force_local_prompts(monkeypatch):
    """Isolate the test suite from the live Langfuse instance.

    The simplify pass caches the Langfuse client at module scope, so deleting
    LANGFUSE_* env vars per-test no longer prevents fallback to local
    PROMPT_TEMPLATES. Shim `get_langfuse` directly to guarantee offline,
    deterministic prompt rendering in every test.
    """
    monkeypatch.setattr(prompts, "get_langfuse", lambda: None)


Responder = Callable[[str, str], Awaitable[str]]


@dataclass
class SeatCall:
    system: str
    user: str
    max_turns: int


class FakeSeat(Seat):
    """A scripted stand-in for `LlmSeat`.

    Pass a `responder(system, user) -> str` async callable. The seat records
    every call it sees so tests can make assertions about what each persona
    was shown.
    """

    def __init__(
        self,
        seat_id: str,
        display_name: str,
        *,
        responder: Responder,
    ):
        self.id = seat_id
        self.display_name = display_name
        self._responder = responder
        self.calls: list[SeatCall] = []

    async def respond(
        self, *, system: str, user: str, max_turns: int = 4
    ) -> str:
        self.calls.append(SeatCall(system=system, user=user, max_turns=max_turns))
        return await self._responder(system, user)

    def user_prompts(self) -> list[str]:
        return [c.user for c in self.calls]
