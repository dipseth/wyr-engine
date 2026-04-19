"""Seat abstraction — a 'seat' at the game table is filled by an LLM persona,
the MC, or (Phase 2) a human via a transport channel.

The engine awaits seats uniformly so humans + LLMs can play side by side and
land in the same instrumentation pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from agents import Agent, ModelSettings, Runner
from agents.extensions.models.litellm_model import LitellmModel


class Seat(ABC):
    """A participant at the table. id + display_name are the only universals."""

    id: str
    display_name: str

    @abstractmethod
    async def respond(self, *, system: str, user: str, max_turns: int = 4) -> str:
        ...


class LlmSeat(Seat):
    """OpenAI Agents SDK + LiteLLM backed seat.

    A fresh Agent + Runner is constructed per call so each prompt is a clean,
    independently traced interaction. Persona persistence lives in the prompt
    layer (system + injected event-log context), not in agent memory — this
    keeps Phase 2 branching trivial.

    Provider selection is driven by the model string prefix (`anthropic/`,
    `openai/`, `gemini/`, `groq/`, …). When `api_key` is None, LiteLLM reads
    the appropriate env var for that provider. Explicit `api_key` overrides
    that — useful for tests and for supplying keys programmatically.

    `model_settings` is seat-lifetime state (e.g. a high-temperature imagine
    seat). When None, the Agent runs with provider defaults — which avoids
    OpenAI's validation error when `parallel_tool_calls` is sent with no
    tools registered.
    """

    def __init__(
        self,
        seat_id: str,
        display_name: str,
        *,
        model: str,
        api_key: str | None = None,
        model_settings: ModelSettings | None = None,
    ):
        self.id = seat_id
        self.display_name = display_name
        self._model = model
        self._api_key = api_key
        self._model_settings = model_settings

    @property
    def model(self) -> str:
        return self._model

    async def respond(
        self,
        *,
        system: str,
        user: str,
        max_turns: int = 4,
    ) -> str:
        agent_kwargs = dict(
            name=self.display_name,
            model=LitellmModel(model=self._model, api_key=self._api_key),
            instructions=system,
        )
        if self._model_settings is not None:
            agent_kwargs["model_settings"] = self._model_settings
        agent = Agent(**agent_kwargs)
        result = await Runner.run(agent, user, max_turns=max_turns)
        return (result.final_output or "").strip()


class HumanSeat(Seat):
    """Stub — Phase 2 will wire SSE/WS transport so a browser can fill a seat.

    Signature mirrors `LlmSeat.respond` so the engine cannot tell them apart
    and the abstract `Seat` contract actually holds at the subclass level.
    """

    def __init__(self, seat_id: str, display_name: str):
        self.id = seat_id
        self.display_name = display_name

    async def respond(
        self,
        *,
        system: str,
        user: str,
        max_turns: int = 4,
    ) -> str:
        raise NotImplementedError(
            "HumanSeat is a Phase 2 stub. Use LlmSeat in the v1 engine."
        )
