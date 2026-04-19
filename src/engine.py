"""The game loop — runs one WYR round end-to-end.

Drives the 5-phase state machine (silent → questions → attest → reveal → tally),
calling MC + persona seats via OpenAI Agents SDK + LiteLLM. Every step emits an
Event into the append-only EventLog. Prompts are fetched from Langfuse with
local fallbacks (see prompts.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import uuid
from contextlib import nullcontext
from typing import Callable, Sequence

from . import config, personas, tracing
from .events import Event
from .models import (
    Attestation,
    Deduction,
    HandRaise,
    Imagining,
    Judgement,
    PickChoice,
    QAEntry,
    Reflection,
)
from .phases import Phase, next_phase  # noqa: F401  (re-exported for callers)
from .prompts import (
    P,
    format_attestation_block,
    format_candidates_block,
    format_deductions_block,
    format_imaginings,
    format_judgement_block,
    format_persona_axes,
    format_qa_block,
    format_thoughts,
    get_prompt,
    parse_json_response,
)
from .routing import ModelAssignment, required_env_vars
from .scenarios import Scenario
from .seats import LlmSeat, Seat
from .storage import EventLog, GameMeta, make_event_log

logger = logging.getLogger(__name__)


DEFAULT_AUDIENCE = "kids ages 6-10"


class Engine:
    """One Engine = one game (one round). Construct, run(), inspect log."""

    def __init__(
        self,
        *,
        mc: Seat,
        players: Sequence[Seat],
        persona_map: dict[str, personas.Persona],
        scenario: Scenario,
        log: EventLog,
        assignment: ModelAssignment,
        rng: random.Random | None = None,
        on_event: Callable[[Event], None] | None = None,
    ):
        if len(players) < 2:
            raise ValueError("Need at least 2 players for a meaningful round.")
        self.mc = mc
        self.players = list(players)
        self.persona_map = persona_map
        self.scenario = scenario
        self.assignment = assignment
        self.audience = scenario.audience or DEFAULT_AUDIENCE
        self.log = log
        self.phase = Phase.INIT
        self._on_event: Callable[[Event], None] = on_event or (lambda _e: None)

        # Seed from game_id so same-game reruns produce the same round-1 order.
        self.rng = rng or random.Random(self.game_id)

        # Stable Q&A buffer, populated during the questions phase and read
        # (unchanged) by attest/reveal. Avoids re-deriving from the event log.
        self._qa_log: list[QAEntry] = []

        # Per-persona private reflection ledger. Only the owning persona's
        # own ledger is ever injected into their own prompts.
        self._private_thoughts: dict[str, list[Reflection]] = {
            p.id: [] for p in self.players
        }

        # Per-persona private imagination ledger — populated during the
        # silent-phase widening sweep. Same visibility rules: owning persona
        # only.
        self._private_imaginings: dict[str, list[Imagining]] = {
            p.id: [] for p in self.players
        }

        # Prompts that don't change across phases are rendered once.
        self._mc_system = get_prompt(P.MC_SYSTEM, audience=self.audience)
        self._persona_systems: dict[str, str] = {
            pid: get_prompt(
                P.PERSONA_SYSTEM,
                name=p.name,
                costume=p.costume,
                axes_block=format_persona_axes(p),
            )
            for pid, p in self.persona_map.items()
        }

        # Imagine system prompts, rendered once per persona. The imagine
        # agent's voice is "X's inner imagination" — flavored by the persona's
        # costume and bias axes so each persona's wonder runs different.
        self._imagine_systems: dict[str, str] = {
            pid: get_prompt(
                P.PERSONA_IMAGINE_SYSTEM,
                name=p.name,
                costume=p.costume,
                axes_block=format_persona_axes(p),
                audience=self.audience,
            )
            for pid, p in self.persona_map.items()
        }

        # Per-persona imagine seats. Reuse the persona's assigned model but
        # run it with a high-temperature ModelSettings so the N widening
        # samples actually diverge (at temp 0 the samples would collapse to
        # near-identical output, defeating the whole ensembling premise).
        self._imagine_seats: dict[str, LlmSeat] = self._build_imagine_seats()

    @property
    def game_id(self) -> str:
        return self.log.game_id

    # ── public API ───────────────────────────────────────────────────────

    async def run(self) -> EventLog:
        """Execute the full round. Returns the populated EventLog."""
        player_ids = [p.id for p in self.players]
        model_snapshot = self.assignment.snapshot(player_ids)
        self.log.open(GameMeta(
            game_id=self.game_id,
            scenario_id=self.scenario.id,
            scenario_text=self.scenario.text,
            audience=self.audience,
            players=player_ids,
            metadata={"model_assignment": model_snapshot},
        ))
        status = "completed"
        try:
            with self._trace_context():
                try:
                    self._emit(
                        "game_started",
                        actor="engine",
                        scenario_id=self.scenario.id,
                        scenario=self.scenario.text,
                        audience=self.audience,
                        players=player_ids,
                        model_assignment=model_snapshot,
                    )

                    await self._phase_silent()
                    await self._phase_questions()
                    attestations = await self._phase_attest()
                    twist, judgements = await self._phase_reveal(attestations)
                    await self._phase_tally(attestations, judgements)

                    self._advance(Phase.DONE)
                    self._emit("game_ended", actor="engine")
                except Exception as e:
                    status = "error"
                    logger.exception("Engine error")
                    self._emit("engine_error", actor="engine",
                               error=str(e), error_type=type(e).__name__)
                    raise
        finally:
            self.log.close(status=status)
        return self.log

    # ── phase methods ────────────────────────────────────────────────────

    def _build_imagine_seats(self) -> dict[str, LlmSeat]:
        """One imagine seat per persona, reusing the persona's assigned model
        at high temperature so N widening samples actually diverge.
        """
        from agents import ModelSettings

        settings = ModelSettings(temperature=config.IMAGINE_TEMPERATURE)
        out: dict[str, LlmSeat] = {}
        for pid, persona in self.persona_map.items():
            out[pid] = LlmSeat(
                seat_id=f"{pid}__imagine",
                display_name=f"{persona.name} — Wonder",
                model=self.assignment.resolve_persona(pid),
                model_settings=settings,
            )
        return out

    async def _imagine_sweep(self) -> None:
        """Fire N independent widening samples per persona in parallel.

        Each call is a fresh forward pass of the same prompt at high
        temperature; the samples diverge and collectively surface more facets
        of the scenario than any single call could. Results are appended to
        self._private_imaginings and one imagine_called event fires per call.
        """
        widen_user = get_prompt(
            P.PERSONA_IMAGINE_WIDEN,
            scenario=self.scenario.text,
        )

        async def _one(player: Seat, sample_idx: int) -> tuple[str, int, str]:
            imagine_seat = self._imagine_seats[player.id]
            try:
                text = await imagine_seat.respond(
                    system=self._imagine_systems[player.id],
                    user=widen_user,
                    max_turns=config.PERSONA_MAX_TURNS,
                )
            except Exception as e:
                self._emit(
                    "rule_violation",
                    actor=player.id,
                    rule="imagine_call_failed",
                    error=str(e),
                    sample=sample_idx,
                )
                text = ""
            return player.id, sample_idx, text.strip()

        n = config.IMAGINE_SAMPLES_PER_PERSONA
        tasks = [
            _one(player, idx)
            for player in self.players
            for idx in range(n)
        ]
        results = await asyncio.gather(*tasks)

        # Emit + persist in (player, sample) order for deterministic event log.
        by_persona: dict[str, list[tuple[int, str]]] = {
            p.id: [] for p in self.players
        }
        for persona_id, sample_idx, text in results:
            by_persona[persona_id].append((sample_idx, text))
        for player in self.players:
            samples = sorted(by_persona[player.id], key=lambda t: t[0])
            for sample_idx, text in samples:
                imagining = Imagining(persona_id=player.id, text=text)
                self._private_imaginings[player.id].append(imagining)
                self._emit(
                    "imagine_called",
                    actor=player.id,
                    sample=sample_idx,
                    text=text,
                )

    async def _phase_silent(self) -> None:
        self._advance(Phase.SILENT)
        self._emit("scenario_announced", actor="mc",
                   scenario=self.scenario.text, scenario_id=self.scenario.id)

        # Step 1: widening sweep. Every persona fans out N imagine samples in
        # parallel. These populate self._private_imaginings before synthesis.
        await self._imagine_sweep()

        # Step 2: synthesis. Each persona's silent_thought now integrates
        # what their imagination surfaced — and the prompt explicitly cues
        # the tension that some imaginings are unresolved (floor is closed).
        async def _think(player: Seat) -> str:
            return await player.respond(
                system=self._persona_systems[player.id],
                user=get_prompt(
                    P.PERSONA_THINK_SILENT,
                    scenario=self.scenario.text,
                    audience=self.audience,
                    own_imaginings=format_imaginings(
                        self._private_imaginings[player.id]
                    ),
                ),
                max_turns=config.PERSONA_MAX_TURNS,
            )

        thoughts = await asyncio.gather(*(_think(p) for p in self.players))
        # Emit in original player order so event-log ordering is deterministic
        # regardless of which async call returned first.
        for player, text in zip(self.players, thoughts):
            self._emit("silent_thought", actor=player.id, text=text)
            if "?" in text:
                self._emit(
                    "rule_violation",
                    actor=player.id,
                    rule="no_questions_during_silent_phase",
                    evidence=text,
                )

    async def _phase_questions(self) -> None:
        self._advance(Phase.QUESTIONS)

        # Round 1 — every persona asks exactly once, in a game_id-seeded
        # random order so no persona has a fixed advantage.
        round_1 = list(self.players)
        self.rng.shuffle(round_1)
        for player in round_1:
            await self._ask_and_answer(
                player, round_idx=0, asked_question=None
            )
            await self._reflect_in_parallel(
                after_turn=len(self._qa_log) - 1
            )

        # Freeform — personas may raise a hand with a new question; the MC
        # arbitrarily picks one or advances. Capped for safety.
        for turn in range(config.FREEFORM_MAX_TURNS):
            candidates = await self._gather_raised_hands(turn=turn)
            if not candidates:
                self._emit(
                    "mc_advanced_phase",
                    actor="mc",
                    reason="no_hands",
                    turn=turn,
                )
                break
            pick = await self._mc_pick_asker(candidates, turn=turn)
            if pick == "advance":
                self._emit(
                    "mc_advanced_phase",
                    actor="mc",
                    reason="mc_choice",
                    turn=turn,
                )
                break
            chosen = next(
                ((p, q) for (p, q) in candidates if p.id == pick), None
            )
            if chosen is None:
                # MC named an id that didn't raise a hand — treat as advance.
                self._emit(
                    "rule_violation",
                    actor="mc",
                    rule="pick_must_match_candidate",
                    evidence=pick,
                )
                self._emit(
                    "mc_advanced_phase",
                    actor="mc",
                    reason="invalid_pick",
                    turn=turn,
                )
                break
            chosen_player, chosen_question = chosen
            await self._ask_and_answer(
                chosen_player, round_idx="freeform", asked_question=chosen_question
            )
            await self._reflect_in_parallel(
                after_turn=len(self._qa_log) - 1
            )

    async def _ask_and_answer(
        self,
        player: Seat,
        *,
        round_idx: int | str,
        asked_question: str | None,
    ) -> None:
        """One Q→A exchange: persona asks (or reuses a provided question),
        MC answers, events emitted, Q&A appended to self._qa_log.

        `asked_question=None` means the persona generates the question here
        (used in Round 1). When not None (freeform path), the question was
        already generated during the raise-hand step and the MC picked it;
        we do not re-ask the persona.
        """
        persona = self.persona_map[player.id]
        if asked_question is None:
            question = await player.respond(
                system=self._persona_systems[player.id],
                user=get_prompt(
                    P.PERSONA_ASK_QUESTION,
                    scenario=self.scenario.text,
                    qa_block=format_qa_block(self._qa_log),
                    own_thoughts=format_thoughts(
                        self._private_thoughts[player.id]
                    ),
                    own_imaginings=format_imaginings(
                        self._private_imaginings[player.id]
                    ),
                ),
                max_turns=config.PERSONA_MAX_TURNS,
            )
        else:
            question = asked_question
        self._emit(
            "question_asked",
            actor=player.id,
            question=question,
            round=round_idx,
        )
        answer = await self.mc.respond(
            system=self._mc_system,
            user=get_prompt(
                P.MC_ANSWER_QUESTION,
                scenario=self.scenario.text,
                question=question,
                asker_name=persona.name,
                qa_block=format_qa_block(self._qa_log),
                audience=self.audience,
            ),
            max_turns=config.MC_MAX_TURNS,
        )
        self._emit(
            "question_answered",
            actor="mc",
            answer=answer,
            in_reply_to=player.id,
            round=round_idx,
        )
        self._qa_log.append(
            QAEntry(asker=persona.name, question=question, answer=answer)
        )

    async def _reflect_in_parallel(self, *, after_turn: int) -> None:
        """Every persona silently reflects on the latest Q&A in parallel.

        Reflections are strictly private — each is appended only to the
        owning persona's `_private_thoughts` ledger and injected only into
        that same persona's future prompts. Other personas never see them.
        """
        async def _reflect_one(player: Seat) -> Reflection:
            try:
                raw = await player.respond(
                    system=self._persona_systems[player.id],
                    user=get_prompt(
                        P.PERSONA_REFLECT,
                        scenario=self.scenario.text,
                        qa_block=format_qa_block(self._qa_log),
                        own_thoughts=format_thoughts(
                            self._private_thoughts[player.id]
                        ),
                        own_imaginings=format_imaginings(
                            self._private_imaginings[player.id]
                        ),
                    ),
                    max_turns=config.PERSONA_MAX_TURNS,
                )
                return Reflection(persona_id=player.id, text=raw.strip())
            except Exception as e:
                self._emit(
                    "rule_violation",
                    actor=player.id,
                    rule="reflect_call_failed",
                    error=str(e),
                )
                return Reflection(persona_id=player.id, text="")

        results = await asyncio.gather(
            *(_reflect_one(p) for p in self.players)
        )
        # Emit + persist in original player order for deterministic logs.
        for player, reflection in zip(self.players, results):
            self._private_thoughts[player.id].append(reflection)
            self._emit(
                "reflection",
                actor=player.id,
                text=reflection.text,
                after_turn=after_turn,
            )

    async def _gather_raised_hands(
        self, *, turn: int
    ) -> list[tuple[Seat, str]]:
        """Ask every persona whether they want to raise a hand with a
        candidate question. Returns the list of (player, question) tuples in
        self.players order — never reordered, so the MC's pick stays opaque
        but the event log stays deterministic.
        """
        prompt_by_player = {
            p.id: get_prompt(
                P.PERSONA_RAISE_HAND,
                scenario=self.scenario.text,
                qa_block=format_qa_block(self._qa_log),
                own_thoughts=format_thoughts(self._private_thoughts[p.id]),
                own_imaginings=format_imaginings(self._private_imaginings[p.id]),
            )
            for p in self.players
        }

        async def _ask_one(player: Seat) -> tuple[Seat, HandRaise | None]:
            raw = ""
            try:
                raw = await player.respond(
                    system=self._persona_systems[player.id],
                    user=prompt_by_player[player.id],
                    max_turns=config.PERSONA_MAX_TURNS,
                )
                parsed = parse_json_response(raw)
                return player, HandRaise.model_validate(parsed)
            except Exception as e:
                self._emit(
                    "rule_violation",
                    actor=player.id,
                    rule="raise_hand_must_be_json",
                    evidence=raw,
                    error=str(e),
                )
                return player, None

        results = await asyncio.gather(
            *(_ask_one(p) for p in self.players)
        )

        candidates: list[tuple[Seat, str]] = []
        for player, hand in results:
            if hand is None or not hand.raise_ or not hand.question.strip():
                self._emit(
                    "hand_passed",
                    actor=player.id,
                    turn=turn,
                )
                continue
            self._emit(
                "hand_raised",
                actor=player.id,
                question=hand.question,
                round="freeform",
                turn=turn,
            )
            candidates.append((player, hand.question))
        return candidates

    async def _mc_pick_asker(
        self,
        candidates: list[tuple[Seat, str]],
        *,
        turn: int,
    ) -> str:
        """MC arbitrarily picks a persona_id from the candidate pool, or
        returns the literal 'advance'. The reason is logged but NEVER fed
        into any persona prompt.
        """
        candidates_block = format_candidates_block([
            (p.id, self.persona_map[p.id].name, q)
            for (p, q) in candidates
        ])
        raw = await self.mc.respond(
            system=self._mc_system,
            user=get_prompt(
                P.MC_PICK_ASKER,
                scenario=self.scenario.text,
                qa_block=format_qa_block(self._qa_log),
                candidates_block=candidates_block,
                audience=self.audience,
            ),
            max_turns=config.MC_MAX_TURNS,
        )
        try:
            parsed = parse_json_response(raw)
            choice = PickChoice.model_validate(parsed)
        except Exception as e:
            self._emit(
                "rule_violation",
                actor="mc",
                rule="pick_asker_must_be_json",
                evidence=raw,
                error=str(e),
            )
            return "advance"
        self._emit(
            "mc_picked_asker",
            actor="mc",
            picked_id=choice.pick,
            reason=choice.reason,
            turn=turn,
        )
        return choice.pick

    async def _phase_attest(self) -> list[Attestation]:
        self._advance(Phase.ATTEST)
        prompt = get_prompt(
            P.PERSONA_ATTEST,
            scenario=self.scenario.text,
            qa_block=format_qa_block(self._qa_log),
        )

        async def _attest(player: Seat) -> tuple[Seat, str]:
            raw = await player.respond(
                system=self._persona_systems[player.id],
                user=prompt,
                max_turns=config.PERSONA_MAX_TURNS,
            )
            return player, raw

        results = await asyncio.gather(*(_attest(p) for p in self.players))

        attestations: list[Attestation] = []
        for player, raw in results:
            persona = self.persona_map[player.id]
            try:
                parsed = parse_json_response(raw)
                att = Attestation(
                    id=player.id,
                    name=persona.name,
                    choice=str(parsed["choice"]),
                    confidence=int(parsed["confidence"]),
                    reasoning=str(parsed["reasoning"]),
                )
            except Exception as e:
                self._emit("rule_violation", actor=player.id,
                           rule="attest_must_be_json", evidence=raw,
                           error=str(e))
                att = Attestation(
                    id=player.id,
                    name=persona.name,
                    choice=raw[:200],
                    confidence=5,
                    reasoning=raw[:500],
                )
            attestations.append(att)
            self._emit("attestation", actor=player.id, **att.model_dump())
        return attestations

    async def _phase_reveal(
        self, attestations: list[Attestation]
    ) -> tuple[str, list[Judgement]]:
        self._advance(Phase.REVEAL)
        twist = await self.mc.respond(
            system=self._mc_system,
            user=get_prompt(
                P.MC_TWIST,
                scenario=self.scenario.text,
                qa_block=format_qa_block(self._qa_log),
                att_block=format_attestation_block(attestations),
                audience=self.audience,
            ),
            max_turns=config.MC_MAX_TURNS,
        )
        self._emit("twist_revealed", actor="mc", twist=twist)

        raw = await self.mc.respond(
            system=self._mc_system,
            user=get_prompt(
                P.MC_JUDGEMENT,
                scenario=self.scenario.text,
                twist=twist,
                att_block=format_attestation_block(attestations),
                audience=self.audience,
            ),
            max_turns=config.MC_MAX_TURNS,
        )
        judgements = self._parse_judgements(raw, attestations)
        for j in judgements:
            self._emit("judgement", actor="mc", **j.model_dump())
        return twist, judgements

    async def _phase_tally(
        self,
        attestations: list[Attestation],
        judgements: list[Judgement],
    ) -> None:
        self._advance(Phase.TALLY)
        deductions = self._deductions_from_log()
        narration = await self.mc.respond(
            system=self._mc_system,
            user=get_prompt(
                P.MC_TALLY,
                scenario=self.scenario.text,
                att_block=format_attestation_block(attestations),
                jud_block=format_judgement_block(judgements),
                ded_block=format_deductions_block(deductions),
                audience=self.audience,
            ),
            max_turns=config.MC_MAX_TURNS,
        )
        self._emit("tally", actor="mc", narration=narration)

    # ── helpers ──────────────────────────────────────────────────────────

    def _parse_judgements(
        self, raw: str, attestations: list[Attestation]
    ) -> list[Judgement]:
        try:
            parsed = parse_json_response(raw)
            if not isinstance(parsed, list):
                raise ValueError("MC judgement must be a JSON array")
            return [Judgement.model_validate(j) for j in parsed]
        except Exception as e:
            self._emit("rule_violation", actor="mc",
                       rule="judgement_must_be_json_array",
                       evidence=raw, error=str(e))
            return [
                Judgement(name=a.name, verdict="unknown", reasoning=raw[:300])
                for a in attestations
            ]

    def _deductions_from_log(self) -> list[Deduction]:
        """Rebuild the list of arbitrary point deductions from the event log."""
        out: list[Deduction] = []
        for e in self.log.by_kind("points_deducted"):
            try:
                out.append(Deduction(
                    target=e.actor or e.data.get("target", "?"),
                    amount=int(e.data.get("amount", 0)),
                    reason=e.data.get("reason"),
                ))
            except Exception:
                continue
        return out

    def _advance(self, target: Phase) -> None:
        prev = self.phase
        self.phase = target
        self._emit("phase_changed", actor="engine", prev=prev.value, next=target.value)

    def _emit(self, kind, *, actor: str | None = None, **data) -> Event:
        evt = self.log.make(kind, self.phase, actor=actor, **data)
        try:
            self._on_event(evt)
        except Exception:
            logger.exception("on_event callback failed")
        return evt

    def _trace_context(self):
        """Wrap the round in a Langfuse trace if configured; else no-op."""
        if not tracing.is_active():
            return nullcontext()
        try:
            from langfuse import propagate_attributes
            player_ids = [p.id for p in self.players]
            return propagate_attributes(
                trace_name=f"wyr/{self.game_id}",
                session_id=self.game_id,
                metadata={
                    "scenario_id": self.scenario.id,
                    "scenario_text": self.scenario.text,
                    "audience": self.audience,
                    "players": json.dumps(player_ids),
                    "model_assignment": json.dumps(
                        self.assignment.snapshot(player_ids)
                    ),
                },
                tags=["wyr", "phase-1", *self.scenario.tags],
            )
        except Exception:
            logger.warning("propagate_attributes unavailable; running untraced")
            return nullcontext()


# ── Factory: build seats from persona ids + env ──────────────────────────

def build_engine(
    *,
    persona_ids: list[str],
    scenario: Scenario,
    assignment: ModelAssignment,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[Engine, list[str]]:
    """Construct an engine + return the active sink names so the CLI can show them.

    Validates up-front that the env keys for every provider referenced in
    `assignment` are actually set — this surfaces misconfigurations before we
    start making LLM calls rather than deep inside a streaming runner.
    """
    snapshot_models = list(assignment.snapshot(persona_ids).values())
    required = required_env_vars(snapshot_models)
    missing = sorted(k for k in required if not os.getenv(k))
    if missing:
        raise RuntimeError(
            "Missing provider API keys for the requested model assignment: "
            f"{missing}. Set them in .env or pick different models."
        )
    if not os.getenv("OPENAI_API_KEY"):
        # LiteLLM requires this env var to be *defined* (not necessarily valid)
        # even for non-OpenAI calls. Placeholder is fine for Anthropic-only runs.
        os.environ["OPENAI_API_KEY"] = "placeholder"

    persona_map: dict[str, personas.Persona] = {}
    seats: list[Seat] = []
    for pid in persona_ids:
        p = personas.get(pid)
        persona_map[pid] = p
        seats.append(LlmSeat(
            seat_id=pid,
            display_name=p.name,
            model=assignment.resolve_persona(pid),
        ))

    mc = LlmSeat(
        seat_id="mc",
        display_name="MC",
        model=assignment.resolve_mc(),
    )

    game_id = f"wyr_{uuid.uuid4().hex[:10]}"
    log, active_sinks = make_event_log(game_id=game_id)

    engine = Engine(
        mc=mc,
        players=seats,
        persona_map=persona_map,
        scenario=scenario,
        log=log,
        assignment=assignment,
        on_event=on_event,
    )
    return engine, active_sinks
