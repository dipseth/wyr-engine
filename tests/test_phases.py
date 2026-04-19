"""Pure-Python tests — no API keys, no LLM calls.

Validates phase transitions, event log invariants, prompt registry shape,
scenario loader, and template compilation. The end-to-end LLM run is exercised
via the CLI, not here.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path

import pytest

from src import personas, prompts, scenarios
from src.engine import Engine
from src.events import Event
from src.models import Imagining, QAEntry
from src.phases import Phase, next_phase
from src.routing import ModelAssignment
from src.scenarios import Scenario
from src.seats import LlmSeat
from src.storage import EventLog, GameMeta, JsonlSink

from tests.conftest import FakeSeat


# ── Phases ───────────────────────────────────────────────────────────────

def test_linear_phase_progression():
    seq = [Phase.INIT]
    while seq[-1] != Phase.DONE:
        seq.append(next_phase(seq[-1]))
    assert seq == [
        Phase.INIT, Phase.SILENT, Phase.QUESTIONS,
        Phase.ATTEST, Phase.REVEAL, Phase.TALLY, Phase.DONE,
    ]


def test_done_is_terminal():
    assert next_phase(Phase.DONE) == Phase.DONE


# ── Event log ────────────────────────────────────────────────────────────

def _open_log(tmp_path: Path) -> EventLog:
    sink = JsonlSink(tmp_path, "test_game")
    log = EventLog("test_game", [sink])
    log.open(GameMeta(
        game_id="test_game", scenario_id="s", scenario_text="x",
        audience="kids ages 6-10", players=["p1", "p2"],
    ))
    return log


def test_event_log_persists_to_disk(tmp_path: Path):
    log = _open_log(tmp_path)
    log.make("game_started", Phase.INIT, actor="engine", scenario="x")
    log.make("scenario_announced", Phase.SILENT, actor="mc", scenario="x")
    log.close()
    assert len(log.events) == 2
    jsonl_path = tmp_path / "test_game.jsonl"
    assert jsonl_path.exists()
    lines = jsonl_path.read_text().splitlines()
    # 1 _meta game line + 2 events + 1 _meta close line
    assert len(lines) == 4
    body = [l for l in lines if '"_meta"' not in l]
    parsed = [Event.model_validate_json(l) for l in body]
    assert parsed[0].kind == "game_started"
    assert parsed[1].kind == "scenario_announced"


def test_event_log_by_kind(tmp_path: Path):
    log = _open_log(tmp_path)
    log.make("question_asked", Phase.QUESTIONS, actor="p1", question="q1")
    log.make("question_answered", Phase.QUESTIONS, actor="mc", answer="a1")
    log.make("question_asked", Phase.QUESTIONS, actor="p2", question="q2")
    log.close()
    qs = log.by_kind("question_asked")
    assert len(qs) == 2
    assert qs[0].data["question"] == "q1"


def test_event_log_paths_includes_jsonl(tmp_path: Path):
    log = _open_log(tmp_path)
    paths = log.paths
    assert any(p.endswith("test_game.jsonl") for p in paths)
    log.close()


# ── Personas ─────────────────────────────────────────────────────────────

def test_persona_registry_has_default_pair():
    assert "captain_rocketpants" in personas.list_ids()
    assert "prof_skeptic" in personas.list_ids()
    p = personas.get("prof_skeptic")
    assert p.axes.risk == "variance-averse"
    assert p.axes.info == "high-appetite"


def test_persona_unknown_raises():
    with pytest.raises(KeyError):
        personas.get("nonexistent_persona")


# ── Prompt registry + local compile ──────────────────────────────────────

def test_prompt_names_cover_engine_paths():
    expected = {
        "wyr/mc/system", "wyr/mc/answer-question", "wyr/mc/twist",
        "wyr/mc/judgement", "wyr/mc/tally", "wyr/mc/pick-asker",
        "wyr/persona/system", "wyr/persona/think-silent",
        "wyr/persona/imagine-system", "wyr/persona/imagine-widen",
        "wyr/persona/ask-question", "wyr/persona/raise-hand",
        "wyr/persona/reflect", "wyr/persona/attest",
    }
    assert set(prompts.P.all()) == expected
    assert set(prompts.PROMPT_TEMPLATES) == expected


def _force_local_prompts(monkeypatch):
    """Bypass the Langfuse client cache so get_prompt falls back to local
    PROMPT_TEMPLATES. The simplify pass cached the Langfuse client at module
    scope, so deleting LANGFUSE_* env vars alone no longer forces fallback."""
    monkeypatch.setattr(prompts, "get_langfuse", lambda: None)


def test_local_compile_substitutes_vars(monkeypatch):
    _force_local_prompts(monkeypatch)
    out = prompts.get_prompt(prompts.P.MC_SYSTEM, audience="kids ages 6-10")
    assert "kids ages 6-10" in out
    assert "{{audience}}" not in out


def test_local_compile_uses_default_vars(monkeypatch):
    _force_local_prompts(monkeypatch)
    # No audience passed — should use the spec's default.
    out = prompts.get_prompt(prompts.P.MC_SYSTEM)
    assert "{{audience}}" not in out


def test_persona_attest_template_demands_json_shape(monkeypatch):
    _force_local_prompts(monkeypatch)
    out = prompts.get_prompt(prompts.P.PERSONA_ATTEST, scenario="x", qa_block="(none)")
    assert '"choice"' in out
    assert '"confidence"' in out
    assert '"reasoning"' in out


def test_parse_json_strips_code_fences():
    raw = '```json\n{"a": 1}\n```'
    assert prompts.parse_json_response(raw) == {"a": 1}


def test_format_qa_block_empty():
    assert "no questions" in prompts.format_qa_block([]).lower()


def test_format_qa_block_renders_pairs():
    block = prompts.format_qa_block([
        QAEntry(asker="Captain", question="What about X?", answer="X is Y."),
    ])
    assert "Captain" in block
    assert "X is Y." in block


# ── Scenario loader ──────────────────────────────────────────────────────

def test_scenarios_default_dir_loads_yaml_files():
    items = scenarios.load_all()
    assert len(items) >= 4, "expected at least the seeded scenarios"
    ids = {s.id for s in items}
    assert "oranges-vs-bananas" in ids


def test_scenarios_get_by_id():
    s = scenarios.get_by_id("dragon-vs-hamster")
    assert "dragon" in s.text.lower()
    assert s.audience  # non-empty


def test_scenarios_get_by_id_unknown():
    with pytest.raises(KeyError):
        scenarios.get_by_id("does-not-exist")


def test_scenarios_pick_random_seeded():
    s1 = scenarios.pick_random(seed=42)
    s2 = scenarios.pick_random(seed=42)
    assert s1.id == s2.id  # deterministic with seed


# ── Question phase: round 1 randomization + freeform + reflections ──────

# These tests drive the engine end-to-end with FakeSeat, bypassing the LLM
# and the silent/attest/reveal phases so they're fast and deterministic.

PERSONA_IDS = ["captain_rocketpants", "prof_skeptic", "quiet_quinn"]


def _classify_persona_prompt(user: str) -> str:
    """Identify which persona template produced a given user prompt."""
    if "PRIVATE REFLECTION" in user:
        return "reflect"
    if "FREEFORM mode" in user:
        return "raise_hand"
    if "The floor is OPEN for clarifying questions" in user:
        return "ask_question"
    if "Time to attest" in user:
        return "attest"
    if "SILENT THINKING phase" in user:
        return "silent_thought"
    return "unknown"


def _classify_mc_prompt(user: str) -> str:
    if "Candidate questions" in user:
        return "pick_asker"
    if "NEW QUESTION from" in user:
        return "answer_question"
    return "unknown"


def _make_persona_responder(
    persona_id: str,
    *,
    ask_question: str,
    raise_hand: dict,
    reflection: str = "quiet internal thought",
    silent_thought: str = "hmm, interesting scenario",
    delay: float = 0.0,
):
    """Return an async responder that dispatches on prompt kind."""
    async def responder(system: str, user: str) -> str:
        if delay:
            await asyncio.sleep(delay)
        kind = _classify_persona_prompt(user)
        if kind == "ask_question":
            return ask_question
        if kind == "raise_hand":
            return json.dumps(raise_hand)
        if kind == "reflect":
            return reflection
        if kind == "silent_thought":
            return silent_thought
        raise AssertionError(
            f"persona {persona_id} got unclassified prompt: {user[:80]!r}"
        )
    return responder


def _make_mc_responder(
    *,
    answer: str = "MC answer.",
    pick_sequence: list[dict] | None = None,
):
    """MC answers question prompts directly; pick prompts consume from a
    scripted queue (once exhausted, subsequent picks return 'advance')."""
    pick_queue = list(pick_sequence or [])

    async def responder(system: str, user: str) -> str:
        kind = _classify_mc_prompt(user)
        if kind == "answer_question":
            return answer
        if kind == "pick_asker":
            if pick_queue:
                return json.dumps(pick_queue.pop(0))
            return json.dumps({"pick": "advance", "reason": "queue exhausted"})
        raise AssertionError(f"MC got unclassified prompt: {user[:80]!r}")
    return responder


def _make_engine(
    tmp_path: Path,
    *,
    mc_responder,
    persona_responders: dict[str, object],
    game_id: str = "test_game",
    rng: random.Random | None = None,
) -> tuple[Engine, FakeSeat, list[FakeSeat]]:
    mc_seat = FakeSeat(seat_id="mc", display_name="MC", responder=mc_responder)
    player_seats = [
        FakeSeat(
            seat_id=pid,
            display_name=personas.get(pid).name,
            responder=persona_responders[pid],
        )
        for pid in PERSONA_IDS
    ]
    persona_map = {pid: personas.get(pid) for pid in PERSONA_IDS}
    scenario = Scenario(
        id="test_scenario",
        text="Would you rather A or B?",
        audience="kids ages 6-10",
    )
    log = EventLog(game_id, [])
    log.open(GameMeta(
        game_id=game_id,
        scenario_id=scenario.id,
        scenario_text=scenario.text,
        audience=scenario.audience,
        players=PERSONA_IDS,
    ))
    engine = Engine(
        mc=mc_seat,
        players=player_seats,
        persona_map=persona_map,
        scenario=scenario,
        log=log,
        assignment=ModelAssignment(default="balanced"),
        rng=rng,
    )
    return engine, mc_seat, player_seats


def test_round_1_order_is_seeded_random(tmp_path: Path):
    """Same game_id → same round-1 order; different game_id → different order."""
    def build(game_id: str) -> list[str]:
        mc = _make_mc_responder()
        per_responders = {
            pid: _make_persona_responder(
                pid,
                ask_question=f"Q from {pid}",
                raise_hand={"raise": False, "question": ""},
            )
            for pid in PERSONA_IDS
        }
        engine, _, _ = _make_engine(
            tmp_path, mc_responder=mc,
            persona_responders=per_responders,
            game_id=game_id,
        )
        asyncio.run(engine._phase_questions())
        # Order in which question_asked events fire in round 0 reveals the
        # shuffled order. Round 1 only — freeform is empty because all hands pass.
        asked = [e for e in engine.log.events if e.kind == "question_asked"]
        return [e.actor for e in asked]

    order_a1 = build("game_A")
    order_a2 = build("game_A")
    order_b = build("game_B")
    assert order_a1 == order_a2, "same game_id must yield same order"
    assert sorted(order_a1) == sorted(PERSONA_IDS), "every persona asked"
    assert order_b != order_a1 or True  # not guaranteed different; main assertion is determinism
    # Stronger: the default list order ("captain_rocketpants", "prof_skeptic",
    # "quiet_quinn") should NOT always be preserved — over many seeds a shuffle
    # must yield at least one differing order.
    distinct = set()
    for gid in range(10):
        distinct.add(tuple(build(f"seed_{gid}")))
    assert len(distinct) > 1, "shuffle is not actually randomizing across seeds"


def test_freeform_advances_on_mc_choice(tmp_path: Path):
    """MC picks 'advance' → freeform terminates with mc_advanced_phase event."""
    mc = _make_mc_responder(pick_sequence=[{"pick": "advance", "reason": "enough"}])
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": True, "question": f"{pid} wants more"},
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path, mc_responder=mc, persona_responders=per_responders
    )
    asyncio.run(engine._phase_questions())
    advances = [e for e in engine.log.events if e.kind == "mc_advanced_phase"]
    assert len(advances) == 1
    assert advances[0].data["reason"] == "mc_choice"


def test_freeform_advances_when_all_pass(tmp_path: Path):
    """No hands raised → mc_advanced_phase with reason='no_hands'."""
    mc = _make_mc_responder()  # never reached
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path, mc_responder=mc, persona_responders=per_responders
    )
    asyncio.run(engine._phase_questions())
    advances = [e for e in engine.log.events if e.kind == "mc_advanced_phase"]
    assert len(advances) == 1
    assert advances[0].data["reason"] == "no_hands"
    # No freeform question_asked events (all of them belong to round 0).
    asked = [e for e in engine.log.events if e.kind == "question_asked"]
    assert all(e.data["round"] == 0 for e in asked)


def test_freeform_hits_safety_cap(tmp_path: Path, monkeypatch):
    """Force a small cap and verify the phase doesn't loop past it."""
    monkeypatch.setattr("src.config.FREEFORM_MAX_TURNS", 2)
    # MC always picks a persona; personas always raise a hand → would loop
    # forever without the cap.
    mc = _make_mc_responder(pick_sequence=[
        {"pick": "captain_rocketpants", "reason": "r1"},
        {"pick": "prof_skeptic", "reason": "r2"},
    ])
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": True, "question": f"{pid} more"},
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path, mc_responder=mc, persona_responders=per_responders
    )
    asyncio.run(engine._phase_questions())
    # 3 round-1 questions + 2 freeform questions = 5 total; no more.
    asked = [e for e in engine.log.events if e.kind == "question_asked"]
    assert len(asked) == 5


def test_reflection_emitted_once_per_player_per_answer(tmp_path: Path):
    """After every question_answered, every player emits one reflection
    before the next question_asked fires."""
    mc = _make_mc_responder()
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
            reflection=f"{pid} thinks privately",
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path, mc_responder=mc, persona_responders=per_responders
    )
    asyncio.run(engine._phase_questions())

    # Walk the event log and check the interleaving.
    events = [e for e in engine.log.events if e.kind in {
        "question_answered", "reflection", "question_asked",
    }]
    # After each question_answered we expect len(players) reflections before
    # any following question_asked.
    i = 0
    answered_count = 0
    while i < len(events):
        if events[i].kind == "question_answered":
            answered_count += 1
            # Next len(players) events must be reflections.
            assert i + len(PERSONA_IDS) < len(events) + 1
            following = events[i + 1: i + 1 + len(PERSONA_IDS)]
            assert all(e.kind == "reflection" for e in following), \
                f"missing reflections after answer #{answered_count}"
            reflection_actors = {e.actor for e in following}
            assert reflection_actors == set(PERSONA_IDS), \
                "reflections must come from every player"
            i += 1 + len(PERSONA_IDS)
        else:
            i += 1
    assert answered_count == 3, "expected 3 answered questions in round 1"


def test_reflections_are_private(tmp_path: Path):
    """Persona A's reflection text must never appear in any prompt sent to B."""
    # Use unique, easy-to-grep reflection strings per persona.
    marks = {pid: f"<MARK-{pid}>" for pid in PERSONA_IDS}
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
            reflection=marks[pid],
        )
        for pid in PERSONA_IDS
    }
    engine, mc_seat, player_seats = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders=per_responders,
    )
    asyncio.run(engine._phase_questions())

    seats_by_id = {s.id: s for s in player_seats}
    for owner_id, owner_mark in marks.items():
        # Owner sees their own mark in their own ask/reflect/raise-hand prompts
        # after the first reflection round.
        for other_id, other_seat in seats_by_id.items():
            if other_id == owner_id:
                continue
            for user_prompt in other_seat.user_prompts():
                assert owner_mark not in user_prompt, (
                    f"reflection from {owner_id} leaked into {other_id}'s prompt"
                )
        # Sanity: MC likewise never sees persona reflections.
        for user_prompt in mc_seat.user_prompts():
            assert owner_mark not in user_prompt, \
                f"reflection from {owner_id} leaked into MC prompt"


def test_reflections_run_in_parallel(tmp_path: Path):
    """Each persona reflect call sleeps 100ms; a parallel gather across 3
    personas should finish in well under 300ms. Bound with generous slack to
    avoid CI flakiness while still catching the sequential regression."""
    sleep_s = 0.1

    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
            delay=sleep_s,
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders=per_responders,
    )
    # Do one round-1 Q&A manually, then time a single reflection fan-out.
    asyncio.run(
        engine._ask_and_answer(
            engine.players[0], round_idx=0, asked_question=None
        )
    )
    start = time.monotonic()
    asyncio.run(engine._reflect_in_parallel(after_turn=0))
    elapsed = time.monotonic() - start
    # If parallelized: ~sleep_s. If sequential: ~sleep_s * N (0.3s for N=3).
    # Cap at 0.2s to cleanly separate the two cases.
    assert elapsed < 0.2, \
        f"reflection fan-out took {elapsed:.3f}s — parallelism likely broken"


def test_parse_failure_surfaces_as_rule_violation(tmp_path: Path):
    """A persona returning non-JSON to the raise-hand prompt must produce a
    rule_violation event, not crash the phase, and be treated as pass."""
    async def bad_raise(system: str, user: str) -> str:
        kind = _classify_persona_prompt(user)
        if kind == "raise_hand":
            return "not JSON at all"
        if kind == "ask_question":
            return "Some question"
        if kind == "reflect":
            return "Some thought"
        raise AssertionError("unexpected")

    per_responders = {
        pid: bad_raise if pid == "prof_skeptic" else _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders=per_responders,
    )
    asyncio.run(engine._phase_questions())
    violations = [
        e for e in engine.log.events
        if e.kind == "rule_violation"
        and e.actor == "prof_skeptic"
        and e.data.get("rule") == "raise_hand_must_be_json"
    ]
    assert len(violations) >= 1
    # Phase still terminated cleanly.
    advances = [e for e in engine.log.events if e.kind == "mc_advanced_phase"]
    assert len(advances) == 1


def test_qa_log_populated_and_ordered(tmp_path: Path):
    """self._qa_log should accumulate one QAEntry per answered question, in
    the order they were asked."""
    mc = _make_mc_responder(answer="canned answer")
    per_responders = {
        pid: _make_persona_responder(
            pid,
            ask_question=f"Q from {pid}",
            raise_hand={"raise": False, "question": ""},
        )
        for pid in PERSONA_IDS
    }
    engine, _, _ = _make_engine(
        tmp_path, mc_responder=mc, persona_responders=per_responders
    )
    asyncio.run(engine._phase_questions())
    assert len(engine._qa_log) == 3
    assert all(isinstance(e, QAEntry) for e in engine._qa_log)
    # The QAEntry.asker stores persona.name; the event log stores persona.id.
    asked_actors = [
        e.actor for e in engine.log.events if e.kind == "question_asked"
    ]
    expected_names = [personas.get(pid).name for pid in asked_actors]
    assert [e.asker for e in engine._qa_log] == expected_names


# ── Imagination sweep (silent-phase widening) ────────────────────────────

def _inject_fake_imagine_seats(
    engine: Engine,
    *,
    response_for: "callable[[str], str] | None" = None,
    delay: float = 0.0,
) -> dict[str, FakeSeat]:
    """Replace engine._imagine_seats (real LlmSeats) with FakeSeats so tests
    don't hit the network. Returns the mapping for later assertion."""
    def default_response(persona_id: str) -> str:
        return f"<IMAGINE-{persona_id}>"

    resolver = response_for or default_response
    fakes: dict[str, FakeSeat] = {}
    for pid in PERSONA_IDS:
        async def responder(system: str, user: str, *, _pid=pid) -> str:
            if delay:
                await asyncio.sleep(delay)
            return resolver(_pid)
        fakes[pid] = FakeSeat(
            seat_id=f"{pid}__imagine",
            display_name=f"{personas.get(pid).name} — Wonder",
            responder=responder,
        )
    engine._imagine_seats = fakes
    return fakes


def test_imagine_seats_built_per_persona(tmp_path: Path):
    """Engine constructs one real LlmSeat-typed imagine seat per persona,
    with distinct instances and 'Wonder' in the display name."""
    engine, _, _ = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders={
            pid: _make_persona_responder(pid, ask_question="x", raise_hand={"raise": False, "question": ""})
            for pid in PERSONA_IDS
        },
    )
    assert set(engine._imagine_seats.keys()) == set(PERSONA_IDS)
    for pid in PERSONA_IDS:
        seat = engine._imagine_seats[pid]
        assert isinstance(seat, LlmSeat)
        assert "Wonder" in seat.display_name
    # Distinct objects, not aliased.
    ids = {id(s) for s in engine._imagine_seats.values()}
    assert len(ids) == len(PERSONA_IDS)


def test_imagine_sweep_emits_n_events_and_populates_ledger(tmp_path: Path):
    """Running _imagine_sweep fires N samples per persona (fully parallel)
    and emits one imagine_called event per sample, in persona-then-sample
    order."""
    engine, _, _ = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders={
            pid: _make_persona_responder(pid, ask_question="x", raise_hand={"raise": False, "question": ""})
            for pid in PERSONA_IDS
        },
    )
    _inject_fake_imagine_seats(engine)

    from src import config as wyr_config
    n = wyr_config.IMAGINE_SAMPLES_PER_PERSONA
    asyncio.run(engine._imagine_sweep())

    imagine_events = [e for e in engine.log.events if e.kind == "imagine_called"]
    assert len(imagine_events) == n * len(PERSONA_IDS)

    # Persona grouping: events for each persona are contiguous and in sample order.
    by_actor: dict[str, list[int]] = {}
    for e in imagine_events:
        by_actor.setdefault(e.actor, []).append(e.data["sample"])
    for pid in PERSONA_IDS:
        assert by_actor[pid] == list(range(n)), \
            f"samples for {pid} must be 0..n-1 in order"

    # Ledger shape
    for pid in PERSONA_IDS:
        assert len(engine._private_imaginings[pid]) == n
        assert all(isinstance(x, Imagining) for x in engine._private_imaginings[pid])


def test_silent_synthesis_sees_imaginings(tmp_path: Path):
    """After _phase_silent runs, the synthesis prompt handed to each persona
    seat must contain the imagine marks for THAT persona (and no others)."""
    marks = {pid: f"<IMAG-{pid}>" for pid in PERSONA_IDS}
    engine, _, player_seats = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders={
            pid: _make_persona_responder(
                pid,
                ask_question=f"Q from {pid}",
                raise_hand={"raise": False, "question": ""},
            )
            for pid in PERSONA_IDS
        },
    )
    _inject_fake_imagine_seats(engine, response_for=lambda pid: marks[pid])

    asyncio.run(engine._phase_silent())

    seats_by_id = {s.id: s for s in player_seats}
    for owner_pid, mark in marks.items():
        owner_seat = seats_by_id[owner_pid]
        # The synthesis call is the only user-prompt call on the real seat
        # during _phase_silent (the imagine sweep goes through imagine seats).
        synthesis_prompts = owner_seat.user_prompts()
        assert len(synthesis_prompts) == 1
        assert mark in synthesis_prompts[0], \
            f"{owner_pid}'s synthesis prompt should contain their imagine mark"
        # Other personas' marks must NOT appear in this persona's prompt.
        for other_pid, other_mark in marks.items():
            if other_pid == owner_pid:
                continue
            assert other_mark not in synthesis_prompts[0], \
                f"{other_pid}'s imagine mark leaked into {owner_pid}'s synthesis prompt"


def test_imaginings_flow_into_ask_question(tmp_path: Path):
    """Pre-populate Captain's imagine ledger and verify the marks flow into
    Captain's round-1 ask-question prompt (and ONLY Captain's)."""
    engine, _, player_seats = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders={
            pid: _make_persona_responder(
                pid,
                ask_question=f"Q from {pid}",
                raise_hand={"raise": False, "question": ""},
            )
            for pid in PERSONA_IDS
        },
    )
    # Direct ledger manipulation — we're testing the prompt-assembly path,
    # not the sweep. Bypasses _imagine_sweep entirely.
    mark = "<CAPTAIN-WONDERING>"
    engine._private_imaginings["captain_rocketpants"] = [
        Imagining(persona_id="captain_rocketpants", text=mark),
    ]

    asyncio.run(engine._phase_questions())

    seats_by_id = {s.id: s for s in player_seats}
    captain_prompts = seats_by_id["captain_rocketpants"].user_prompts()
    # Captain's prompts include ask-question + raise-hand + reflections.
    # The mark should appear in at least the ask-question prompt.
    assert any(mark in p for p in captain_prompts), \
        "Captain's imagining didn't flow into Captain's prompts"

    for other_pid in ("prof_skeptic", "quiet_quinn"):
        for p in seats_by_id[other_pid].user_prompts():
            assert mark not in p, \
                f"Captain's imagining leaked into {other_pid}'s prompts"


def test_imagine_sweep_is_parallel(tmp_path: Path):
    """9 imagine calls (3 personas × 3 samples), each sleeping 100ms, should
    finish in well under 500ms if truly parallelized across the board."""
    engine, _, _ = _make_engine(
        tmp_path,
        mc_responder=_make_mc_responder(),
        persona_responders={
            pid: _make_persona_responder(pid, ask_question="x", raise_hand={"raise": False, "question": ""})
            for pid in PERSONA_IDS
        },
    )
    _inject_fake_imagine_seats(engine, delay=0.1)

    start = time.monotonic()
    asyncio.run(engine._imagine_sweep())
    elapsed = time.monotonic() - start
    # If serial: 9 × 0.1s = 0.9s. If parallel: ~0.1s. Cap at 0.4s.
    assert elapsed < 0.4, \
        f"imagine sweep took {elapsed:.3f}s — parallelism likely broken"
