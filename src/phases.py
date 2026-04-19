"""Phase enum + linear transitions for a WYR round."""

from __future__ import annotations

from enum import Enum


class Phase(str, Enum):
    INIT = "init"
    SILENT = "silent"
    QUESTIONS = "questions"
    ATTEST = "attest"
    REVEAL = "reveal"
    TALLY = "tally"
    DONE = "done"


_LINEAR: list[Phase] = [
    Phase.INIT,
    Phase.SILENT,
    Phase.QUESTIONS,
    Phase.ATTEST,
    Phase.REVEAL,
    Phase.TALLY,
    Phase.DONE,
]


def next_phase(current: Phase) -> Phase:
    idx = _LINEAR.index(current)
    if idx >= len(_LINEAR) - 1:
        return Phase.DONE
    return _LINEAR[idx + 1]
