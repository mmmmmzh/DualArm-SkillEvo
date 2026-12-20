"""Passive two-reading diagnostic. No scene IDs, reward, source code or commands.

The stream consists of printed warnings. Adjacent messages need not represent
adjacent simulator calls. Action-level attribution is a separate offline check.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Iterable, Iterator

from .approach_evidence import WARN, point


# STALL_TOL and STEP in the three archived programs, converted to mm.
TOLERANCE = 30.0
STEP = 30.0
# Coordinates in stdout are rounded to 0.1 mm per axis.
ROUNDING = 0.2
POLICIES = ("single", "repeat", "nearby", "transverse")


@dataclass(frozen=True)
class Reading:
    line: int
    hand: str
    command: tuple[float, ...]
    achieved: tuple[float, ...]
    miss_mm: float


@dataclass(frozen=True)
class Alert:
    line: int
    hand: str
    policies: tuple[str, ...]
    miss_mm: float
    previous_line: int | None = None
    step_mm: float | None = None
    transverse_mm: tuple[float, float] | None = None


def parse(line: int, text: str) -> Reading | None:
    match = WARN.fullmatch(text)
    if not match:
        return None
    hand, target, actual, off, _ = match.groups()
    command = tuple(point(json.loads(target)))
    achieved = tuple(point(json.loads(actual)))
    miss = round(float(off) * 10, 4)
    if not math.isfinite(miss) or abs(1000 * math.dist(command, achieved) - miss) > 0.5 + ROUNDING:
        raise ValueError("Inconsistent warning distance")
    return Reading(line, hand, command, achieved, miss)


def transverse(r: Reading, unit: tuple[float, ...]) -> float:
    error = [1000 * (x - goal) for x, goal in zip(r.achieved, r.command)]
    along = sum(x * u for x, u in zip(error, unit))
    return math.hypot(*(x - along * u for x, u in zip(error, unit)))


def evaluate(previous: Reading | None, current: Reading) -> Alert | None:
    if current.miss_mm <= TOLERANCE:
        return None
    policies = ["single"]
    if (previous is None or previous.hand != current.hand or
            previous.line + 1 != current.line or previous.miss_mm <= TOLERANCE):
        return Alert(current.line, current.hand, tuple(policies), current.miss_mm)
    policies.append("repeat")
    step = math.dist(current.command, previous.command) * 1000
    side = None
    if ROUNDING < step <= STEP + ROUNDING:
        policies.append("nearby")
        direction = tuple(1000 * (x - y) / step for x, y in zip(current.command, previous.command))
        side = (transverse(previous, direction), transverse(current, direction))
        if min(side) > TOLERANCE:
            policies.append("transverse")
        side = tuple(round(v, 3) for v in side)
    return Alert(current.line, current.hand, tuple(policies), current.miss_mm,
                 previous.line, round(step, 3), side)


def stream(lines: Iterable[str]) -> Iterator[Alert]:
    """Yield now, before asking the source for the next printed line."""
    previous = None
    for line, raw in enumerate(lines, start=1):
        text = raw.strip()
        if text.startswith(("DONE leftover ", "Generated program:", "Code block 1 done")):
            break
        current = parse(line, text)
        if current:
            alert = evaluate(previous, current)
            if alert:
                yield alert
        previous = current
