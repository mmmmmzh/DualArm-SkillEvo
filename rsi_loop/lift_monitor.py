"""Read-only, bounded verification policies for an accepted left-hand lift.

No state changes, simulator imports, network, evaluation feedback or controller
code in predict().  Values are from a single cut in the execution.  Only the
offline updater receives historical outcomes.  This does not simulate recovery.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Iterable

MODES = ("continue", "under_false", "gap_ge", "rise_le")
LIMIT_MM = 250


@dataclass(frozen=True)
class Lift:
    rise_mm: int
    gap_mm: float
    under: bool

    def __post_init__(self):
        if type(self.rise_mm) is not int or self.rise_mm <= 40:
            raise ValueError("Only printed left lifts strictly above 40 mm qualify")
        if type(self.gap_mm) not in (float, int) or not math.isfinite(self.gap_mm) or self.gap_mm < 0:
            raise ValueError("Missing or invalid tip gap")
        if type(self.under) is not bool:
            raise TypeError("under must be a bool")

    @classmethod
    def from_log(cls, rise_m, tip_m, object_m, under):
        if any(type(p) not in (list, tuple) or len(p) != 3 or
               any(type(x) not in (float, int) or not math.isfinite(x) for x in p)
               for p in (tip_m, object_m)):
            raise ValueError("Invalid position")
        if type(rise_m) not in (float, int) or not math.isfinite(rise_m):
            raise ValueError("Invalid rise")
        return cls(round(1000 * rise_m), round(1000 * math.dist(tip_m[:2], object_m[:2]), 2), under)


@dataclass(frozen=True)
class Rule:
    mode: str = "continue"
    threshold_mm: int = 0

    def __post_init__(self):
        if self.mode not in MODES or type(self.threshold_mm) is not int:
            raise ValueError("Invalid monitor policy")
        if self.mode in MODES[:2]:
            if self.threshold_mm != 0:
                raise ValueError("Unexpected threshold")
        elif not 1 <= self.threshold_mm <= LIMIT_MM:
            raise ValueError("Outside calibrated domain")

    def predict(self, x: Lift) -> bool:
        """True means flag for another check. Never alter the recorded action."""
        if not isinstance(x, Lift):
            raise TypeError("The monitor may only receive a Lift")
        if self.mode == "gap_ge":
            return x.gap_mm >= self.threshold_mm
        if self.mode == "rise_le":
            return x.rise_mm <= self.threshold_mm
        return self.mode == "under_false" and not x.under


@dataclass(frozen=True)
class Feedback:
    layout: str
    observation: Lift
    failed: bool

    def __post_init__(self):
        if not self.layout or not isinstance(self.observation, Lift) or type(self.failed) is not bool:
            raise ValueError("Incomplete feedback")


def metrics(pairs: Iterable[tuple[bool, bool]]) -> dict:
    """Arguments are (flagged, ultimately failed). Undefined ratios are null."""
    counts = Counter()
    for flag, failed in pairs:
        if type(flag) is not bool or type(failed) is not bool:
            raise TypeError("Only known outcomes are scorable")
        counts[flag, failed] += 1
    tp, fp = counts[True, True], counts[True, False]
    fn, tn = counts[False, True], counts[False, False]
    return dict(n=tp + fp + fn + tn, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                false_positive_rate=fp / (fp + tn) if fp + tn else None)


def fit(history: Iterable[Feedback]) -> Rule:
    """Maximise layout-averaged (detected failures - false alarms) / exposures.

    Ties prefer fewer false positives, then no changes, then the largest
    separation from observed feature values. Fit one transparent comparison.
    """
    history = tuple(history)
    if not history or not any(h.failed for h in history) or all(h.failed for h in history):
        return Rule()
    sizes = Counter(h.layout for h in history)
    weights = [Fraction(1, sizes[h.layout]) for h in history]
    choices = [Rule(), Rule("under_false")]
    for mode in MODES[2:]:
        choices.extend(Rule(mode, t) for t in range(1, LIMIT_MM + 1))

    def rank(rule):
        flagged = [rule.predict(h.observation) for h in history]
        gain = sum(w if h.failed else -w for h, w, flag in zip(history, weights, flagged) if flag)
        waste = sum(flag and not h.failed for h, flag in zip(history, flagged))
        distance = 0
        if rule.mode in MODES[2:]:
            key = "gap_mm" if rule.mode == "gap_ge" else "rise_mm"
            distance = min(abs(getattr(h.observation, key) - rule.threshold_mm) for h in history)
        return gain, -waste, rule.mode == "continue", distance

    return max(choices, key=rank)


def update(previous: Rule, history: Iterable[Feedback], proposed: Rule | None = None):
    """Accept only a strict net improvement with no newly flagged historical success.

    A proposal, including one from a model, is data parsed through Rule; no
    model-supplied code runs. Historical validation does not prove transfer.
    """
    history = tuple(history)
    new = fit(history) if proposed is None else proposed
    if not isinstance(previous, Rule) or not isinstance(new, Rule):
        raise TypeError("A policy must be a Rule")
    before = metrics((previous.predict(h.observation), h.failed) for h in history)
    after = metrics((new.predict(h.observation), h.failed) for h in history)
    added_fp = sum(not h.failed and new.predict(h.observation) and not previous.predict(h.observation)
                   for h in history)
    accept = not added_fp and after["tp"] - after["fp"] > before["tp"] - before["fp"]
    return (new if accept else previous), dict(parent=asdict(previous), proposal=asdict(new),
        before=before, after=after, new_false_alerts=added_fp, accepted=accept)
