"""Prefix-only screening for a planning conflict before the first bottle grasp.

The frozen programs print a strict arm-assignment pass followed by ORDER and a
directed blocker list. Neither future actions, bottle coordinates, version names
nor a final outcome are arguments to Rule.predict. Decisions are advisory.
"""
from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

BOTTLES = ("bottles1", "bottles2", "bottles3")
HANDS = {"left", "right"}


@dataclass(frozen=True)
class Plan:
    rejected_hands: int
    blocks_other: bool
    blocked_by_other: bool

    def __post_init__(self):
        if type(self.rejected_hands) is not int or self.rejected_hands not in (0, 1, 2):
            raise ValueError("Invalid hand count")
        if type(self.blocks_other) is not bool or type(self.blocked_by_other) is not bool:
            raise ValueError("Directed edges must be Boolean")


def read_plan(lines: Iterable[str]) -> tuple[int, dict[str, Plan]]:
    """Consume exactly the prefix through ORDER. Reject missing or ambiguous cues."""
    rejections = {name: set() for name in BOTTLES}
    started = assigned = False
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if line.startswith(("GRASP ", "Generated program:", "DONE ", "DROP ", "STAGED ")):
            raise ValueError("Missing ORDER before manipulation")
        if line.startswith("BOTTLES "):
            if started or set(ast.literal_eval(line[8:])) != set(BOTTLES):
                raise ValueError("Invalid initial object list")
            started = True
        elif not started:
            continue
        elif line.startswith("ARMS "):
            arms = ast.literal_eval(line[5:])
            if assigned or set(arms) != set(BOTTLES) or not set(arms.values()) <= HANDS:
                raise ValueError("Invalid arms")
            assigned = True
        elif line.startswith("ORDER "):
            order, sep, values = line[6:].partition(" blockers ")
            if not assigned or not sep or sorted(ast.literal_eval(order)) != list(BOTTLES):
                raise ValueError("Missing arm assignment or invalid order")
            edges = ast.literal_eval(values)
            if set(edges) != set(BOTTLES) or any(
                not isinstance(blockers,list) or len(blockers)>1 or
                not set(blockers) <= (set(BOTTLES)-{key}) for key,blockers in edges.items()
            ):
                raise ValueError("Invalid approach graph")
            blockers = {x for values in edges.values() for x in values}
            return n, {b: Plan(len(rejections[b]), b in blockers, bool(edges[b])) for b in BOTTLES}
        elif line.startswith(("folded-back approach rejected ", "no grasp ")):
            offset = 3 if line.startswith("folded-back") else 2
            b, hand = line.split()[offset:offset+2]
            if assigned or b not in rejections or hand not in HANDS or hand in rejections[b]:
                raise ValueError("Ambiguous planning decision")
            rejections[b].add(hand)
        elif line:
            raise ValueError(f"Unrecognized assignment event at line {n}")
    raise ValueError("Incomplete assignment")


@dataclass(frozen=True)
class Rule:
    minimum_rejected: int = 0
    edge: str = "off"

    def __post_init__(self):
        if type(self.minimum_rejected) is not int or self.minimum_rejected not in (0,1,2):
            raise ValueError("Invalid threshold")
        if self.edge not in ("off", "any", "blocks", "blocked"):
            raise ValueError("Unknown condition")
        if self.edge=="off" and self.minimum_rejected:
            raise ValueError("Inactive rule cannot have a threshold")

    def predict(self, x: Plan) -> bool:
        if not isinstance(x, Plan):
            raise TypeError("A plan observation is required")
        return x.rejected_hands >= self.minimum_rejected and {
            "off":False, "any":True, "blocks":x.blocks_other, "blocked":x.blocked_by_other
        }[self.edge]


CANDIDATES = (Rule(),) + tuple(Rule(n,k) for n in (0,1,2) for k in ("any","blocks","blocked"))


def fit(rows: Iterable[tuple[str, Plan, bool]]) -> Rule:
    """Maximize layout-weighted detections with no historical false alarm.

    Require evidence in two layouts. Prefer a simpler rule, then the fixed
    candidate order. No model code or unbounded predicates can be executed.
    """
    rows = tuple(rows)
    if any(not isinstance(x,Plan) or not k or type(y) is not bool for k,x,y in rows):
        raise ValueError("Missing layout, observation or outcome")
    counts = Counter(k for k,_,_ in rows)
    best = Rule()
    best_key = (0, 0)
    for rule in CANDIDATES[1:]:
        flags = [(k,y) for k,x,y in rows if rule.predict(x)]
        if len({k for k,_ in flags}) < 2 or not all(y for _,y in flags):
            continue
        score = sum(Fraction(1,counts[k]) for k,_ in flags)
        rank = (score,-int(rule.minimum_rejected>0)-int(rule.edge!="any"))
        if rank > best_key:
            best = rule
            best_key = rank
    return best
