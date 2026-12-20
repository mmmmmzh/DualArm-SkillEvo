"""Selective lookup of the already logged pose at the first BINNED check.

The request can only see the controller's one-bit report. No new observation
or physical intervention is simulated. The objective is terminal error, not
recognition of current location alone. Each layout gets equal calibration mass.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Iterable


def in_range(xyz):
    if not isinstance(xyz,(list,tuple)) or len(xyz)!=3 or not all(
            type(x) in (int,float) and math.isfinite(x) for x in xyz):
        raise ValueError("Expected three finite pose coordinates")
    x,y,z = xyz
    return abs(x+0.45)<0.221 and abs(y)<0.325 and 0.20<z<0.70


@dataclass(frozen=True)
class Lookup:
    on_positive: bool=False
    on_negative: bool=False

    def __post_init__(self):
        if any(type(x) is not bool for x in (self.on_positive,self.on_negative)):
            raise TypeError("Invalid lookup policy")

    def needs_pose(self,reported: bool):
        if type(reported) is not bool:
            raise TypeError("Expected BINNED Boolean")
        return self.on_positive if reported else self.on_negative

    def forecast(self,reported: bool, read_pose: Callable):
        """Return predicted final failure, plus whether the log was queried."""
        requested=self.needs_pose(reported)
        return (not in_range(read_pose()) if requested else not reported),requested


@dataclass(frozen=True)
class Feedback:
    layout:str
    reported:bool
    geometry:bool
    success:bool

    def __post_init__(self):
        if not self.layout or any(type(x) is not bool for x in (self.reported,self.geometry,self.success)):
            raise ValueError("Incomplete feedback")


def fit(history: Iterable[Feedback]):
    history=tuple(history)
    sizes=Counter(e.layout for e in history)
    policy=[]
    evidence=[]
    for flag in (True,False):
        benefits=set()
        harm=set()
        gain=Fraction(0)
        for row in history:
            if row.reported!=flag or row.geometry==row.reported:
                continue
            correct=row.geometry==row.success
            (benefits if correct else harm).add(row.layout)
            gain+=Fraction(1 if correct else -1,sizes[row.layout])
        # A single layout cannot activate a query rule. A tie preserves baseline.
        activate=len(benefits)>=2 and gain>0
        policy.append(activate)
        evidence.append(dict(reported=flag,corrected_layouts=sorted(benefits),new_error_layouts=sorted(harm),
                             summed_layout_gain=str(gain),activated=activate))
    return Lookup(*policy),evidence
