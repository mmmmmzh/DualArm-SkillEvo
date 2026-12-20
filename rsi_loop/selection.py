"""Conservative prediction eligibility and a fixed validation allocation rule.

This module never infers coverage from a code edit alone. Runtime evidence must
come from a qualified, isolated action-prefix probe; that probe is not implemented
by this scaffold. A prediction score changes scheduling, never promotion.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any


def assess_coverage(
    candidate: dict[str, Any],
    evidence: dict[str, Any] | None,
    backend_qualified: bool,
    *,
    allow_fixture: bool = False,
) -> dict[str, str]:
    """Return local_visible, deferred, or unknown for this exact candidate.

    ``backend_qualified`` is an integration-level switch, not an LLM judgement.
    Fixture evidence is accepted only by callers explicitly running a demo/test.
    Optional task/seed/context_id/backend_id fields bind the probe to the caller's
    current context. Empty or malformed evidence is never treated as coverage.
    """

    def result(state: str, reason: str) -> dict[str, str]:
        return {"state": state, "reason": reason}

    if backend_qualified is not True:
        return result("unknown", "Prediction backend has not been qualified; use ordinary validation.")
    if not isinstance(evidence, dict):
        return result("unknown", "No action-prefix probe evidence is available.")
    kind = evidence.get("kind")
    if kind not in {"runtime_probe", "fixture"}:
        return result("unknown", "Evidence has no supported provenance kind.")
    if kind == "fixture" and not allow_fixture:
        return result("unknown", "Fixture evidence cannot qualify a real prediction path.")
    digest = candidate.get("program_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return result("unknown", "Candidate has no valid SHA-256 identity.")
    if evidence.get("program_sha256") != digest:
        return result("unknown", "Probe evidence belongs to a different program version.")
    for field in ("task", "seed", "context_id", "backend_id"):
        if field in candidate and evidence.get(field) != candidate[field]:
            return result("unknown", f"Probe evidence does not match candidate {field}.")
    if evidence.get("action_semantics_verified") is not True:
        return result("unknown", "Action representation and timing are not verified.")
    if evidence.get("planner_isolated") is not True:
        return result("unknown", "Planning state isolation is not verified.")
    if evidence.get("effect_after_feedback") is True:
        return result("deferred", "The edit takes effect after a later observation or retry branch.")
    if evidence.get("effect_after_feedback") is not False:
        return result("unknown", "The edit's dependency on later feedback is unspecified.")
    if evidence.get("prefix_changed") is False:
        return result("deferred", "The current action prefix does not distinguish this edit.")
    if evidence.get("prefix_changed") is not True:
        return result("unknown", "No trustworthy action-prefix comparison is available.")
    required = evidence.get("required_event")
    events = evidence.get("events_within_horizon")
    if not isinstance(required, str) or not required or not isinstance(events, list):
        return result("unknown", "Required evaluation event or prediction horizon evidence is missing.")
    if not all(isinstance(event, str) for event in events):
        return result("unknown", "Prediction horizon event list is malformed.")
    if required not in events:
        return result("deferred", "Actions differ, but the required physical event is outside the prediction window.")
    if evidence.get("frame_visible") is not True:
        return result("unknown", "The required event is not confirmed visible in the chosen camera view.")
    return result("local_visible", "This local event is eligible for prediction scoring; full-patch success is unproven.")


def allocate(
    candidates: list[dict[str, Any]],
    coverage: dict[str, dict[str, Any]],
    scores: dict[str, float],
    budget: int,
    reserved_uncovered: int = 1,
) -> dict[str, Any]:
    """Allocate candidate screening trials, not baseline/regression trials.

    Only local_visible candidates can be ranked by prediction. If any member of
    that group has a missing/non-finite score, the whole group keeps input order;
    a missing score is never interpreted as low quality. Other candidates retain
    input order and receive the requested reserved slots when available. Empty
    groups return their unused slots. ``deferred`` means untested in this batch,
    not rejected or failed. Persist/rotate the pending queue outside this function.
    """
    for name, value in (("budget", budget), ("reserved_uncovered", reserved_uncovered)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    ids = [item.get("id") for item in candidates]
    if any(not isinstance(cid, str) or not cid.strip() for cid in ids):
        raise ValueError("Every candidate must have a non-empty string id")
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate ids must be unique")
    visible = [cid for cid in ids if coverage.get(cid, {}).get("state") == "local_visible"]
    uncovered = [cid for cid in ids if cid not in visible]

    def finite_score(cid: str) -> bool:
        value = scores.get(cid)
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)

    ranking_mode = "stable_input_order"
    if visible and all(finite_score(cid) for cid in visible):
        # Python's stable sort preserves input order for tied scores.
        visible = sorted(visible, key=lambda cid: scores[cid], reverse=True)
        ranking_mode = "prediction_score"
    limit = min(budget, len(ids))
    reserved = min(reserved_uncovered, len(uncovered), limit)
    chosen_visible = visible[: max(0, limit - reserved)]
    chosen_uncovered = uncovered[: limit - len(chosen_visible)]
    selected = chosen_visible + chosen_uncovered
    chosen_set = set(selected)
    return {
        "selected": selected,
        "deferred": [cid for cid in ids if cid not in chosen_set],
        "ranking_mode": ranking_mode,
        "reserved_uncovered_selected": min(reserved, len(chosen_uncovered)),
        "reason": (
            f"Selected {len(selected)} of {len(ids)} candidates; "
            f"reserved {reserved} slot(s) for candidates not covered by prediction. "
            "Deferred candidates remain untested, not failed. Baseline and regression costs are separate."
        ),
    }
