"""Observation-only sidecar for the pinned pick_dual_bottles task.

Actor/model labels come from the pinned task's load_actors contract. The official
verdict is observed from an existing task_completed call, never queried again.
Neck orientation is auxiliary and never contributes to the official predicate.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from types import MethodType

from .diagnostics import _identity, _vector, NECK_UP_MIN_Z


PHYSICS_STATE_SCHEMA = "robotwin-rsi.dual-physics-state.v1"
PHYSICS_STATE_SOURCE = "rsi_loop.dual_diagnostics.make_robotwin_task"
ACTOR_MODEL_IDS = {"bottle1": 13, "bottle2": 16}
TARGET_ATTRIBUTES = {"bottle1": "left_target_pose", "bottle2": "right_target_pose"}
OFFICIAL_POSITION_THRESHOLDS = {"xy_abs_error": 0.1, "min_z": 0.89}
OFFICIAL_POSITION_FORMULA = (
    "AND over bottle1,bottle2: abs(FP0.x-target.x)<0.1 and "
    "abs(FP0.y-target.y)<0.1 and FP0.z>0.89"
)
_NO_OFFICIAL_RESULT = object()


def _actor_state(actor, name: str, target: list[float]) -> dict:
    pose = actor.get_pose()
    position = _vector(pose.p, 3, name + " position")
    quaternion = _vector(pose.q, 4, name + " quaternion WXYZ")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(name + " quaternion is not unit length")
    functional = _vector(actor.get_functional_point(0), 7, name + " functional point 0 pose")
    xyz = functional[:3]
    errors = [abs(xyz[index] - target[index]) for index in (0, 1)]
    checks = {"x": errors[0] < 0.1, "y": errors[1] < 0.1, "z": xyz[2] > 0.89}
    w, x, y, z = quaternion
    neck = [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x)]
    return {"actor_name": name, "model_name": "001_bottle", "model_id": ACTOR_MODEL_IDS[name],
            "actor_pose": {"p": position, "q_wxyz": quaternion}, "quaternion_norm": norm,
            "functional_point0_pose": functional, "functional_point0_xyz": xyz,
            "abs_target_error_xy": errors, "official_axis_checks": checks,
            "computed_official_position_success": all(checks.values()),
            "neck_axis_world": neck, "neck_z": neck[2], "neck_up_min_z": NECK_UP_MIN_Z,
            "neck_up_diagnostic": neck[2] >= NECK_UP_MIN_Z}


def _physics_state(environment) -> dict:
    if environment.task_name != "pick_dual_bottles":
        raise ValueError("Dual physics diagnostics support only pick_dual_bottles")
    task = environment.task
    if task.bottle1 is task.bottle2:
        raise ValueError("The two named bottle actors must be distinct")
    targets = {name: _vector(getattr(task, attribute), 7, attribute)
               for name, attribute in TARGET_ATTRIBUTES.items()}
    actors = {name: _actor_state(getattr(task, name), name, targets[name])
              for name in ACTOR_MODEL_IDS}
    return {"actors": actors, "targets": targets,
            "target_attributes": dict(TARGET_ATTRIBUTES),
            "model_identity_source": "pinned pick_dual_bottles.load_actors contract",
            "official_position_thresholds": dict(OFFICIAL_POSITION_THRESHOLDS),
            "official_position_formula": OFFICIAL_POSITION_FORMULA,
            "computed_official_position_success": all(
                actor["computed_official_position_success"] for actor in actors.values())}


def _observe(log_path: Path, environment, event: str, official=_NO_OFFICIAL_RESULT) -> None:
    record = {"schema": PHYSICS_STATE_SCHEMA, "source": PHYSICS_STATE_SOURCE,
              "event": event, "status": "observed", "diagnostic_only": True}
    if type(official) is bool:
        record["official_success"] = official
    try:
        record.update(_identity(environment))
        if official is not _NO_OFFICIAL_RESULT and type(official) is not bool:
            raise TypeError("Official task_completed result is not a Python bool")
        record.update(_physics_state(environment))
        if official is not _NO_OFFICIAL_RESULT:
            record["official_position_agrees"] = official == record["computed_official_position_success"]
    except Exception as error:
        record.update(event="diagnostic_error", for_event=event, status="error",
                      error_type=type(error).__name__, error=str(error))
    try:
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except Exception as error:
        failure = {"schema": PHYSICS_STATE_SCHEMA, "source": PHYSICS_STATE_SOURCE,
                   "event": "diagnostic_error", "for_event": event, "status": "error",
                   "error_type": type(error).__name__, "error": str(error), "log_write_failed": True}
        try:
            print("[rsi_dual_diagnostics] " + json.dumps(failure, ensure_ascii=True),
                  file=sys.stderr, flush=True)
        except Exception:
            pass


def make_robotwin_task(**kwargs):
    """Wrap the existing factory without extra reset, step or completion calls.

    The constructor reset precedes wrapping and is deliberately not recreated.
    New sidecar ownership is claimed before expensive simulator construction.
    """
    configured = os.environ.get("RSI_STATE_LOG", "")
    if not configured or not Path(configured).is_absolute():
        raise ValueError("RSI_STATE_LOG must be an explicit absolute new path")
    log_path = Path(configured)
    with log_path.open("x", encoding="utf-8"):
        pass
    from .runtime import make_robotwin_task as make_recorded_task

    environment = make_recorded_task(**kwargs)
    original_reset, original_completed = environment.reset, environment.task_completed

    def reset_with_state(self, *args, **options):
        result = original_reset(*args, **options)
        _observe(log_path, self, "reset_state")
        return result

    def completed_with_state(self, *args, **options):
        result = original_completed(*args, **options)
        _observe(log_path, self, "outcome_state", result)
        return result

    environment.reset = MethodType(reset_with_state, environment)
    environment.task_completed = MethodType(completed_with_state, environment)
    return environment
