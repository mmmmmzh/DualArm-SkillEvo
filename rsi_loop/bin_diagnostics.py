"""Observation-only sidecar for pinned put_bottles_dustbin.

The official predicate uses the three bottle actor origins in fixed world-space
bounds. Neither functional points nor the observed dustbin pose substitutes for
those bounds. Model labels/static status come from the pinned load_actors
contract. Existing reset/completion calls are observed without new queries.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from types import MethodType

from .diagnostics import _identity, _vector


PHYSICS_STATE_SCHEMA = "robotwin-rsi.bin-physics-state.v1"
PHYSICS_STATE_SOURCE = "rsi_loop.bin_diagnostics.make_robotwin_task"
ACTOR_MODEL_IDS = {"bottles1": 1, "bottles2": 2, "bottles3": 3}
OFFICIAL_TARGET_XY = [-0.45, 0.0]
OFFICIAL_POSITION_THRESHOLDS = {
    "x_abs_error": 0.221, "y_abs_error": 0.325, "min_z": 0.2, "max_z": 0.7,
}
OFFICIAL_POSITION_FORMULA = (
    "AND over task.bottles[0:3]: abs(actor.p.x+0.45)<0.221 and "
    "abs(actor.p.y)<0.325 and 0.2<actor.p.z<0.7"
)
_NO_OFFICIAL_RESULT = object()


def _pose(actor, name: str) -> dict:
    pose = actor.get_pose()
    position = _vector(pose.p, 3, name + " position")
    quaternion = _vector(pose.q, 4, name + " quaternion WXYZ")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(name + " quaternion is not unit length")
    return {"actor_pose": {"p": position, "q_wxyz": quaternion}, "quaternion_norm": norm}


def _physics_state(environment) -> dict:
    if environment.task_name != "put_bottles_dustbin":
        raise ValueError("Bin physics diagnostics support only put_bottles_dustbin")
    task = environment.task
    bottles, model_ids = list(task.bottles), list(task.bottle_id)
    if (type(task.bottle_num) is not int or task.bottle_num != 3 or len(bottles) != 3
            or model_ids != [1, 2, 3] or any(type(value) is not int for value in model_ids)):
        raise ValueError("Expected three ordered bottle actors with model IDs 1,2,3")
    if len({id(actor) for actor in bottles}) != 3 or any(task.dustbin is actor for actor in bottles):
        raise ValueError("Bottle actors and the dustbin must be distinct")
    actors = {}
    for index, (name, model_id) in enumerate(ACTOR_MODEL_IDS.items()):
        state = _pose(bottles[index], name)
        x, y, z = state["actor_pose"]["p"]
        errors = [abs(x - (-0.45)), abs(y - 0.0)]
        checks = {"x": errors[0] < 0.221, "y": errors[1] < 0.325,
                  "z_min": z > 0.2, "z_max": z < 0.7}
        actors[name] = {"actor_name": name, "actor_index": index, "model_name": "114_bottle",
                        "model_id": model_id, **state, "abs_target_error_xy": errors,
                        "official_axis_checks": checks,
                        "computed_official_position_success": all(checks.values())}
    dustbin = {"actor_name": "dustbin", "model_name": "011_dustbin", "model_id": 0,
               "is_static": True, **_pose(task.dustbin, "dustbin")}
    return {"actors": actors, "dustbin": dustbin,
            "model_identity_source": "pinned put_bottles_dustbin.load_actors contract",
            "official_target_xy": list(OFFICIAL_TARGET_XY),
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
            print("[rsi_bin_diagnostics] " + json.dumps(failure, ensure_ascii=True),
                  file=sys.stderr, flush=True)
        except Exception:
            pass


def make_robotwin_task(**kwargs):
    """Observe later resets/completion results; do not repeat constructor reset."""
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
