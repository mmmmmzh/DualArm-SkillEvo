"""Read-only physics observations around the pinned RoboTwin task methods.

This auxiliary log never supplies or changes task reward. Importing the module
loads only the standard library; simulator imports remain inside the factory.
It is provenance for trusted research code, not an anti-tampering boundary.
"""
from __future__ import annotations

import json
import math
import operator
import os
from pathlib import Path
import sys
from types import MethodType


PHYSICS_STATE_SCHEMA = "robotwin-rsi.physics-state.v1"
PHYSICS_STATE_SOURCE = "rsi_loop.diagnostics.make_robotwin_task"
NECK_UP_MIN_Z = 0.9  # Auxiliary diagnostic convention, not the official reward.
_NO_OFFICIAL_RESULT = object()


def _vector(value, length: int, name: str) -> list[float]:
    values = list(value)
    if len(values) != length:
        raise ValueError(f"{name} must contain {length} values")
    if any(isinstance(item, (str, bytes, bool)) for item in values):
        raise TypeError(f"{name} must contain numeric values")
    result = [float(item) for item in values]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} contains non-finite values")
    return result


def _identity(environment) -> dict:
    seed, scene_seed = environment._reset_seed, environment._scene_seed
    if type(seed) is not int or seed < 0 or type(scene_seed) is not int or not seed <= scene_seed < seed + 20:
        raise ValueError("Invalid requested/actual scene identity")
    name, config = environment.task_name, environment.task_config
    if not isinstance(name, str) or not name or not isinstance(config, str) or not config:
        raise ValueError("Invalid task identity")
    return {"seed": seed, "scene_seed": scene_seed, "task_name": name, "task_config": config}


def _physics_state(environment) -> dict:
    if environment.task_name != "adjust_bottle":
        raise ValueError("Physics diagnostics currently support only adjust_bottle")
    task = environment.task
    actor = task.bottle
    pose = actor.get_pose()
    position = _vector(pose.p, 3, "actor position")
    quaternion = _vector(pose.q, 4, "actor quaternion WXYZ")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("Actor quaternion is not unit length")
    # The pinned Actor.get_functional_point default is a seven-value pose,
    # not an xyz vector: actor_utils.py returns xyz + WXYZ for ret='list'.
    functional = _vector(actor.get_functional_point(0), 7, "functional point 0 pose")
    if isinstance(task.qpose_tag, bool):
        raise TypeError("qpose_tag must be integer 0 or 1")
    tag = operator.index(task.qpose_tag)
    if tag not in (0, 1):
        raise ValueError("qpose_tag must be 0 or 1")
    xyz = functional[:3]
    position_success = ((tag == 0 and xyz[0] < -0.15) or
                        (tag == 1 and xyz[0] > 0.15)) and xyz[2] > 0.9
    w, x, y, z = quaternion
    # Rotation matrix second column: the bottle's local +Y neck direction.
    # Preserve raw values; do not normalize or clip a suspicious observation.
    neck = [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x)]
    return {"actor_pose": {"p": position, "q_wxyz": quaternion},
            "quaternion_norm": norm, "functional_point0_pose": functional,
            "functional_point0_xyz": xyz, "qpose_tag": tag,
            "computed_official_position_success": position_success,
            "official_position_thresholds": {"side_abs_x": 0.15, "min_z": 0.9},
            "neck_axis_world": neck, "neck_z": neck[2],
            "neck_up_min_z": NECK_UP_MIN_Z,
            "neck_up_diagnostic": neck[2] >= NECK_UP_MIN_Z}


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
        # A full/unwritable diagnostic destination must not change simulation
        # results. Missing sidecar evidence must be treated as unknown by users.
        failure = {"schema": PHYSICS_STATE_SCHEMA, "source": PHYSICS_STATE_SOURCE,
                   "event": "diagnostic_error", "for_event": event, "status": "error",
                   "error_type": type(error).__name__, "error": str(error), "log_write_failed": True}
        try:
            print("[rsi_diagnostics] " + json.dumps(failure, ensure_ascii=True), file=sys.stderr, flush=True)
        except Exception:
            pass


def make_robotwin_task(**kwargs):
    """Wrap existing reset/completion methods without extra simulation calls.

    Claim the new absolute sidecar before expensive simulator construction, then
    instantiate via the existing scene-receipt factory. Its initial constructor
    reset has already happened when it returns; only subsequent resets are wrapped.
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
