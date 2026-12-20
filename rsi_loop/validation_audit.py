"""Re-read real trial artifacts before a trusted research publication.

This adds consistency checks, not a security boundary against forged artifacts.
Initial-state pairing covers the bottle and its functional point only; it does
not establish equality of robot, camera, planner, or complete simulator state.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from .diagnostics import PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE, NECK_UP_MIN_Z
from .io_utils import file_hash
from .runner import AW0_REVISION, _read_environment_outcome, _read_reset_receipt


_HEX = re.compile(r"[a-f0-9]{64}\Z")
_PAIR_TOLERANCE = 1e-6
_OBSERVATION_TOLERANCE = 1e-9
_DUAL_ACTORS = {"bottle1": 13, "bottle2": 16}
_DUAL_TARGET_ATTRIBUTES = {"bottle1": "left_target_pose", "bottle2": "right_target_pose"}
_DUAL_MODEL_SOURCE = "pinned pick_dual_bottles.load_actors contract"
_DUAL_FORMULA = ("AND over bottle1,bottle2: abs(FP0.x-target.x)<0.1 and "
                 "abs(FP0.y-target.y)<0.1 and FP0.z>0.89")
_BIN_ACTORS = {"bottles1": (0, 1), "bottles2": (1, 2), "bottles3": (2, 3)}
_BIN_MODEL_SOURCE = "pinned put_bottles_dustbin.load_actors contract"
_BIN_FORMULA = ("AND over task.bottles[0:3]: abs(actor.p.x+0.45)<0.221 and "
                "abs(actor.p.y)<0.325 and 0.2<actor.p.z<0.7")
_BOUND_FIELDS = (
    "schema_version", "task", "seed", "program_sha256", "evidence_kind",
    "status", "success", "returncode", "artifact_dir", "upstream_revision",
    "scene_seed", "scene_seed_source", "scene_task_config", "backend_fingerprint",
    "sandbox_rc", "program_error", "environment_summary", "aggregate_summary",
    "scene_manifest", "command",
)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _json_object(text: str) -> dict:
    value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _records(path: Path) -> list[dict]:
    rows = [_json_object(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"Evidence log is empty: {path.name}")
    return rows


def _same(left, right) -> bool:
    return type(left) is type(right) and left == right


def _number(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid finite numeric {name}")
    return float(value)


def _vector(value, length: int, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"Invalid {name} vector")
    return [_number(item, name) for item in value]


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=_OBSERVATION_TOLERANCE)


def _state(row: dict) -> dict:
    pose = row.get("actor_pose")
    if not isinstance(pose, dict):
        raise ValueError("Missing actor pose")
    position = _vector(pose.get("p"), 3, "actor position")
    quaternion = _vector(pose.get("q_wxyz"), 4, "actor quaternion")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("Actor quaternion is not unit length")
    if not _close(_number(row.get("quaternion_norm"), "quaternion norm"), norm):
        raise ValueError("Recorded quaternion norm disagrees with actor pose")
    functional = _vector(row.get("functional_point0_pose"), 7, "functional point")
    xyz = _vector(row.get("functional_point0_xyz"), 3, "functional point xyz")
    if any(not _close(a, b) for a, b in zip(functional[:3], xyz)):
        raise ValueError("Functional point pose and xyz disagree")
    tag = row.get("qpose_tag")
    if type(tag) is not int or tag not in (0, 1):
        raise ValueError("Invalid qpose_tag")
    computed = ((tag == 0 and xyz[0] < -0.15) or
                (tag == 1 and xyz[0] > 0.15)) and xyz[2] > 0.9
    if not _same(row.get("computed_official_position_success"), computed):
        raise ValueError("Recorded official position calculation is inconsistent")
    if row.get("official_position_thresholds") != {"side_abs_x": 0.15, "min_z": 0.9}:
        raise ValueError("Official position thresholds changed")
    w, x, y, z = quaternion
    neck = [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x)]
    recorded_neck = _vector(row.get("neck_axis_world"), 3, "neck axis")
    if (any(not _close(a, b) for a, b in zip(recorded_neck, neck)) or
            not _close(_number(row.get("neck_z"), "neck z"), neck[2])):
        raise ValueError("Recorded neck direction disagrees with actor quaternion")
    if (_number(row.get("neck_up_min_z"), "neck diagnostic threshold") != NECK_UP_MIN_Z or
            not _same(row.get("neck_up_diagnostic"), neck[2] >= NECK_UP_MIN_Z)):
        raise ValueError("Recorded neck diagnostic is inconsistent")
    return {"actor_pose": {"p": position, "q_wxyz": quaternion}, "qpose_tag": tag,
            "functional_point0_pose": functional, "functional_point0_xyz": xyz,
            "computed_official_position_success": computed,
            "neck_axis_world": neck, "neck_z": neck[2],
            "neck_up_diagnostic": neck[2] >= NECK_UP_MIN_Z}


def _dual_actor_state(row: dict, name: str, target: list[float]) -> dict:
    if (not isinstance(row, dict) or row.get("actor_name") != name or
            row.get("model_name") != "001_bottle" or
            not _same(row.get("model_id"), _DUAL_ACTORS[name])):
        raise ValueError("Invalid named dual bottle/model contract: " + name)
    pose = row.get("actor_pose")
    if not isinstance(pose, dict):
        raise ValueError("Missing dual actor pose: " + name)
    position = _vector(pose.get("p"), 3, name + " position")
    quaternion = _vector(pose.get("q_wxyz"), 4, name + " quaternion")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3 or not _close(_number(row.get("quaternion_norm"), "quaternion norm"), norm):
        raise ValueError("Invalid dual bottle quaternion or recorded norm: " + name)
    functional = _vector(row.get("functional_point0_pose"), 7, name + " functional point")
    xyz = _vector(row.get("functional_point0_xyz"), 3, name + " functional point xyz")
    if any(not _close(a, b) for a, b in zip(functional[:3], xyz)):
        raise ValueError("Dual functional point pose and xyz disagree: " + name)
    errors = [abs(xyz[index] - target[index]) for index in (0, 1)]
    recorded_errors = _vector(row.get("abs_target_error_xy"), 2, name + " target error")
    if any(not _close(a, b) for a, b in zip(recorded_errors, errors)):
        raise ValueError("Dual target errors disagree with functional point: " + name)
    checks = {"x": errors[0] < 0.1, "y": errors[1] < 0.1, "z": xyz[2] > 0.89}
    recorded_checks = row.get("official_axis_checks")
    if (not isinstance(recorded_checks, dict) or set(recorded_checks) != set(checks) or
            any(not _same(recorded_checks[key], value) for key, value in checks.items()) or
            not _same(row.get("computed_official_position_success"), all(checks.values()))):
        raise ValueError("Dual official per-axis or actor conjunction is inconsistent: " + name)
    w, x, y, z = quaternion
    neck = [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)]
    recorded_neck = _vector(row.get("neck_axis_world"), 3, name + " neck axis")
    if (any(not _close(a, b) for a, b in zip(recorded_neck, neck)) or
            not _close(_number(row.get("neck_z"), "neck z"), neck[2]) or
            _number(row.get("neck_up_min_z"), "neck diagnostic threshold") != NECK_UP_MIN_Z or
            not _same(row.get("neck_up_diagnostic"), neck[2] >= NECK_UP_MIN_Z)):
        raise ValueError("Inconsistent auxiliary dual neck observation: " + name)
    return {"actor_name": name, "model_name": "001_bottle", "model_id": _DUAL_ACTORS[name],
            "actor_pose": {"p": position, "q_wxyz": quaternion},
            "functional_point0_pose": functional, "functional_point0_xyz": xyz,
            "abs_target_error_xy": errors, "official_axis_checks": checks,
            "computed_official_position_success": all(checks.values()),
            "neck_axis_world": neck, "neck_z": neck[2],
            "neck_up_diagnostic": neck[2] >= NECK_UP_MIN_Z}


def _dual_state(row: dict) -> dict:
    actors, targets = row.get("actors"), row.get("targets")
    if (not isinstance(actors, dict) or set(actors) != set(_DUAL_ACTORS) or
            not isinstance(targets, dict) or set(targets) != set(_DUAL_ACTORS)):
        raise ValueError("Dual observations need exactly the two named actors and targets")
    if (row.get("target_attributes") != _DUAL_TARGET_ATTRIBUTES or
            row.get("model_identity_source") != _DUAL_MODEL_SOURCE or
            row.get("official_position_thresholds") != {"xy_abs_error": 0.1, "min_z": 0.89} or
            row.get("official_position_formula") != _DUAL_FORMULA or "qpose_tag" in row):
        raise ValueError("Dual task target, model or official predicate contract changed")
    parsed_targets = {name: _vector(targets[name], 7, name + " target") for name in _DUAL_ACTORS}
    parsed_actors = {name: _dual_actor_state(actors[name], name, parsed_targets[name]) for name in _DUAL_ACTORS}
    computed = all(parsed_actors[name]["computed_official_position_success"] for name in _DUAL_ACTORS)
    if not _same(row.get("computed_official_position_success"), computed):
        raise ValueError("Dual official success must be the conjunction of both named bottles")
    return {"actors": parsed_actors, "targets": parsed_targets,
            "target_attributes": dict(_DUAL_TARGET_ATTRIBUTES), "model_identity_source": _DUAL_MODEL_SOURCE,
            "computed_official_position_success": computed}


def _bin_pose(row: dict, name: str) -> dict:
    pose = row.get("actor_pose")
    if not isinstance(pose, dict):
        raise ValueError("Missing bin-task actor pose: " + name)
    position = _vector(pose.get("p"), 3, name + " position")
    quaternion = _vector(pose.get("q_wxyz"), 4, name + " quaternion")
    norm = math.sqrt(sum(item * item for item in quaternion))
    if abs(norm - 1.0) > 1e-3 or not _close(_number(row.get("quaternion_norm"), "quaternion norm"), norm):
        raise ValueError("Invalid bin-task quaternion or recorded norm: " + name)
    return {"p": position, "q_wxyz": quaternion}


def _bin_state(row: dict) -> dict:
    actors = row.get("actors")
    if not isinstance(actors, dict) or set(actors) != set(_BIN_ACTORS):
        raise ValueError("Bin observations need the three ordered named bottle actors")
    if (row.get("model_identity_source") != _BIN_MODEL_SOURCE or
            row.get("official_target_xy") != [-0.45, 0.0] or
            row.get("official_position_thresholds") != {
                "x_abs_error": 0.221, "y_abs_error": 0.325, "min_z": 0.2, "max_z": 0.7} or
            row.get("official_position_formula") != _BIN_FORMULA or "qpose_tag" in row):
        raise ValueError("Bin official world-region or model contract changed")
    parsed = {}
    for name, (index, model_id) in _BIN_ACTORS.items():
        actor = actors[name]
        if (not isinstance(actor, dict) or actor.get("actor_name") != name or
                not _same(actor.get("actor_index"), index) or actor.get("model_name") != "114_bottle" or
                not _same(actor.get("model_id"), model_id)):
            raise ValueError("Invalid ordered bin bottle/model contract: " + name)
        pose = _bin_pose(actor, name)
        x, y, z = pose["p"]
        errors = [abs(x + 0.45), abs(y)]
        recorded_errors = _vector(actor.get("abs_target_error_xy"), 2, name + " region error")
        checks = {"x": errors[0] < 0.221, "y": errors[1] < 0.325, "z_min": z > 0.2, "z_max": z < 0.7}
        recorded_checks = actor.get("official_axis_checks")
        if (any(not _close(a, b) for a, b in zip(errors, recorded_errors)) or
                not isinstance(recorded_checks, dict) or set(recorded_checks) != set(checks) or
                any(not _same(recorded_checks[key], value) for key, value in checks.items()) or
                not _same(actor.get("computed_official_position_success"), all(checks.values()))):
            raise ValueError("Bin per-axis or actor conjunction is inconsistent: " + name)
        parsed[name] = {"actor_name": name, "actor_index": index, "model_name": "114_bottle", "model_id": model_id,
                        "actor_pose": pose, "abs_target_error_xy": errors, "official_axis_checks": checks,
                        "computed_official_position_success": all(checks.values())}
    dustbin = row.get("dustbin")
    if (not isinstance(dustbin, dict) or dustbin.get("actor_name") != "dustbin" or
            dustbin.get("model_name") != "011_dustbin" or not _same(dustbin.get("model_id"), 0) or
            dustbin.get("is_static") is not True):
        raise ValueError("Invalid pinned static dustbin contract")
    parsed_bin = {"actor_name": "dustbin", "model_name": "011_dustbin", "model_id": 0,
                  "is_static": True, "actor_pose": _bin_pose(dustbin, "dustbin")}
    computed = all(parsed[name]["computed_official_position_success"] for name in _BIN_ACTORS)
    if not _same(row.get("computed_official_position_success"), computed):
        raise ValueError("Bin official success must be the conjunction of all three bottles")
    return {"actors": parsed, "dustbin": parsed_bin, "official_target_xy": [-0.45, 0.0],
            "model_identity_source": _BIN_MODEL_SOURCE, "computed_official_position_success": computed}


def _physics_contract(task: str):
    if task == "adjust_bottle":
        return PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE, _state
    if task == "pick_dual_bottles":
        from .dual_diagnostics import PHYSICS_STATE_SCHEMA as schema, PHYSICS_STATE_SOURCE as source
        return schema, source, _dual_state
    if task == "put_bottles_dustbin":
        from .bin_diagnostics import PHYSICS_STATE_SCHEMA as schema, PHYSICS_STATE_SOURCE as source
        return schema, source, _bin_state
    raise ValueError("Unsupported task for physical audit")


def _dual_target_deltas(left: dict, right: dict, tolerance: float) -> dict:
    deltas = {}
    for name in _DUAL_ACTORS:
        deltas[name] = max(abs(a - b) for a, b in zip(left["targets"][name], right["targets"][name]))
        if deltas[name] > tolerance:
            raise ValueError("Named dual target changed: " + name)
    return deltas


def _identity(row: dict, trial: dict) -> None:
    for state_key, result_key in (("seed", "seed"), ("scene_seed", "scene_seed"),
                                  ("task_name", "task"), ("task_config", "scene_task_config")):
        if not _same(row.get(state_key), trial[result_key]):
            raise ValueError(f"Physical state identity disagrees: {state_key}")


def audit_real_trial(trial: dict) -> dict:
    """Reject incomplete/contradictory evidence; never infer success from stdout."""
    try:
        if not isinstance(trial, dict):
            raise ValueError("Trial must be an object")
        artifact = trial.get("artifact_dir")
        if not isinstance(artifact, str) or not Path(artifact).is_absolute():
            raise ValueError("Trial artifact_dir must be absolute")
        root = Path(artifact).resolve()
        saved = _json_object((root / "result.json").read_text(encoding="utf-8"))
        for field in _BOUND_FIELDS:
            if field not in trial or field not in saved or not _same(trial[field], saved[field]):
                raise ValueError(f"Trial and saved result disagree or omit: {field}")
        if (not _same(saved["schema_version"], 1) or saved["task"] not in (
                "adjust_bottle", "pick_dual_bottles", "put_bottles_dustbin") or
                saved["evidence_kind"] != "robotwin" or saved["status"] != "completed" or
                type(saved["success"]) is not bool or not _same(saved["returncode"], 0)):
            raise ValueError("Not a completed real supported RoboTwin trial")
        state_schema, state_source, parse_state = _physics_contract(saved["task"])
        seed, scene = saved["seed"], saved["scene_seed"]
        if type(seed) is not int or seed < 0 or type(scene) is not int or not seed <= scene < seed + 20:
            raise ValueError("Invalid requested/actual scene seed")
        if (saved["upstream_revision"] != AW0_REVISION or
                saved["scene_seed_source"] != "reset_receipt" or
                not isinstance(saved["scene_task_config"], str) or not saved["scene_task_config"]):
            raise ValueError("Missing or unsupported task/backend provenance")
        for field in ("program_sha256", "backend_fingerprint"):
            if not isinstance(saved[field], str) or _HEX.fullmatch(saved[field]) is None:
                raise ValueError(f"Invalid {field}")
        if type(saved["sandbox_rc"]) is not int or type(saved["program_error"]) is not bool:
            raise ValueError("Invalid program execution status")
        program = root / "input_program.py"
        if file_hash(program) != saved["program_sha256"]:
            raise ValueError("Input program hash changed")
        official = _read_environment_outcome(root / "upstream" / "oracle" / "replay", program, seed)
        # Parse the reset JSON strictly as well as invoking the runner's schema checks.
        _records(root / "scene_resets.jsonl")
        receipt = _read_reset_receipt(root, saved["task"], seed)
        for field, value in {**official, **receipt}.items():
            if field not in saved or not _same(value, saved[field]):
                raise ValueError(f"Re-read official evidence disagrees: {field}")
        rows = _records(root / "environment_state.jsonl")
        resets = []
        for index, row in enumerate(rows):
            if (row.get("schema") != state_schema or row.get("source") != state_source or
                    row.get("status") != "observed" or row.get("diagnostic_only") is not True or
                    row.get("event") not in ("reset_state", "outcome_state")):
                raise ValueError("Unrecognized or failed physical observation")
            if row["event"] == "reset_state":
                resets.append((index, row))
        if len(resets) != 1:
            raise ValueError("Expected exactly one physical reset_state")
        reset_index, reset = resets[0]
        final = rows[-1]
        if final["event"] != "outcome_state" or reset_index >= len(rows) - 1:
            raise ValueError("Missing final physical outcome after reset")
        _identity(reset, saved)
        _identity(final, saved)
        initial_state, final_state = parse_state(reset), parse_state(final)
        if saved["task"] == "pick_dual_bottles":
            _dual_target_deltas(initial_state, final_state, _OBSERVATION_TOLERANCE)
        if saved["task"] == "put_bottles_dustbin":
            _bin_dustbin_deltas(initial_state, final_state, _OBSERVATION_TOLERANCE)
        if (not _same(final.get("official_success"), saved["success"]) or
                not _same(final.get("official_position_agrees"), True) or
                final_state["computed_official_position_success"] != saved["success"]):
            raise ValueError("Physical final position and official task success disagree")
        scope = "Artifact consistency and bottle observations; neck is auxiliary, not a success condition"
        if saved["task"] == "pick_dual_bottles":
            scope = ("Artifact consistency and two named bottle observations; model labels are from the pinned task contract; "
                     "neck is auxiliary; no complete-state or stable-holding verification")
        if saved["task"] == "put_bottles_dustbin":
            scope = ("Artifact consistency and three ordered bottle centres in the official world region; labels/staticness "
                     "are from the pinned task contract; no complete-state, geometric-containment or stable-holding verification")
        return {"schema": "robotwin-rsi.validation-audit.v1", "accepted": True,
                **{field: saved[field] for field in (
                    "artifact_dir", "task", "seed", "scene_seed", "scene_task_config",
                    "backend_fingerprint", "upstream_revision", "program_sha256", "success",
                    "sandbox_rc", "program_error")},
                "reset_state": initial_state, "final_state": final_state,
                "scope": scope}
    except (OSError, UnicodeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"Real trial evidence unavailable or invalid: {error}") from error


def _quaternion_delta(left: list[float], right: list[float]) -> float:
    # q and -q encode the same rotation. Compare components at the stated tolerance.
    return min(max(abs(a - b) for a, b in zip(left, right)),
               max(abs(a + b) for a, b in zip(left, right)))


def audit_paired_trials(parent: dict, candidate: dict) -> dict:
    """Re-audit a pair and compare bottle initial state, not complete state."""
    first, second = audit_real_trial(parent), audit_real_trial(candidate)
    for field in ("task", "seed", "scene_seed", "scene_task_config", "backend_fingerprint", "upstream_revision"):
        if not _same(first[field], second[field]):
            raise ValueError(f"Paired trials disagree: {field}")
    if first["task"] == "pick_dual_bottles":
        return _audit_dual_pair(first, second)
    if first["task"] == "put_bottles_dustbin":
        return _audit_bin_pair(first, second)
    left, right = first["reset_state"], second["reset_state"]
    if left["qpose_tag"] != right["qpose_tag"]:
        raise ValueError("Paired initial bottle qpose_tag differs")
    position_delta = max(abs(a - b) for a, b in zip(left["actor_pose"]["p"], right["actor_pose"]["p"]))
    quaternion_delta = _quaternion_delta(left["actor_pose"]["q_wxyz"], right["actor_pose"]["q_wxyz"])
    point_delta = max(abs(a - b) for a, b in zip(left["functional_point0_xyz"], right["functional_point0_xyz"]))
    point_quaternion_delta = _quaternion_delta(left["functional_point0_pose"][3:], right["functional_point0_pose"][3:])
    if max(position_delta, quaternion_delta, point_delta, point_quaternion_delta) > _PAIR_TOLERANCE:
        raise ValueError("Paired initial bottle pose or functional point differs")
    return {"schema": "robotwin-rsi.paired-validation-audit.v1", "accepted": True,
            "parent": first, "candidate": second, "initial_bottle_state_matches": True,
            "initial_state_tolerance": _PAIR_TOLERANCE,
            "max_position_delta": position_delta, "max_quaternion_component_delta": quaternion_delta,
            "max_functional_point_delta": point_delta,
            "max_functional_quaternion_component_delta": point_quaternion_delta,
            "scope": "Bottle pose, functional point and qpose_tag only; not complete simulator initial-state equality"}


def _audit_dual_pair(first: dict, second: dict) -> dict:
    left, right = first["reset_state"], second["reset_state"]
    target_deltas = _dual_target_deltas(left, right, _PAIR_TOLERANCE)
    actor_deltas = {}
    for name in _DUAL_ACTORS:
        a, b = left["actors"][name], right["actors"][name]
        # Keep names and pinned asset identities attached; never sort poses to pair them.
        for field in ("actor_name", "model_name", "model_id"):
            if not _same(a[field], b[field]):
                raise ValueError("Paired initial named dual actor identity differs: " + name)
        deltas = {
            "max_position_delta": max(abs(x - y) for x, y in zip(a["actor_pose"]["p"], b["actor_pose"]["p"])),
            "max_quaternion_component_delta": _quaternion_delta(a["actor_pose"]["q_wxyz"], b["actor_pose"]["q_wxyz"]),
            "max_functional_point_delta": max(abs(x - y) for x, y in zip(a["functional_point0_xyz"], b["functional_point0_xyz"])),
            "max_functional_quaternion_component_delta": _quaternion_delta(a["functional_point0_pose"][3:], b["functional_point0_pose"][3:]),
        }
        if max(deltas.values()) > _PAIR_TOLERANCE:
            raise ValueError("Paired initial named dual bottle pose or functional point differs: " + name)
        actor_deltas[name] = deltas
    return {"schema": "robotwin-rsi.paired-validation-audit.v1", "accepted": True,
            "parent": first, "candidate": second, "initial_bottle_state_matches": True,
            "initial_state_tolerance": _PAIR_TOLERANCE, "actor_deltas": actor_deltas,
            "target_deltas": target_deltas,
            **{field: max(actor_deltas[name][field] for name in _DUAL_ACTORS)
               for field in actor_deltas["bottle1"]},
            "scope": "Two named bottle poses, functional points, pinned asset labels and targets only; "
                     "not complete simulator initial-state equality or stable-holding verification"}


def _pose_deltas(left: dict, right: dict) -> dict:
    return {"max_position_delta": max(abs(a - b) for a, b in zip(left["p"], right["p"])),
            "max_quaternion_component_delta": _quaternion_delta(left["q_wxyz"], right["q_wxyz"])}


def _bin_dustbin_deltas(left: dict, right: dict, tolerance: float) -> dict:
    deltas = _pose_deltas(left["dustbin"]["actor_pose"], right["dustbin"]["actor_pose"])
    if max(deltas.values()) > tolerance:
        raise ValueError("Pinned static dustbin pose changed")
    return deltas


def _audit_bin_pair(first: dict, second: dict) -> dict:
    left, right = first["reset_state"], second["reset_state"]
    dustbin_deltas = _bin_dustbin_deltas(left, right, _PAIR_TOLERANCE)
    actor_deltas = {}
    for name in _BIN_ACTORS:
        a, b = left["actors"][name], right["actors"][name]
        for field in ("actor_name", "actor_index", "model_name", "model_id"):
            if not _same(a[field], b[field]):
                raise ValueError("Paired ordered bin bottle identity differs: " + name)
        deltas = _pose_deltas(a["actor_pose"], b["actor_pose"])
        if max(deltas.values()) > _PAIR_TOLERANCE:
            raise ValueError("Paired ordered bin bottle pose differs: " + name)
        actor_deltas[name] = deltas
    return {"schema": "robotwin-rsi.paired-validation-audit.v1", "accepted": True,
            "parent": first, "candidate": second, "initial_bottle_state_matches": True,
            "initial_state_tolerance": _PAIR_TOLERANCE, "actor_deltas": actor_deltas,
            "dustbin_deltas": dustbin_deltas,
            **{field: max(actor_deltas[name][field] for name in _BIN_ACTORS)
               for field in actor_deltas["bottles1"]},
            "scope": "Three ordered named bottle poses and static dustbin pose with pinned labels only; "
                     "not complete simulator initial-state equality, geometric containment or stable-holding verification"}
