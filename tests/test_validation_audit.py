"""Complete saved-artifact fixtures; no simulator, API, or candidate execution."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from rsi_loop.diagnostics import PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE
from rsi_loop.bin_diagnostics import PHYSICS_STATE_SCHEMA as BIN_SCHEMA, PHYSICS_STATE_SOURCE as BIN_SOURCE
from rsi_loop.dual_diagnostics import PHYSICS_STATE_SCHEMA as DUAL_SCHEMA, PHYSICS_STATE_SOURCE as DUAL_SOURCE
from rsi_loop.runner import AW0_REVISION
from rsi_loop.runtime import SCENE_RECEIPT_SCHEMA, SCENE_RECEIPT_SOURCE
from rsi_loop.validation_audit import audit_real_trial, audit_paired_trials


def observation(event, success=False):
    point = [-0.2, -0.1, 1.0 if success else 0.8]
    row = {"schema": PHYSICS_STATE_SCHEMA, "source": PHYSICS_STATE_SOURCE,
           "event": event, "status": "observed", "diagnostic_only": True,
           "seed": 103, "scene_seed": 104, "task_name": "adjust_bottle", "task_config": "demo_clean",
           "actor_pose": {"p": [-0.1, -0.1, 0.8], "q_wxyz": [1.0, 0.0, 0.0, 0.0]},
           "quaternion_norm": 1.0, "functional_point0_pose": point + [1.0, 0.0, 0.0, 0.0],
           "functional_point0_xyz": point, "qpose_tag": 0,
           "computed_official_position_success": success,
           "official_position_thresholds": {"side_abs_x": 0.15, "min_z": 0.9},
           "neck_axis_world": [0.0, 1.0, 0.0], "neck_z": 0.0,
           "neck_up_min_z": 0.9, "neck_up_diagnostic": False}
    if event == "outcome_state":
        row.update(official_success=success, official_position_agrees=True)
    return row


def bin_observation(event, success=False, positions=None):
    if positions is None:
        positions = [[-0.45 + i * 0.01, 0.0, 0.4] for i in range(3)] if success else [
            [-0.1 + i * 0.1, i * 0.1, 0.8] for i in range(3)]
    actors = {}
    for index, position in enumerate(positions):
        name = f"bottles{index + 1}"
        x, y, z = position
        errors = [abs(x + 0.45), abs(y)]
        checks = {"x": errors[0] < 0.221, "y": errors[1] < 0.325, "z_min": z > 0.2, "z_max": z < 0.7}
        actors[name] = {"actor_name": name, "actor_index": index, "model_name": "114_bottle", "model_id": index + 1,
                        "actor_pose": {"p": list(position), "q_wxyz": [1.0, 0.0, 0.0, 0.0]}, "quaternion_norm": 1.0,
                        "abs_target_error_xy": errors, "official_axis_checks": checks,
                        "computed_official_position_success": all(checks.values())}
    computed = all(actor["computed_official_position_success"] for actor in actors.values())
    row = {"schema": BIN_SCHEMA, "source": BIN_SOURCE, "event": event, "status": "observed", "diagnostic_only": True,
           "seed": 103, "scene_seed": 104, "task_name": "put_bottles_dustbin", "task_config": "demo_clean",
           "actors": actors, "dustbin": {"actor_name": "dustbin", "model_name": "011_dustbin", "model_id": 0,
               "actor_pose": {"p": [-0.45, 0.0, 0.5], "q_wxyz": [1.0, 0.0, 0.0, 0.0]},
               "quaternion_norm": 1.0, "is_static": True},
           "model_identity_source": "pinned put_bottles_dustbin.load_actors contract",
           "official_target_xy": [-0.45, 0.0],
           "official_position_thresholds": {"x_abs_error": 0.221, "y_abs_error": 0.325, "min_z": 0.2, "max_z": 0.7},
           "official_position_formula": "AND over task.bottles[0:3]: abs(actor.p.x+0.45)<0.221 and abs(actor.p.y)<0.325 and 0.2<actor.p.z<0.7",
           "computed_official_position_success": computed}
    if event == "outcome_state":
        row.update(official_success=computed, official_position_agrees=True)
    return row


def dual_observation(event, success=False):
    targets = {"bottle1": [-0.2, -0.1, 1.0, 1.0, 0.0, 0.0, 0.0],
               "bottle2": [0.2, -0.1, 1.0, 1.0, 0.0, 0.0, 0.0]}
    actors = {}
    for name, model_id in (("bottle1", 13), ("bottle2", 16)):
        actor = observation(event, success)
        actor = {key: value for key, value in actor.items() if key in (
            "actor_pose", "quaternion_norm", "functional_point0_pose", "functional_point0_xyz",
            "computed_official_position_success", "neck_axis_world", "neck_z", "neck_up_min_z", "neck_up_diagnostic")}
        point = targets[name][:3]
        if not success:
            point[2] = 0.8
        actor.update(actor_name=name, model_name="001_bottle", model_id=model_id,
                     functional_point0_pose=point + [1.0, 0.0, 0.0, 0.0], functional_point0_xyz=point,
                     abs_target_error_xy=[0.0, 0.0], official_axis_checks={"x": True, "y": True, "z": success})
        actor["actor_pose"]["p"][0] = targets[name][0]
        actors[name] = actor
    row = {"schema": DUAL_SCHEMA, "source": DUAL_SOURCE, "event": event, "status": "observed", "diagnostic_only": True,
           "seed": 103, "scene_seed": 104, "task_name": "pick_dual_bottles", "task_config": "demo_clean",
           "actors": actors, "targets": targets,
           "target_attributes": {"bottle1": "left_target_pose", "bottle2": "right_target_pose"},
           "model_identity_source": "pinned pick_dual_bottles.load_actors contract",
           "official_position_thresholds": {"xy_abs_error": 0.1, "min_z": 0.89},
           "official_position_formula": "AND over bottle1,bottle2: abs(FP0.x-target.x)<0.1 and abs(FP0.y-target.y)<0.1 and FP0.z>0.89",
           "computed_official_position_success": success}
    if event == "outcome_state":
        row.update(official_success=success, official_position_agrees=True)
    return row


class ValidationAuditTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "runs" / "test-tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="validation-audit-", dir=base)
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_states(self, trial, rows):
        (Path(trial["artifact_dir"]) / "environment_state.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def save_result(self, trial):
        (Path(trial["artifact_dir"]) / "result.json").write_text(json.dumps(trial), encoding="utf-8")

    def fixture(self, name="parent", success=True, code="GRASP_MULTS = (2.0,)\n", task="adjust_bottle"):
        root = self.base / name
        root.mkdir()
        program = root / "input_program.py"
        program.write_text(code, encoding="utf-8")
        official = root / "upstream" / "oracle" / "replay"
        marker = official / "aaa_done_flag" / "aaa_done_flag.txt"
        marker.parent.mkdir(parents=True)
        marker.write_text("done", encoding="utf-8")
        (official / "oracle_code.py").write_text(code, encoding="utf-8")
        trial_dir = official / f"trial_103_sandboxrc_0_reward_1.000_taskcompleted_{int(success)}"
        trial_dir.mkdir()
        summary = trial_dir / "summary.txt"
        summary.write_text("Final environment response", encoding="utf-8")
        aggregate = official / "summaries.txt"
        aggregate.write_text("Model: oracle\nTotal number of trials: 1\n"
                             "Code generation success rate / Average reward / Task completed: \n"
                             f"1.000/1.000/{int(success)}\n", encoding="utf-8")
        receipt = {"schema": SCENE_RECEIPT_SCHEMA, "source": SCENE_RECEIPT_SOURCE,
                   "event": "reset_completed", "seed": 103, "scene_seed": 104,
                   "task_name": task, "task_config": "demo_clean"}
        manifest = root / "scene_resets.jsonl"
        manifest.write_text(json.dumps({**receipt, "seed": 0, "scene_seed": 0}) + "\n" +
                            json.dumps(receipt) + "\n", encoding="utf-8")
        trial = {"schema_version": 1, "task": task, "seed": 103,
                 "program_sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
                 "evidence_kind": "robotwin", "status": "completed", "success": success,
                 "returncode": 0, "artifact_dir": str(root), "upstream_revision": AW0_REVISION,
                 "scene_seed": 104, "scene_seed_source": "reset_receipt", "scene_task_config": "demo_clean",
                 "backend_fingerprint": "a" * 64, "sandbox_rc": 0, "program_error": False,
                 "environment_summary": str(summary), "aggregate_summary": str(aggregate),
                 "scene_manifest": str(manifest), "command": ["python", "replay_trial.py"]}
        self.save_result(trial)
        factory = {"adjust_bottle": observation, "put_bottles_dustbin": bin_observation,
                   "pick_dual_bottles": dual_observation}[task]
        self.write_states(trial, [factory("reset_state"), factory("outcome_state", success)])
        return trial

    def test_accepts_success_with_neck_diagnostic_false_and_workflow_phase(self):
        trial = self.fixture()
        trial["phase"] = "selection"
        audit = audit_real_trial(trial)
        self.assertTrue(audit["accepted"])
        self.assertTrue(audit["success"])
        self.assertFalse(audit["final_state"]["neck_up_diagnostic"])
        self.assertEqual(audit["reset_state"]["qpose_tag"], 0)

    def test_accepts_real_task_failure_without_turning_it_into_unknown(self):
        audit = audit_real_trial(self.fixture(success=False))
        self.assertFalse(audit["success"])
        self.assertFalse(audit["final_state"]["computed_official_position_success"])

    def test_saved_result_mismatch_missing_field_and_wrong_types_fail(self):
        trial = self.fixture()
        for field, value in (("success", False), ("seed", True), ("scene_seed", 103),
                             ("backend_fingerprint", "b" * 64), ("returncode", False)):
            with self.subTest(field=field):
                changed = {**trial, field: value}
                with self.assertRaises(ValueError):
                    audit_real_trial(changed)
        del trial["upstream_revision"]
        with self.assertRaises(ValueError):
            audit_real_trial(trial)

    def test_rejects_nonreal_incomplete_or_unpinned_saved_result(self):
        trial = self.fixture()
        for field, value in (("evidence_kind", "fixture"), ("status", "timeout"),
                             ("success", None), ("returncode", 1), ("upstream_revision", "bad"),
                             ("backend_fingerprint", ""), ("task", "other")):
            with self.subTest(field=field):
                changed = {**trial, field: value}
                self.save_result(changed)
                with self.assertRaises(ValueError):
                    audit_real_trial(changed)
        self.save_result(trial)

    def test_reopens_program_completion_marker_and_reset_receipt(self):
        trial = self.fixture()
        root = Path(trial["artifact_dir"])
        for path in (root / "input_program.py", root / "upstream/oracle/replay/aaa_done_flag/aaa_done_flag.txt",
                     root / "scene_resets.jsonl"):
            with self.subTest(path=path.name):
                content = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)
                path.write_bytes(content)
        (root / "input_program.py").write_text("changed = True\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            audit_real_trial(trial)

    def test_saved_metadata_cannot_override_contradictory_official_outcome(self):
        trial = self.fixture()
        aggregate = Path(trial["aggregate_summary"])
        aggregate.write_text(aggregate.read_text().replace("1.000/1.000/1", "1.000/1.000/0"))
        with self.assertRaises(ValueError):
            audit_real_trial(trial)

    def test_missing_empty_or_malformed_physics_logs_fail(self):
        trial = self.fixture()
        path = Path(trial["artifact_dir"]) / "environment_state.jsonl"
        path.unlink()
        with self.assertRaises(ValueError):
            audit_real_trial(trial)
        for content in ("", "{}\n", "not json", "[]\n", '{"event":"x","event":"outcome_state"}\n'):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_observer_error_duplicate_reset_or_missing_final_fails(self):
        trial = self.fixture()
        reset, final = observation("reset_state"), observation("outcome_state", True)
        cases = [[reset, reset, final], [reset], [final, reset],
                 [reset, {**final, "event": "diagnostic_error", "status": "error"}],
                 [reset, {**final, "source": "candidate"}], [reset, {**final, "diagnostic_only": False}]]
        for rows in cases:
            with self.subTest(rows=rows):
                self.write_states(trial, rows)
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_reset_and_final_identity_are_bound_to_official_receipt(self):
        trial = self.fixture()
        for index in (0, 1):
            for field, value in (("seed", 102), ("scene_seed", 105), ("task_name", "other"),
                                 ("task_config", "other"), ("seed", True)):
                with self.subTest(index=index, field=field):
                    rows = [observation("reset_state"), observation("outcome_state", True)]
                    rows[index][field] = value
                    self.write_states(trial, rows)
                    with self.assertRaises(ValueError):
                        audit_real_trial(trial)

    def test_recomputes_position_instead_of_trusting_success_fields(self):
        trial = self.fixture()
        for field, value in (("official_success", False), ("computed_official_position_success", False),
                             ("official_position_agrees", False), ("qpose_tag", 1)):
            with self.subTest(field=field):
                final = observation("outcome_state", True)
                final[field] = value
                self.write_states(trial, [observation("reset_state"), final])
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)
        final = observation("outcome_state", True)
        final["functional_point0_xyz"][2] = 0.9
        final["functional_point0_pose"][2] = 0.9
        self.write_states(trial, [observation("reset_state"), final])
        with self.assertRaises(ValueError):
            audit_real_trial(trial)

    def test_rejects_nonfinite_pose_and_inconsistent_neck_measurement(self):
        trial = self.fixture()
        for modify in (lambda row: row["actor_pose"]["p"].__setitem__(0, float("nan")),
                       lambda row: row["actor_pose"]["q_wxyz"].__setitem__(0, 2.0),
                       lambda row: row.__setitem__("neck_z", 1.0)):
            with self.subTest(modify=modify):
                final = observation("outcome_state", True)
                modify(final)
                self.write_states(trial, [observation("reset_state"), final])
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_pair_accepts_opposite_quaternion_sign_and_tiny_position_delta(self):
        parent, candidate = self.fixture(), self.fixture("candidate", code="GRASP_MULTS = (1.5,)\n")
        reset = observation("reset_state")
        reset["actor_pose"]["p"][0] += 0.5e-6
        reset["actor_pose"]["q_wxyz"] = [-1.0, 0.0, 0.0, 0.0]
        reset["functional_point0_pose"][3:] = [-1.0, 0.0, 0.0, 0.0]
        self.write_states(candidate, [reset, observation("outcome_state", True)])
        audit = audit_paired_trials(parent, candidate)
        self.assertTrue(audit["initial_bottle_state_matches"])
        self.assertIn("not complete", audit["scope"])

    def test_pair_rejects_mixed_backend_or_initial_bottle_pose(self):
        parent, candidate = self.fixture(), self.fixture("candidate")
        changed = {**candidate, "backend_fingerprint": "b" * 64}
        self.save_result(changed)
        with self.assertRaisesRegex(ValueError, "backend_fingerprint"):
            audit_paired_trials(parent, changed)
        self.save_result(candidate)
        for field in ("position", "quaternion", "tag", "functional"):
            with self.subTest(field=field):
                reset = observation("reset_state")
                if field == "position":
                    reset["actor_pose"]["p"][0] += 2e-6
                elif field == "quaternion":
                    angle = 0.01
                    reset["actor_pose"]["q_wxyz"] = [math.cos(angle), math.sin(angle), 0.0, 0.0]
                    reset["neck_axis_world"] = [0.0, math.cos(2 * angle), math.sin(2 * angle)]
                    reset["neck_z"] = math.sin(2 * angle)
                elif field == "tag":
                    reset["qpose_tag"] = 1
                else:
                    reset["functional_point0_pose"][1] += 2e-6
                    reset["functional_point0_xyz"][1] += 2e-6
                self.write_states(candidate, [reset, observation("outcome_state", True)])
                with self.assertRaisesRegex(ValueError, "Paired initial bottle"):
                    audit_paired_trials(parent, candidate)

    def test_bin_accepts_three_ordered_bottles_and_real_failure(self):
        for name, success in (("success", True), ("failure", False)):
            with self.subTest(success=success):
                audit = audit_real_trial(self.fixture(name, success=success, task="put_bottles_dustbin"))
                self.assertIs(audit["success"], success)
                self.assertEqual(list(audit["reset_state"]["actors"]), ["bottles1", "bottles2", "bottles3"])
                self.assertEqual(audit["final_state"]["actors"]["bottles3"]["model_id"], 3)
                self.assertIn("no complete-state", audit["scope"])
                self.assertNotIn("functional_point0_xyz", audit["final_state"]["actors"]["bottles1"])

    def test_bin_requires_every_axis_and_every_bottle_at_strict_boundaries(self):
        trial = self.fixture(success=False, task="put_bottles_dustbin")
        for position in ([-0.45 + 0.221, 0.0, 0.4], [-0.45, 0.325, 0.4],
                         [-0.45, 0.0, 0.2], [-0.45, 0.0, 0.7]):
            with self.subTest(position=position):
                final = bin_observation("outcome_state", positions=[[-0.45, 0.0, 0.4], [-0.45, 0.0, 0.4], position])
                self.write_states(trial, [bin_observation("reset_state"), final])
                self.assertFalse(audit_real_trial(trial)["success"])
                final["computed_official_position_success"] = True
                self.write_states(trial, [bin_observation("reset_state"), final])
                with self.assertRaisesRegex(ValueError, "conjunction"):
                    audit_real_trial(trial)

    def test_bin_rejects_missing_swapped_or_wrong_declared_actor_identity(self):
        trial = self.fixture(task="put_bottles_dustbin")
        for change in ("missing", "actor_name", "actor_index", "model_id", "model_name"):
            with self.subTest(change=change):
                final = bin_observation("outcome_state", True)
                if change == "missing":
                    del final["actors"]["bottles2"]
                else:
                    value = {"actor_name": "bottles2", "actor_index": True, "model_id": 3,
                             "model_name": "001_bottle"}[change]
                    final["actors"]["bottles1"][change] = value
                self.write_states(trial, [bin_observation("reset_state"), final])
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_bin_world_target_threshold_or_actor_math_cannot_be_replaced(self):
        trial = self.fixture(task="put_bottles_dustbin")
        for change in ("target", "threshold", "axis", "error", "pose", "schema"):
            with self.subTest(change=change):
                final = bin_observation("outcome_state", True)
                if change == "target":
                    final["official_target_xy"][0] = final["dustbin"]["actor_pose"]["p"][0] + 0.1
                elif change == "threshold":
                    final["official_position_thresholds"]["max_z"] = 1.0
                elif change == "axis":
                    final["actors"]["bottles2"]["official_axis_checks"]["z_min"] = 1
                elif change == "error":
                    final["actors"]["bottles2"]["abs_target_error_xy"][0] = 0.1
                elif change == "pose":
                    final["actors"]["bottles2"]["actor_pose"]["p"][2] = float("nan")
                else:
                    final["schema"] = PHYSICS_STATE_SCHEMA
                self.write_states(trial, [bin_observation("reset_state"), final])
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_bin_static_dustbin_must_exist_and_not_move_during_trial(self):
        trial = self.fixture(task="put_bottles_dustbin")
        for change in ("missing", "dynamic", "moved", "model_id"):
            with self.subTest(change=change):
                final = bin_observation("outcome_state", True)
                if change == "missing":
                    del final["dustbin"]
                elif change == "dynamic":
                    final["dustbin"]["is_static"] = False
                elif change == "moved":
                    final["dustbin"]["actor_pose"]["p"][0] += 2e-6
                else:
                    final["dustbin"]["model_id"] = False
                self.write_states(trial, [bin_observation("reset_state"), final])
                with self.assertRaises(ValueError):
                    audit_real_trial(trial)

    def test_bin_pair_supports_quaternion_double_cover_and_checks_dustbin(self):
        parent = self.fixture(task="put_bottles_dustbin")
        candidate = self.fixture("candidate", task="put_bottles_dustbin", code="GRASP_MULTS = (1.5,)\n")
        rows = [bin_observation("reset_state"), bin_observation("outcome_state", True)]
        rows[0]["actors"]["bottles1"]["actor_pose"]["q_wxyz"] = [-1.0, 0.0, 0.0, 0.0]
        rows[0]["actors"]["bottles1"]["actor_pose"]["p"][2] += 0.5e-6
        for row in rows:
            row["dustbin"]["actor_pose"]["q_wxyz"] = [-1.0, 0.0, 0.0, 0.0]
        self.write_states(candidate, rows)
        audit = audit_paired_trials(parent, candidate)
        self.assertTrue(audit["initial_bottle_state_matches"])
        self.assertEqual(set(audit["actor_deltas"]), {"bottles1", "bottles2", "bottles3"})
        self.assertIn("stable-holding", audit["scope"])
        for row in rows:
            row["dustbin"]["actor_pose"]["p"][1] += 2e-6
        self.write_states(candidate, rows)
        self.assertTrue(audit_real_trial(candidate)["accepted"])
        with self.assertRaisesRegex(ValueError, "dustbin pose changed"):
            audit_paired_trials(parent, candidate)

    def test_bin_pair_never_sorts_actor_poses_to_hide_identity_swap(self):
        parent = self.fixture(task="put_bottles_dustbin")
        candidate = self.fixture("candidate", task="put_bottles_dustbin")
        initial = bin_observation("reset_state")
        positions = [initial["actors"][name]["actor_pose"]["p"] for name in ("bottles2", "bottles1", "bottles3")]
        self.write_states(candidate, [bin_observation("reset_state", positions=positions), bin_observation("outcome_state", True)])
        self.assertTrue(audit_real_trial(candidate)["accepted"])
        with self.assertRaisesRegex(ValueError, "ordered bin bottle pose differs"):
            audit_paired_trials(parent, candidate)

    def test_dual_explicit_branch_keeps_neck_auxiliary_and_named_identity(self):
        parent = self.fixture(task="pick_dual_bottles")
        candidate = self.fixture("candidate", task="pick_dual_bottles")
        audit = audit_paired_trials(parent, candidate)
        self.assertTrue(audit["accepted"])
        self.assertFalse(audit["parent"]["final_state"]["actors"]["bottle1"]["neck_up_diagnostic"])
        self.assertEqual(audit["parent"]["reset_state"]["actors"]["bottle2"]["model_id"], 16)
        self.assertNotIn("qpose_tag", audit["parent"]["reset_state"])

    def test_dual_rejects_or_instead_of_and_and_changed_target(self):
        trial = self.fixture(task="pick_dual_bottles")
        final = dual_observation("outcome_state", True)
        final["actors"]["bottle2"]["functional_point0_xyz"][2] = 0.89
        final["actors"]["bottle2"]["functional_point0_pose"][2] = 0.89
        final["actors"]["bottle2"]["official_axis_checks"]["z"] = False
        final["actors"]["bottle2"]["computed_official_position_success"] = False
        self.write_states(trial, [dual_observation("reset_state"), final])
        with self.assertRaisesRegex(ValueError, "conjunction"):
            audit_real_trial(trial)
        final = dual_observation("outcome_state", True)
        final["targets"]["bottle1"][2] += 2e-6
        self.write_states(trial, [dual_observation("reset_state"), final])
        with self.assertRaisesRegex(ValueError, "target changed"):
            audit_real_trial(trial)


if __name__ == "__main__":
    unittest.main()
