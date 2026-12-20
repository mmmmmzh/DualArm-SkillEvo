"""Named dual-bottle physics contracts; fake actors only, no simulator imports."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_loop.dual_diagnostics import (
    make_robotwin_task, PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE,
    OFFICIAL_POSITION_THRESHOLDS, OFFICIAL_POSITION_FORMULA,
)


class FakeActor:
    def __init__(self, x):
        self.position = [x, 0.2, 0.5]  # Actor origin does not satisfy the FP0 goal.
        self.quaternion = [1.0, 0.0, 0.0, 0.0]
        self.functional = [x, -0.105, 1.0, 1.0, 0.0, 0.0, 0.0]
        self.pose_calls, self.point_calls = 0, []
        self.error = None

    def get_pose(self):
        self.pose_calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(p=self.position, q=self.quaternion)

    def get_functional_point(self, index):
        self.point_calls.append(index)
        return self.functional


class FakeEnvironment:
    def __init__(self):
        self._reset_seed, self._scene_seed = 0, 0
        self.task_name, self.task_config = "pick_dual_bottles", "demo_clean"
        self.task = SimpleNamespace(bottle1=FakeActor(-0.06), bottle2=FakeActor(0.06),
            left_target_pose=[-0.06, -0.105, 1.0, 0.0, 1.0, 0.0, 0.0],
            right_target_pose=[0.06, -0.105, 1.0, 0.0, 1.0, 0.0, 0.0])
        self.reset_result = (object(), object())
        self.reset_calls, self.completed_calls = [], []
        self.completion = True
        self.reset_error = self.completed_error = None

    def reset(self, *, seed=None, options=None):
        self.reset_calls.append((seed, options))
        if self.reset_error:
            raise self.reset_error
        self._reset_seed = 0 if seed is None else seed
        self._scene_seed = self._reset_seed + 1
        return self.reset_result

    def task_completed(self, *args, **kwargs):
        self.completed_calls.append((args, kwargs))
        if self.completed_error:
            raise self.completed_error
        return self.completion

    def step(self, *args, **kwargs):
        raise AssertionError("An observation wrapper must not step the simulator")


class DualDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "runs/test-tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="dual-observer-", dir=base)
        self.path = Path(self.temp.name) / "states.jsonl"
        self.fake = FakeEnvironment()
        self.environment_patch = patch.dict(os.environ, {"RSI_STATE_LOG": str(self.path)})
        self.environment_patch.start()
        self.factory_patch = patch("rsi_loop.runtime.make_robotwin_task", return_value=self.fake)
        self.factory = self.factory_patch.start()

    def tearDown(self):
        self.factory_patch.stop()
        self.environment_patch.stop()
        self.temp.cleanup()

    def records(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def wrapped(self):
        return make_robotwin_task(task_name="pick_dual_bottles", privileged=True)

    def test_factory_adds_no_reset_completion_step_or_constructor_observation(self):
        environment = self.wrapped()
        self.assertIs(environment, self.fake)
        self.factory.assert_called_once_with(task_name="pick_dual_bottles", privileged=True)
        self.assertEqual(environment.reset_calls, [])
        self.assertEqual(environment.completed_calls, [])
        self.assertEqual(self.records(), [])
        self.assertEqual(environment.task.bottle1.pose_calls, 0)
        self.assertEqual(environment.task.bottle2.pose_calls, 0)

    def test_reset_preserves_identity_return_options_and_named_actor_state(self):
        environment = self.wrapped()
        options = {"sentinel": object()}
        self.assertIs(environment.reset(seed=111, options=options), environment.reset_result)
        self.assertEqual(environment.reset_calls, [(111, options)])
        row, = self.records()
        self.assertEqual(row["schema"], PHYSICS_STATE_SCHEMA)
        self.assertEqual(row["source"], PHYSICS_STATE_SOURCE)
        self.assertEqual((row["event"], row["seed"], row["scene_seed"]), ("reset_state", 111, 112))
        self.assertEqual(set(row["actors"]), {"bottle1", "bottle2"})
        for name, model, attribute in (("bottle1", 13, "left_target_pose"),
                                       ("bottle2", 16, "right_target_pose")):
            actor, saved = getattr(environment.task, name), row["actors"][name]
            self.assertEqual(saved["actor_name"], name)
            self.assertEqual(saved["model_name"], "001_bottle")
            self.assertEqual(saved["model_id"], model)
            self.assertEqual(saved["actor_pose"]["p"], actor.position)
            self.assertEqual(saved["functional_point0_pose"], actor.functional)
            self.assertEqual(row["targets"][name], getattr(environment.task, attribute))
            self.assertEqual(row["target_attributes"][name], attribute)
            self.assertEqual(actor.point_calls, [0])
            self.assertEqual(actor.pose_calls, 1)
        self.assertNotIn("qpose_tag", row)
        self.assertNotIn("official_success", row)
        environment.task.bottle1.position[0] = 99
        self.assertEqual(self.records()[0]["actors"]["bottle1"]["actor_pose"]["p"][0], -0.06)

    def test_official_formula_uses_both_functional_points_not_origin_or_neck(self):
        environment = self.wrapped()
        self.assertIs(environment.task_completed(), True)
        row, = self.records()
        self.assertIs(row["computed_official_position_success"], True)
        self.assertIs(row["official_position_agrees"], True)
        self.assertEqual(row["official_position_thresholds"], OFFICIAL_POSITION_THRESHOLDS)
        self.assertEqual(row["official_position_formula"], OFFICIAL_POSITION_FORMULA)
        for actor in row["actors"].values():
            self.assertEqual(actor["official_axis_checks"], {"x": True, "y": True, "z": True})
            self.assertEqual(actor["neck_axis_world"], [0.0, 1.0, 0.0])
            self.assertIs(actor["neck_up_diagnostic"], False)
        self.assertEqual(environment.completed_calls, [((), {})])

    def test_strict_xy_and_z_boundaries_for_either_named_actor(self):
        environment = self.wrapped()
        # Zero targets make exact binary comparison at 0.1 unambiguous here.
        environment.task.left_target_pose[:2] = [0.0, 0.0]
        environment.task.right_target_pose[:2] = [0.0, 0.0]
        cases = [(0.1, 0.0, 1.0, False), (-0.1, 0.0, 1.0, False),
                 (0.0, 0.1, 1.0, False), (0.0, -0.1, 1.0, False),
                 (0.0, 0.0, 0.89, False), (0.099, -0.099, 0.891, True)]
        for name in ("bottle1", "bottle2"):
            for x, y, z, expected in cases:
                with self.subTest(actor=name, xyz=(x, y, z)):
                    for actor_name in ("bottle1", "bottle2"):
                        getattr(environment.task, actor_name).functional[:3] = [0.0, 0.0, 1.0]
                    getattr(environment.task, name).functional[:3] = [x, y, z]
                    environment.completion = expected
                    self.assertIs(environment.task_completed(), expected)
                    row = self.records()[-1]
                    self.assertIs(row["actors"][name]["computed_official_position_success"], expected)
                    self.assertIs(row["computed_official_position_success"], expected)
                    self.assertIs(row["official_position_agrees"], True)

    def test_named_identity_is_not_sorted_or_interchanged(self):
        environment = self.wrapped()
        environment.task.bottle1.functional[:3] = [0.06, -0.105, 1.0]
        environment.task.bottle2.functional[:3] = [-0.06, -0.105, 1.0]
        environment.completion = False
        environment.task_completed()
        row, = self.records()
        self.assertIs(row["computed_official_position_success"], False)
        self.assertFalse(row["actors"]["bottle1"]["official_axis_checks"]["x"])
        self.assertFalse(row["actors"]["bottle2"]["official_axis_checks"]["x"])

    def test_original_false_is_preserved_and_disagreement_recorded(self):
        environment = self.wrapped()
        environment.completion = False
        self.assertIs(environment.task_completed("marker", option=7), False)
        self.assertEqual(environment.completed_calls, [(("marker",), {"option": 7})])
        row, = self.records()
        self.assertIs(row["official_success"], False)
        self.assertIs(row["computed_official_position_success"], True)
        self.assertIs(row["official_position_agrees"], False)

    def test_neck_uses_quaternion_second_column_without_affecting_official(self):
        environment = self.wrapped()
        environment.task.bottle2.quaternion = [math.sqrt(0.5), math.sqrt(0.5), 0, 0]
        environment.task_completed()
        row, = self.records()
        self.assertAlmostEqual(row["actors"]["bottle2"]["neck_z"], 1.0)
        self.assertTrue(row["actors"]["bottle2"]["neck_up_diagnostic"])
        self.assertFalse(row["actors"]["bottle1"]["neck_up_diagnostic"])
        self.assertTrue(row["computed_official_position_success"])

    def test_bad_or_missing_physics_is_explicit_and_does_not_change_result(self):
        environment = self.wrapped()
        changes = [("position", [float("nan"), 0, 1]), ("quaternion", [2, 0, 0, 0]),
                   ("functional", [0, 0, 1]), ("error", RuntimeError("getter unavailable"))]
        for field, value in changes:
            with self.subTest(field=field):
                actor = FakeActor(0.06)
                setattr(actor, field, value)
                environment.task.bottle2 = actor
                self.assertIs(environment.task_completed(), True)
                row = self.records()[-1]
                self.assertEqual(row["event"], "diagnostic_error")
                self.assertEqual(row["for_event"], "outcome_state")
                self.assertIs(row["official_success"], True)
                self.assertNotIn("computed_official_position_success", row)
                self.assertNotIn("actors", row)
        del environment.task.bottle2
        self.assertIs(environment.task_completed(), True)
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")

    def test_wrong_task_duplicate_actor_or_bad_target_is_not_observed(self):
        environment = self.wrapped()
        environment.task_name = "adjust_bottle"
        environment.task_completed()
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")
        environment.task_name = "pick_dual_bottles"
        environment.task.bottle2 = environment.task.bottle1
        environment.task_completed()
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")
        environment.task.bottle2 = FakeActor(0.06)
        environment.task.left_target_pose = [0, 0, 1]
        environment.task_completed()
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")

    def test_nonboolean_original_result_and_original_exceptions_are_preserved(self):
        environment = self.wrapped()
        sentinel = object()
        environment.completion = sentinel
        self.assertIs(environment.task_completed(), sentinel)
        self.assertNotIn("official_success", self.records()[0])
        self.assertEqual(self.records()[0]["event"], "diagnostic_error")
        environment.reset_error = RuntimeError("original reset failure")
        with self.assertRaisesRegex(RuntimeError, "original reset failure"):
            environment.reset(seed=101)
        environment.completed_error = RuntimeError("original completion failure")
        with self.assertRaisesRegex(RuntimeError, "original completion failure"):
            environment.task_completed()
        self.assertEqual(len(self.records()), 1)

    def test_existing_or_relative_log_is_rejected_before_construction(self):
        self.path.write_text("old evidence\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.wrapped()
        self.factory.assert_not_called()
        self.assertEqual(self.path.read_text(), "old evidence\n")
        with patch.dict(os.environ, {"RSI_STATE_LOG": "relative.jsonl"}):
            with self.assertRaisesRegex(ValueError, "absolute new path"):
                self.wrapped()
        self.factory.assert_not_called()

    def test_log_write_failure_never_changes_official_result(self):
        environment = self.wrapped()
        self.path.unlink()
        self.path.mkdir()
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            self.assertIs(environment.task_completed(), True)
        self.assertIn("log_write_failed", stream.getvalue())
        self.assertIn(PHYSICS_STATE_SOURCE, stream.getvalue())
        self.path.rmdir()


if __name__ == "__main__":
    unittest.main()
