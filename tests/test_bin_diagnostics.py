"""Ordered three-bottle observation checks using CPU-only fake actors."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_loop.bin_diagnostics import (
    make_robotwin_task, PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE,
    OFFICIAL_TARGET_XY, OFFICIAL_POSITION_THRESHOLDS, OFFICIAL_POSITION_FORMULA,
)


class FakeActor:
    def __init__(self, position):
        self.position = list(position)
        self.quaternion = [1.0, 0.0, 0.0, 0.0]
        self.pose_calls = 0
        self.error = None

    def get_pose(self):
        self.pose_calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(p=self.position, q=self.quaternion)

    def get_functional_point(self, *args, **kwargs):
        raise AssertionError("Official predicate does not use functional points")


class FakeEnvironment:
    def __init__(self):
        self._reset_seed, self._scene_seed = 0, 0
        self.task_name, self.task_config = "put_bottles_dustbin", "demo_clean"
        self.task = SimpleNamespace(
            bottles=[FakeActor([-0.44, 0.01, 0.4]), FakeActor([-0.46, -0.01, 0.5]),
                     FakeActor([-0.45, 0.0, 0.6])], bottle_id=[1, 2, 3], bottle_num=3,
            dustbin=FakeActor([-0.45, 0.0, 0.0]))
        self.task.dustbin.quaternion = [0.5, 0.5, 0.5, 0.5]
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
        raise AssertionError("An observer must not step the simulator")


class BinDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "runs/test-tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="bin-observer-", dir=base)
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
        return make_robotwin_task(task_name="put_bottles_dustbin", privileged=True)

    def test_factory_no_extra_reset_query_step_or_constructor_observation(self):
        environment = self.wrapped()
        self.assertIs(environment, self.fake)
        self.factory.assert_called_once_with(task_name="put_bottles_dustbin", privileged=True)
        self.assertEqual(environment.reset_calls, [])
        self.assertEqual(environment.completed_calls, [])
        self.assertEqual(self.records(), [])
        self.assertTrue(all(actor.pose_calls == 0 for actor in environment.task.bottles))
        self.assertEqual(environment.task.dustbin.pose_calls, 0)

    def test_reset_records_fixed_order_model_identity_bin_pose_and_preserves_return(self):
        environment = self.wrapped()
        options = {"sentinel": object()}
        self.assertIs(environment.reset(seed=109, options=options), environment.reset_result)
        self.assertEqual(environment.reset_calls, [(109, options)])
        row, = self.records()
        self.assertEqual((row["schema"], row["source"]), (PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE))
        self.assertEqual((row["event"], row["seed"], row["scene_seed"]), ("reset_state", 109, 110))
        self.assertEqual(list(row["actors"]), ["bottles1", "bottles2", "bottles3"])
        for index in range(3):
            actor, name = environment.task.bottles[index], "bottles" + str(index + 1)
            saved = row["actors"][name]
            self.assertEqual(saved["actor_name"], name)
            self.assertEqual(saved["actor_index"], index)
            self.assertEqual((saved["model_name"], saved["model_id"]), ("114_bottle", index + 1))
            self.assertEqual(saved["actor_pose"]["p"], actor.position)
            self.assertEqual(actor.pose_calls, 1)
            self.assertNotIn("functional_point0_pose", saved)
        self.assertEqual(row["dustbin"]["actor_pose"]["p"], [-0.45, 0.0, 0.0])
        self.assertEqual(row["dustbin"]["model_name"], "011_dustbin")
        self.assertEqual(row["dustbin"]["model_id"], 0)
        self.assertIs(row["dustbin"]["is_static"], True)
        self.assertNotIn("official_success", row)
        self.assertNotIn("qpose_tag", row)
        environment.task.bottles[0].position[0] = 99
        self.assertEqual(self.records()[0]["actors"]["bottles1"]["actor_pose"]["p"][0], -0.44)

    def test_all_three_actor_origins_satisfy_the_exact_official_formula(self):
        environment = self.wrapped()
        self.assertIs(environment.task_completed(), True)
        row, = self.records()
        self.assertEqual(row["official_target_xy"], OFFICIAL_TARGET_XY)
        self.assertEqual(row["official_position_thresholds"], OFFICIAL_POSITION_THRESHOLDS)
        self.assertEqual(row["official_position_formula"], OFFICIAL_POSITION_FORMULA)
        self.assertTrue(row["computed_official_position_success"])
        self.assertTrue(row["official_position_agrees"])
        for actor in row["actors"].values():
            self.assertEqual(actor["official_axis_checks"],
                             {"x": True, "y": True, "z_min": True, "z_max": True})
        self.assertEqual(environment.completed_calls, [((), {})])

    def test_strict_xy_lower_and_upper_z_bounds_apply_to_each_bottle(self):
        environment = self.wrapped()
        cases = [([-0.45 + 0.221, 0, 0.5], False), ([-0.45 - 0.221, 0, 0.5], False),
                 ([-0.45, 0.325, 0.5], False), ([-0.45, -0.325, 0.5], False),
                 ([-0.45, 0, 0.2], False), ([-0.45, 0, 0.7], False),
                 ([-0.45 + 0.2209, 0.3249, 0.2001], True),
                 ([-0.45 - 0.2209, -0.3249, 0.6999], True)]
        for index in range(3):
            for position, expected in cases:
                with self.subTest(index=index, position=position):
                    for actor in environment.task.bottles:
                        actor.position = [-0.45, 0.0, 0.5]
                    environment.task.bottles[index].position = list(position)
                    environment.completion = expected
                    self.assertIs(environment.task_completed(), expected)
                    row = self.records()[-1]
                    self.assertIs(row["computed_official_position_success"], expected)
                    self.assertIs(row["actors"]["bottles" + str(index + 1)]["computed_official_position_success"], expected)
                    self.assertTrue(row["official_position_agrees"])

    def test_target_stays_official_world_coordinates_when_bin_pose_differs(self):
        environment = self.wrapped()
        environment.task.dustbin.position = [2.0, 2.0, 1.0]
        environment.task_completed()
        row, = self.records()
        self.assertEqual(row["dustbin"]["actor_pose"]["p"], [2.0, 2.0, 1.0])
        self.assertEqual(row["official_target_xy"], [-0.45, 0.0])
        self.assertTrue(row["computed_official_position_success"])

    def test_object_order_is_retained_without_geometric_sorting(self):
        environment = self.wrapped()
        environment.task.bottles[0].position[0] = 0.1
        environment.task.bottles[1].position[0] = -0.6
        environment.task.bottles[2].position[0] = -0.4
        environment.completion = False
        environment.task_completed()
        row, = self.records()
        self.assertEqual([row["actors"]["bottles" + str(i + 1)]["actor_pose"]["p"][0]
                          for i in range(3)], [0.1, -0.6, -0.4])
        self.assertFalse(row["actors"]["bottles1"]["computed_official_position_success"])
        self.assertTrue(row["actors"]["bottles2"]["computed_official_position_success"])
        self.assertFalse(row["computed_official_position_success"])

    def test_mismatch_and_nonboolean_result_never_override_original_verdict(self):
        environment = self.wrapped()
        environment.completion = False
        self.assertIs(environment.task_completed("marker", option=1), False)
        self.assertEqual(environment.completed_calls, [(("marker",), {"option": 1})])
        row, = self.records()
        self.assertFalse(row["official_success"])
        self.assertTrue(row["computed_official_position_success"])
        self.assertFalse(row["official_position_agrees"])
        sentinel = object()
        environment.completion = sentinel
        self.assertIs(environment.task_completed(), sentinel)
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")
        self.assertNotIn("official_success", self.records()[-1])

    def test_invalid_identity_counts_or_missing_bin_fail_observation_only(self):
        environment = self.wrapped()
        task = environment.task
        for field, value in (("bottle_num", 0), ("bottle_id", [3, 2, 1]),
                             ("bottle_id", [True, 2, 3]), ("bottles", task.bottles[:2]),
                             ("bottles", [task.bottles[0]] * 3)):
            with self.subTest(field=field):
                old = getattr(task, field)
                setattr(task, field, value)
                self.assertIs(environment.task_completed(), True)
                self.assertEqual(self.records()[-1]["event"], "diagnostic_error")
                self.assertNotIn("computed_official_position_success", self.records()[-1])
                setattr(task, field, old)
        del task.dustbin
        self.assertIs(environment.task_completed(), True)
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")

    def test_nonfinite_bad_quaternion_or_getter_failure_is_explicit(self):
        environment = self.wrapped()
        for field, value in (("position", [float("nan"), 0, 0]),
                             ("position", [0, 0]), ("quaternion", [2, 0, 0, 0]),
                             ("error", RuntimeError("getter unavailable"))):
            with self.subTest(field=field):
                actor = FakeActor([-0.45, 0, 0.5])
                setattr(actor, field, value)
                environment.task.bottles[2] = actor
                self.assertIs(environment.task_completed(), True)
                row = self.records()[-1]
                self.assertEqual(row["event"], "diagnostic_error")
                self.assertEqual(row["for_event"], "outcome_state")
                self.assertNotIn("actors", row)
        environment.task.bottles[2] = FakeActor([-0.45, 0, 0.5])
        environment.task.dustbin.quaternion = [0, 0, 0, 0]
        environment.task_completed()
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")

    def test_wrong_task_and_original_exceptions_do_not_fabricate_observations(self):
        environment = self.wrapped()
        environment.task_name = "adjust_bottle"
        environment.task_completed()
        self.assertEqual(self.records()[-1]["event"], "diagnostic_error")
        environment.reset_error = RuntimeError("original reset failed")
        with self.assertRaisesRegex(RuntimeError, "original reset failed"):
            environment.reset(seed=101)
        environment.completed_error = RuntimeError("original query failed")
        with self.assertRaisesRegex(RuntimeError, "original query failed"):
            environment.task_completed()
        self.assertEqual(len(self.records()), 1)

    def test_exclusive_absolute_log_ownership_precedes_construction(self):
        self.path.write_text("old evidence\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.wrapped()
        self.factory.assert_not_called()
        self.assertEqual(self.path.read_text(), "old evidence\n")
        with patch.dict(os.environ, {"RSI_STATE_LOG": "relative.jsonl"}):
            with self.assertRaisesRegex(ValueError, "absolute new path"):
                self.wrapped()
        self.factory.assert_not_called()

    def test_log_failure_does_not_change_simulation_result(self):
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
