"""Physics observer contracts with fake actors; no simulator or GPU execution."""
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

from rsi_loop.diagnostics import make_robotwin_task, PHYSICS_STATE_SCHEMA, PHYSICS_STATE_SOURCE


ROOT = Path(__file__).resolve().parents[1]


class FakeActor:
    def __init__(self):
        self.position = [-0.1, -0.1, 0.8]
        self.quaternion = [1.0, 0.0, 0.0, 0.0]
        self.functional = [-0.2, -0.1, 1.0, 1.0, 0.0, 0.0, 0.0]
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
        self.task_name, self.task_config = 'adjust_bottle', 'demo_clean'
        self.task = SimpleNamespace(bottle=FakeActor(), qpose_tag=0)
        self.reset_result = ({'sentinel_observation': object()}, {'sentinel_info': object()})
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


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        base = ROOT/'runs/test-tmp'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='diagnostics-', dir=base)
        self.path = Path(self.temp.name)/'states.jsonl'
        self.fake = FakeEnvironment()
        self.patch_env = patch.dict(os.environ, {'RSI_STATE_LOG':str(self.path)})
        self.patch_env.start()
        self.factory = patch('rsi_loop.runtime.make_robotwin_task', return_value=self.fake)
        self.make = self.factory.start()

    def tearDown(self):
        self.factory.stop()
        self.patch_env.stop()
        self.temp.cleanup()

    def records(self):
        return [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line.strip()]

    def wrapped(self):
        return make_robotwin_task(task_name='adjust_bottle', privileged=True)

    def test_factory_delegates_without_extra_resets_or_completion_calls(self):
        environment = self.wrapped()
        self.assertIs(environment,self.fake)
        self.make.assert_called_once_with(task_name='adjust_bottle', privileged=True)
        self.assertEqual(environment.reset_calls, [])
        self.assertEqual(environment.completed_calls, [])
        self.assertEqual(self.records(), [])

    def test_reset_preserves_options_return_identity_and_records_real_state(self):
        environment = self.wrapped()
        options = {'token':object()}
        result = environment.reset(seed=103,options=options)
        self.assertIs(result,environment.reset_result)
        self.assertEqual(len(environment.reset_calls),1)
        self.assertIs(environment.reset_calls[0][1],options)
        row, = self.records()
        self.assertEqual(row['schema'],PHYSICS_STATE_SCHEMA)
        self.assertEqual(row['source'],PHYSICS_STATE_SOURCE)
        self.assertEqual((row['event'],row['seed'],row['scene_seed']),('reset_state',103,104))
        self.assertEqual(row['actor_pose']['p'],environment.task.bottle.position)
        self.assertEqual(row['functional_point0_pose'],environment.task.bottle.functional)
        self.assertEqual(environment.task.bottle.point_calls,[0])
        self.assertEqual(environment.task.bottle.pose_calls,1)
        self.assertNotIn('official_success',row)
        environment.task.bottle.position[0] = 20
        self.assertEqual(self.records()[0]['actor_pose']['p'][0],-0.1)

    def test_completion_keeps_official_result_independent_of_neck_diagnostic(self):
        environment = self.wrapped()
        self.assertIs(environment.task_completed(),True)
        row, = self.records()
        self.assertEqual(row['event'],'outcome_state')
        self.assertIs(row['official_success'],True)
        self.assertIs(row['computed_official_position_success'],True)
        self.assertIs(row['official_position_agrees'],True)
        self.assertEqual(row['neck_axis_world'],[0.0,1.0,0.0])
        self.assertEqual(row['neck_z'],0.0)
        self.assertIs(row['neck_up_diagnostic'],False)
        self.assertEqual(environment.completed_calls,[((),{})])

    def test_quaternion_second_column_is_world_neck_axis(self):
        environment = self.wrapped()
        environment.task.bottle.quaternion = [math.sqrt(0.5),math.sqrt(0.5),0.0,0.0]
        environment.task_completed()
        row, = self.records()
        self.assertAlmostEqual(row['neck_z'],1.0)
        self.assertAlmostEqual(row['neck_axis_world'][1],0.0)
        self.assertEqual(row['neck_up_min_z'],0.9)
        self.assertIs(row['neck_up_diagnostic'],True)

    def test_official_position_thresholds_use_functional_point_and_strict_bounds(self):
        environment = self.wrapped()
        cases=[(0,-0.15,1.0,False),(0,-0.151,0.9,False),(0,-0.151,0.901,True),
               (1,0.15,1.0,False),(1,0.151,0.901,True),(1,-0.2,1.0,False)]
        for tag,x,z,expected in cases:
            with self.subTest(tag=tag,x=x,z=z):
                environment.task.qpose_tag=tag
                environment.task.bottle.functional[:3]=[x,0,z]
                environment.completion=expected
                self.assertIs(environment.task_completed(),expected)
                row=self.records()[-1]
                self.assertIs(row['computed_official_position_success'],expected)
                self.assertIs(row['official_position_agrees'],True)

    def test_original_false_is_not_replaced_by_true_position_diagnostic(self):
        environment=self.wrapped()
        environment.completion=False
        self.assertIs(environment.task_completed('marker',test='value'),False)
        self.assertEqual(environment.completed_calls,[(('marker',),{'test':'value'})])
        row,=self.records()
        self.assertIs(row['computed_official_position_success'],True)
        self.assertIs(row['official_success'],False)
        self.assertIs(row['official_position_agrees'],False)

    def test_observation_error_is_explicit_and_does_not_change_official_result(self):
        environment=self.wrapped()
        environment.task.bottle.error=RuntimeError('physics getter unavailable')
        self.assertIs(environment.task_completed(),True)
        row,=self.records()
        self.assertEqual(row['event'],'diagnostic_error')
        self.assertEqual(row['for_event'],'outcome_state')
        self.assertEqual(row['status'],'error')
        self.assertIs(row['official_success'],True)
        self.assertNotIn('computed_official_position_success',row)
        self.assertNotIn('neck_up_diagnostic',row)

    def test_unsupported_task_records_error_without_fabricated_pose(self):
        environment=self.wrapped()
        environment.task_name='push_box'
        self.assertIs(environment.task_completed(),True)
        row,=self.records()
        self.assertEqual(row['event'],'diagnostic_error')
        self.assertIn('only adjust_bottle',row['error'])
        self.assertNotIn('actor_pose',row)

    def test_nonfinite_or_malformed_physics_state_never_becomes_observed(self):
        environment=self.wrapped()
        changes=[('position',[float('nan'),0,1]),('quaternion',[2,0,0,0]),
                 ('functional',[0,0,1]),('position',[0,0])]
        for field,value in changes:
            with self.subTest(field=field,value=value):
                actor=FakeActor()
                setattr(actor,field,value)
                environment.task.bottle=actor
                self.assertIs(environment.task_completed(),True)
                self.assertEqual(self.records()[-1]['event'],'diagnostic_error')

    def test_nonboolean_original_result_is_preserved_but_not_labelled_success(self):
        environment=self.wrapped()
        sentinel=object()
        environment.completion=sentinel
        self.assertIs(environment.task_completed(),sentinel)
        row,=self.records()
        self.assertEqual(row['event'],'diagnostic_error')
        self.assertNotIn('official_success',row)

    def test_original_exceptions_propagate_without_state_success_records(self):
        environment=self.wrapped()
        environment.reset_error=RuntimeError('original reset failure')
        with self.assertRaisesRegex(RuntimeError,'original reset failure'):
            environment.reset(seed=103)
        environment.completed_error=RuntimeError('original completion failure')
        with self.assertRaisesRegex(RuntimeError,'original completion failure'):
            environment.task_completed()
        self.assertEqual(self.records(),[])

    def test_existing_log_is_not_overwritten_or_simulator_constructed(self):
        self.path.write_text('old evidence\n',encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.wrapped()
        self.make.assert_not_called()
        self.assertEqual(self.path.read_text(encoding='utf-8'),'old evidence\n')

    def test_relative_log_path_is_rejected_before_simulator_construction(self):
        with patch.dict(os.environ,{'RSI_STATE_LOG':'relative.jsonl'}):
            with self.assertRaisesRegex(ValueError,'absolute new path'):
                self.wrapped()
        self.make.assert_not_called()

    def test_log_write_failure_keeps_official_result_and_reports_to_stderr(self):
        environment=self.wrapped()
        self.path.unlink()
        self.path.mkdir()
        error_stream=io.StringIO()
        with contextlib.redirect_stderr(error_stream):
            self.assertIs(environment.task_completed(),True)
        self.assertIn('diagnostic_error',error_stream.getvalue())
        self.assertIn('log_write_failed',error_stream.getvalue())
        self.path.rmdir()


if __name__=='__main__':
    unittest.main()
