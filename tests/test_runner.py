"""Adapter contract checks using a tiny fake command, never a simulator."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from rsi_loop.runner import (AW0_REVISION, build_replay_command, doctor, run_trial,
                             _backend_fingerprint, _read_environment_outcome, _read_reset_receipt)
from rsi_loop.runtime import make_robotwin_task, SCENE_RECEIPT_SCHEMA, SCENE_RECEIPT_SOURCE


FAKE_REPLAY = r'''
import argparse
import json
import os
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
for key in ("code", "seed", "config", "task", "output-dir"):
    p.add_argument("--" + key, required=True)
a = p.parse_args()
requested = Path(a.output_dir)
root = requested.parent / "oracle" / requested.name
root.mkdir(parents=True)
done = root / "aaa_done_flag"
done.mkdir()
(done / "aaa_done_flag.txt").write_text("done")
(root / "oracle_code.py").write_text(Path(a.code).read_text(encoding="utf-8"), encoding="utf-8")
completed = int(os.environ.get("TEST_TASK_COMPLETED", "1"))
program_rc = int(os.environ.get("TEST_PROGRAM_RC", "0"))
execution_rate = os.environ.get("TEST_EXECUTION_RATE", "1.000" if program_rc == 0 else "0.000")
t = root / ("trial_%02d_sandboxrc_%s_reward_1.000_taskcompleted_%s" % (int(a.seed), program_rc, completed))
t.mkdir()
(t / "summary.txt").write_text("Environment response: task completed", encoding="utf-8")
(root / "summaries.txt").write_text(
    "Model: oracle\nTotal number of trials: 1\n"
    "Code generation success rate / Average reward / Task completed: \n%s/1.000/%s\n" % (execution_rate, completed),
    encoding="utf-8")
if os.environ.get("TEST_MISSING_MARKER"):
    (done / "aaa_done_flag.txt").unlink()
if os.environ.get("TEST_ENVIRONMENT_DEFECT"):
    print("[robotwin] adjust_bottle: check_success() raised AttributeError: missing actor -> reward 0 (environment defect, not the program)", file=sys.stderr, flush=True)
if os.environ.get("RSI_EPISODE_DIR") and not os.environ.get("TEST_MISSING_MANIFEST"):
    episode_dir = Path(os.environ["RSI_EPISODE_DIR"])
    episode_dir.mkdir()
    seed = int(a.seed)
    record = {"seed": seed, "ep_num": seed, "task_name": a.task, "task_config": "demo_clean",
              "scene_seed": int(os.environ.get("TEST_SCENE_SEED", seed)),
              "success": bool(completed)}
    initial = {**record, "seed": 0, "ep_num": 0, "scene_seed": 0}
    if os.environ.get("TEST_WRONG_MANIFEST_TASK"):
        record["task_name"] = "other_task"
    if os.environ.get("TEST_MANIFEST_SUCCESS_MISMATCH"):
        record["success"] = not bool(completed)
    records = [initial, record]
    if os.environ.get("TEST_DUPLICATE_MANIFEST"):
        records.append(record)
    (episode_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
if os.environ.get("RSI_SCENE_LOG") and not os.environ.get("TEST_MISSING_RESET"):
    seed = int(a.seed)
    record = {"schema": "robotwin-rsi.scene-reset.v1",
              "source": "rsi_loop.runtime.make_robotwin_task", "event": "reset_completed",
              "seed": seed, "scene_seed": int(os.environ.get("TEST_SCENE_SEED", seed)),
              "task_name": a.task, "task_config": "demo_clean"}
    records = [{**record, "seed": 0, "scene_seed": 0}, record]
    if os.environ.get("TEST_DUPLICATE_RESET"):
        records.append(record)
    Path(os.environ["RSI_SCENE_LOG"]).write_text(
        "".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
if os.environ.get("RSI_STATE_LOG"):
    Path(os.environ["RSI_STATE_LOG"]).write_text(
        json.dumps({"fixture_only": True, "seed": int(a.seed)}) + "\n", encoding="utf-8")
if os.environ.get("TEST_MUTATE_CONFIG"):
    Path(a.config).write_text("# changed during replay\n", encoding="utf-8")
if os.environ.get("TEST_MUTATE_BACKEND_FILE"):
    Path(os.environ["TEST_MUTATE_BACKEND_FILE"]).write_text("changed backend", encoding="utf-8")
if os.environ.get("TEST_DELETE_BACKEND_FILE"):
    Path(os.environ["TEST_DELETE_BACKEND_FILE"]).unlink()
print("SUCCESS", flush=True)  # Must never be accepted as environment evidence.
time.sleep(float(os.environ.get("TEST_SLEEP", "0")))
sys.exit(int(os.environ.get("TEST_EXIT_CODE", "0")))
'''


class RunnerContractTests(unittest.TestCase):
    def setUp(self):
        self.test_base = Path(__file__).resolve().parents[1] / "runs"
        self.test_base.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="rsi runner test ", dir=self.test_base)
        self.root = Path(self.temp.name)
        self.repo = self.root / "upstream repo"
        script = self.repo / "codegen/sim/iterate/scripts/replay_trial.py"
        script.parent.mkdir(parents=True)
        script.write_text(FAKE_REPLAY, encoding="utf-8")
        config = self.repo / "codegen/sim/iterate/configs/priv_clean.yaml"
        config.parent.mkdir(parents=True)
        config.write_text("# Test command fixture only\n", encoding="utf-8")
        self.program = self.root / "candidate with spaces.py"
        self.program.write_text("GRASP_MULTS = (2.0, 1.2, 3.0)\n", encoding="utf-8")
        self.config = {"kind": "aw0_replay", "repository": str(self.repo),
                       "python": sys.executable, "timeout_seconds": 20}

    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to(self.test_base.resolve()))
        self.temp.cleanup()

    def run_fixture(self, output="trial output", **environment):
        config = {**self.config, "environment": environment}
        # Only contract-test fixture commands bypass host/dependency preflight.
        with patch("rsi_loop.runner.doctor", return_value=[{"name": "fixture", "ok": True, "detail": "test only"}]):
            return run_trial(config, self.program, "adjust_bottle", 101, self.root / output)

    def test_argument_paths_with_spaces_are_not_shell_strings(self):
        argv = build_replay_command(self.config, self.program, "adjust_bottle", 101, self.root / "trial output")
        self.assertIsInstance(argv, list)
        self.assertEqual(argv[argv.index("--code") + 1], str(self.program.resolve()))
        self.assertEqual(argv[argv.index("--seed") + 1], "101")
        result = self.run_fixture()
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], True)
        self.assertEqual(result["program_sha256"], hashlib.sha256(self.program.read_bytes()).hexdigest())
        self.assertEqual(result["upstream_revision"], AW0_REVISION)
        self.assertRegex(result["backend_fingerprint"], r"^[a-f0-9]{64}$")
        self.assertTrue((Path(result["artifact_dir"]) / "stdout.log").is_file())

    def test_backend_identity_is_shared_across_programs_and_hides_environment_values(self):
        first = self.run_fixture(output="first", TEST_PRIVATE_LABEL="synthetic-private-value", TEST_OTHER="1")
        self.program.write_text("GRASP_MULTS = (1.2, 2.0, 3.0)\n", encoding="utf-8")
        second = self.run_fixture(output="second", TEST_OTHER="1", TEST_PRIVATE_LABEL="synthetic-private-value")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(second["status"], "completed")
        self.assertNotEqual(first["program_sha256"], second["program_sha256"])
        self.assertEqual(first["backend_fingerprint"], second["backend_fingerprint"])
        receipt = (self.root / "second/result.json").read_text(encoding="utf-8")
        self.assertNotIn("synthetic-private-value", receipt)
        self.assertNotIn("TEST_PRIVATE_LABEL", receipt)

    def test_backend_fingerprint_binds_declared_environment_timeout_and_file_contents(self):
        wrapper = self.root / "launcher.py"
        wrapper.write_text("# original launcher\n", encoding="utf-8")
        backend = self.root / "backend.yml"
        backend.write_text("mode: original\n", encoding="utf-8")
        config = {**self.config, "python": str(wrapper), "environment": {"MODE": "clean"},
                  "backend_files": [str(backend)]}
        baseline = _backend_fingerprint(config)
        for override in ({"environment": {"MODE": "randomized"}}, {"timeout_seconds": 21}):
            with self.subTest(override=override):
                self.assertNotEqual(_backend_fingerprint({**config, **override}), baseline)
        cfg_file = self.repo / "codegen/sim/iterate/configs/priv_clean.yaml"
        for path in (wrapper, backend, cfg_file):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"# changed\n")
                self.assertNotEqual(_backend_fingerprint(config), baseline)
                path.write_bytes(original)
                self.assertEqual(_backend_fingerprint(config), baseline)

    def test_doctor_rejects_invalid_backend_file_declarations(self):
        file = self.root / "backend.yml"
        file.write_text("mode: clean\n", encoding="utf-8")
        variants = [(None, False), (str(file), False), ([1], False), (["relative.yml"], False),
                    ([str(self.root / "missing.yml")], False), ([str(self.root)], False),
                    ([], True), ([str(file)], True)]
        with patch("rsi_loop.runner.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=AW0_REVISION)):
            for files, expected in variants:
                with self.subTest(files=files):
                    checks = doctor({**self.config, "backend_files": files})
                    self.assertEqual(next(check["ok"] for check in checks if check["name"] == "backend_files"), expected)

    def test_backend_change_during_replay_invalidates_success_artifacts(self):
        backend = self.root / "backend.yml"
        self.config["backend_files"] = [str(backend)]
        for index, environment in enumerate(({"TEST_MUTATE_CONFIG": "1"},
                                             {"TEST_MUTATE_BACKEND_FILE": str(backend)},
                                             {"TEST_DELETE_BACKEND_FILE": str(backend)})):
            with self.subTest(environment=environment):
                backend.write_text("mode: original\n", encoding="utf-8")
                (self.repo / "codegen/sim/iterate/configs/priv_clean.yaml").write_text("# original\n", encoding="utf-8")
                result = self.run_fixture(output=f"changed-{index}", **environment)
                self.assertEqual(result["returncode"], 0)
                self.assertEqual(result["status"], "error")
                self.assertIsNone(result["success"])
                self.assertIn("Backend identity", result["detail"])
                saved = json.loads((Path(result["artifact_dir"]) / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "error")
                self.assertIsNone(saved["success"])

    def test_physical_state_log_is_unique_to_each_trial(self):
        self.config["record_physical_state"] = True
        for output in ("first-state", "second-state"):
            result = self.run_fixture(output=output, RSI_STATE_LOG="must be overridden")
            self.assertEqual(result["status"], "completed")
            log = self.root / output / "environment_state.jsonl"
            self.assertEqual(json.loads(log.read_text(encoding="utf-8")), {"fixture_only": True, "seed": 101})

    def test_code_execution_success_does_not_mean_task_success(self):
        result = self.run_fixture(TEST_TASK_COMPLETED="0")
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], False)

    def test_environment_checker_exception_is_unknown_not_a_task_failure(self):
        result = self.run_fixture(TEST_TASK_COMPLETED="0", TEST_ENVIRONMENT_DEFECT="1")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])
        self.assertIn("check_success() raised", result["detail"])

    def test_environment_checker_exception_also_rejects_later_success_artifacts(self):
        result = self.run_fixture(TEST_ENVIRONMENT_DEFECT="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_recorded_scene_seed_binds_actual_shifted_scene(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_SCENE_SEED="102", RSI_EPISODE_DIR="must be overridden")
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], True)
        self.assertEqual(result["seed"], 101)
        self.assertEqual(result["scene_seed"], 102)
        self.assertEqual(result["scene_task_config"], "demo_clean")
        self.assertEqual(Path(result["scene_manifest"]), self.root / "trial output/episode_data/manifest.jsonl")

    def test_missing_scene_manifest_is_unknown_even_with_success_artifacts(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_MISSING_MANIFEST="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])
        self.assertIsNone(result["scene_seed"])

    def test_duplicate_scene_records_cannot_bind_a_trial(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_DUPLICATE_MANIFEST="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_wrong_task_scene_record_cannot_bind_a_trial(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_WRONG_MANIFEST_TASK="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_scene_manifest_cannot_contradict_final_outcome(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_MANIFEST_SUCCESS_MISMATCH="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_scene_seed_outside_upstream_retry_range_is_rejected(self):
        self.config["require_scene_seed"] = True
        result = self.run_fixture(TEST_SCENE_SEED="121")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_reset_receipt_records_seed_without_episode_recording(self):
        self.config.update(require_scene_seed=True, scene_seed_source="reset_receipt")
        result = self.run_fixture(TEST_SCENE_SEED="103", RSI_SCENE_LOG="must be overridden")
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], True)
        self.assertEqual(result["scene_seed"], 103)
        self.assertEqual(result["scene_seed_source"], "reset_receipt")
        self.assertEqual(result["scene_task_config"], "demo_clean")
        self.assertEqual(Path(result["scene_manifest"]), self.root / "trial output/scene_resets.jsonl")
        self.assertFalse((self.root / "trial output/episode_data").exists())

    def test_reset_receipt_does_not_override_official_task_failure(self):
        self.config.update(require_scene_seed=True, scene_seed_source="reset_receipt")
        result = self.run_fixture(TEST_TASK_COMPLETED="0")
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], False)
        self.assertEqual(result["scene_seed"], 101)

    def test_missing_reset_receipt_rejects_success_artifacts(self):
        self.config.update(require_scene_seed=True, scene_seed_source="reset_receipt")
        result = self.run_fixture(TEST_MISSING_RESET="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_retried_reset_for_same_seed_is_ambiguous(self):
        self.config.update(require_scene_seed=True, scene_seed_source="reset_receipt")
        result = self.run_fixture(TEST_DUPLICATE_RESET="1")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_reset_receipt_rejects_malformed_or_wrong_identity(self):
        record = {"schema": SCENE_RECEIPT_SCHEMA, "source": SCENE_RECEIPT_SOURCE,
                  "event": "reset_completed", "seed": 101, "scene_seed": 102,
                  "task_name": "adjust_bottle", "task_config": "demo_clean"}
        variants = [{"schema": "invented"}, {"source": "candidate"}, {"event": "before_reset"},
                    {"seed": 102}, {"seed": True}, {"scene_seed": 121}, {"scene_seed": 100},
                    {"scene_seed": True}, {"task_name": "other_task"}, {"task_config": None}]
        path = self.root / "scene_resets.jsonl"
        for changes in variants:
            with self.subTest(changes=changes):
                path.write_text(json.dumps({**record, **changes}) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    _read_reset_receipt(self.root, "adjust_bottle", 101)

    def test_runtime_wrapper_preserves_parent_reset_and_logs_actual_state(self):
        module = ModuleType("capsim.envs.simulators.robotwin")

        class FakeOfficialTask:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.task_name = kwargs["task_name"]
                self.task_config = kwargs["task_config"]
                self.calls = []
                self.reset(seed=None)

            def reset(self, *, seed=None, options=None):
                self.calls.append((seed, options))
                if options and options.get("raise"):
                    raise RuntimeError("official reset failed")
                self._reset_seed = 0 if seed is None else seed
                self._scene_seed = self._reset_seed + 1
                self.last_outcome = ({"observation": object()}, {"seed": self._reset_seed})
                return self.last_outcome

        module.RoboTwinTask = FakeOfficialTask
        receipt = self.root / "scene_resets.jsonl"
        with patch.dict(sys.modules, {module.__name__: module}), patch.dict(os.environ, {"RSI_SCENE_LOG": str(receipt)}):
            environment = make_robotwin_task(task_name="adjust_bottle", task_config="demo_clean", save_episode_data=False)
            options = {"trial": 101}
            result = environment.reset(seed=101, options=options)
            self.assertIs(result, environment.last_outcome)
            self.assertIs(environment.calls[-1][1], options)
            self.assertFalse(environment.kwargs["save_episode_data"])
            records = [json.loads(line) for line in receipt.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["seed"] for record in records], [0, 101])
            self.assertEqual(records[-1]["scene_seed"], 102)
            self.assertNotIn("success", records[-1])
            self.assertEqual(_read_reset_receipt(self.root, "adjust_bottle", 101)["scene_seed"], 102)
            with self.assertRaisesRegex(RuntimeError, "official reset failed"):
                environment.reset(seed=102, options={"raise": True})
            self.assertEqual(len(receipt.read_text(encoding="utf-8").splitlines()), 2)

    def test_runtime_wrapper_refuses_existing_evidence_file(self):
        receipt = self.root / "scene_resets.jsonl"
        receipt.write_text("preserve evidence", encoding="utf-8")
        with patch.dict(os.environ, {"RSI_SCENE_LOG": str(receipt)}):
            with self.assertRaises(FileExistsError):
                make_robotwin_task(task_name="adjust_bottle")
        self.assertEqual(receipt.read_text(encoding="utf-8"), "preserve evidence")

    def test_normal_host_exit_with_task_program_failure_is_a_valid_failure(self):
        result = self.run_fixture(TEST_PROGRAM_RC="1", TEST_TASK_COMPLETED="0")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["status"], "completed")
        self.assertIs(result["success"], False)
        self.assertIs(result["program_error"], True)
        self.assertEqual(result["sandbox_rc"], 1)

    def test_task_success_with_program_error_cannot_promote(self):
        result = self.run_fixture(TEST_PROGRAM_RC="1", TEST_TASK_COMPLETED="1")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_inconsistent_execution_summary_stays_unknown(self):
        result = self.run_fixture(TEST_PROGRAM_RC="1", TEST_TASK_COMPLETED="0", TEST_EXECUTION_RATE="1.000")
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["success"])

    def test_crash_rejects_success_artifacts_written_before_exit(self):
        result = self.run_fixture(TEST_EXIT_CODE="7")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["returncode"], 7)
        self.assertIsNone(result["success"])

    def test_timeout_rejects_success_artifacts_and_stops_owned_process(self):
        self.config["timeout_seconds"] = 0.5
        result = self.run_fixture(TEST_SLEEP="30")
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["success"])

    def test_missing_final_evidence_stays_unknown(self):
        result = self.run_fixture(TEST_MISSING_MARKER="1")
        self.assertIsNone(result["success"])
        self.assertEqual(result["status"], "error")
        saved = json.loads((Path(result["artifact_dir"]) / "result.json").read_text(encoding="utf-8"))
        self.assertIsNone(saved["success"])

    def test_rejects_wrong_seed_or_changed_oracle(self):
        result = self.run_fixture()
        root = Path(result["artifact_dir"]) / "upstream/oracle/replay"
        with self.assertRaisesRegex(ValueError, "seed"):
            _read_environment_outcome(root, self.program, 102)
        (root / "oracle_code.py").write_text("# different program\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            _read_environment_outcome(root, self.program, 101)

    def test_existing_trial_directory_is_never_reused(self):
        directory = self.root / "existing"
        directory.mkdir()
        sentinel = directory / "preserve.txt"
        sentinel.write_text("preserved", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            run_trial(self.config, self.program, "adjust_bottle", 101, directory)
        self.assertEqual(sentinel.read_text(), "preserved")

    def test_unconfigured_runner_writes_unavailable_receipt(self):
        result = run_trial({"kind": "aw0_replay"}, self.program, "adjust_bottle", 101, self.root / "not ready")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["success"])
        self.assertEqual(result["command"], [])

    def test_config_cannot_escape_repository(self):
        with self.assertRaises(ValueError):
            build_replay_command({**self.config, "config_path": "../elsewhere.yaml"}, self.program,
                                 "adjust_bottle", 101, self.root / "trial")


if __name__ == "__main__":
    unittest.main()
