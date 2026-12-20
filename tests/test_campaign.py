"""Offline behavior checks for the budgeted controller, never physical evidence.

The fake backend executes no generated code, calls no model, and invents explicit
fixture outcomes. Its purpose is to exercise the *controller's* producer/consumer
transitions, budgets and recovery; it cannot establish robotic repair quality.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from rsi_loop.campaign import campaign_lock, run_campaign
from rsi_loop.io_utils import file_hash, read_json, write_json


ROOT = Path(__file__).resolve().parents[1]


def local_tempdir():
    base = (ROOT / "runs" / "test-tmp").resolve()
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def value(path: Path) -> int:
    return int(re.fullmatch(r"VALUE = (\d+)\n", path.read_text(encoding="utf-8")).group(1))


def outcome(version: int, seed: int) -> bool:
    if version == 0:
        return seed in (1, 4)
    if version == 1:
        return seed != 3
    if version == 2:
        return True
    if version == 8:
        return seed != 1  # repairs selection but loses a successful parent case
    if version == 9:
        return seed in (1, 4)  # genuine changed candidate with no selection gain
    raise ValueError("Unknown fixture version")


class FakeBackend:
    kind = "fixture"

    def __init__(self, proposals=(1, 2), *, available=True):
        self.proposals = list(proposals)
        self.available = available
        self.trials = []
        self.generations = []
        self.review_calls = []
        self.pair_audits = []
        self.identity_version = 1

    def identity(self):
        return {"kind": "fixture", "revision": self.identity_version,
                "backend_fingerprint": "f" * 64}

    def admit(self):
        return {"available": self.available, "fixture": True,
                "snapshot": "synthetic resource admission; no GPU queried"}

    def trial(self, program, seed, output, timeout_seconds):
        program, output = Path(program), Path(output)
        output.mkdir(parents=True, exist_ok=False)
        version = value(program)
        (output / "input_program.py").write_bytes(program.read_bytes())
        row = {"schema_version": 1, "task": "adjust_bottle", "seed": seed,
               "program_sha256": file_hash(program), "evidence_kind": "fixture",
               "status": "completed", "success": outcome(version, seed),
               "returncode": 0, "program_error": False, "sandbox_rc": 0,
               "elapsed_seconds": 0.0, "command": [],
               "artifact_dir": str(output.resolve()), "scene_seed": seed,
               "scene_seed_source": "fixture", "scene_task_config": "fixture",
               "backend_fingerprint": "f" * 64,
               "detail": "Invented controller test outcome; no simulator execution"}
        write_json(output / "result.json", row)
        self.trials.append({"version": version, "seed": seed, "row": row})
        return row

    def audit_trial(self, row):
        artifact = Path(row["artifact_dir"])
        if row != read_json(artifact / "result.json"):
            raise ValueError("Fixture result changed")
        if row["program_sha256"] != file_hash(artifact / "input_program.py"):
            raise ValueError("Fixture program changed")
        if row["evidence_kind"] != "fixture" or row["status"] != "completed":
            raise ValueError("Invalid fixture trial")
        return {"accepted": True, "fixture": True}

    def audit_pair(self, parent, candidate):
        self.audit_trial(parent)
        self.audit_trial(candidate)
        if parent["seed"] != candidate["seed"]:
            raise ValueError("Unpaired fixture seeds")
        self.pair_audits.append((parent["seed"], candidate["seed"]))
        return {"accepted": True, "fixture": True}

    def generate(self, parent, failure, history, regression_seeds, output, timeout_seconds):
        parent, output = Path(parent), Path(output)
        output.mkdir(parents=True, exist_ok=False)
        index = len(self.generations)
        if index >= len(self.proposals):
            raise AssertionError("Controller requested an unplanned fixture proposal")
        proposal = self.proposals[index]
        self.generations.append({"parent": value(parent), "failure": copy.deepcopy(failure),
                                 "history": copy.deepcopy(history),
                                 "regression_seeds": list(regression_seeds)})
        write_json(output / "request_started.json", {"fixture": True})
        record = {"status": "generated", "request_count": 1,
                  "parent_sha256": file_hash(parent), "fixture_proposal": proposal}
        if proposal == "invalid":
            record.update(status="invalid_response", error_type="ValueError")
        elif proposal == "unknown":
            record.update(status="request_timeout", outcome_unknown=True)
        else:
            (output / "candidate.py").write_text(f"VALUE = {proposal}\n", encoding="utf-8")
            record["candidate_sha256"] = file_hash(output / "candidate.py")
        write_json(output / "generation.json", record)
        return record

    def candidate(self, generation_dir, parent):
        folder = Path(generation_dir)
        record = read_json(folder / "generation.json")
        if record.get("outcome_unknown"):
            return {"status": "unknown", "reason": "Unknown fixture transport outcome"}
        if record["status"] != "generated":
            return {"status": "invalid", "reason": "Fixture response contained no candidate"}
        program = folder / "candidate.py"
        if file_hash(program) != record["candidate_sha256"]:
            raise ValueError("Fixture candidate changed")
        return {"status": "candidate", "program": str(program.resolve()),
                "program_sha256": file_hash(program), "recovered": False}

    def review(self, parent, candidate):
        self.review_calls.append((value(Path(parent)), value(Path(candidate))))
        return {"passed": True, "fixture": True, "changed_sites": ["assignment:VALUE"]}


class CampaignTests(unittest.TestCase):
    def config(self, root):
        root = Path(root)
        parent = root / "parent.py"
        parent.write_text("VALUE = 0\n", encoding="utf-8")
        return {"schema_version": 1, "task": "adjust_bottle",
                "parent_program": str(parent.resolve()), "parent_sha256": file_hash(parent),
                "search_seeds": [2, 3], "regression_seeds": [1, 4],
                "initial_evidence": [], "runner": {"timeout_seconds": 10},
                "generator": {"timeout_seconds": 1}, "review": {},
                "registry": str((root / "real-registry").resolve()),
                "budget": {"max_model_calls": 4, "max_trials": 30,
                           "max_rounds": 2, "max_attempts_per_round": 3,
                           "max_wall_seconds": 1000}}

    def run_fixture(self, config, output, backend, **kwargs):
        return run_campaign(config, output, backend, demo=True, allow_model=True, **kwargs)

    def assert_no_real_publication(self, config, report):
        self.assertFalse(report["published"])
        registry = Path(config["registry"])
        self.assertFalse(any(registry.rglob("active.json")) if registry.exists() else False)

    def test_failed_feedback_then_two_accepted_rounds_update_parent(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            backend = FakeBackend((9, 1, 2))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertEqual([g["parent"] for g in backend.generations], [0, 0, 1])
            self.assertEqual([g["failure"]["seed"] for g in backend.generations], [2, 2, 3])
            feedback = backend.generations[1]["history"]
            self.assertTrue(feedback)
            self.assertIn('"success": false', json.dumps(feedback))
            self.assertIn(2, backend.generations[2]["regression_seeds"])
            self.assertEqual(report["fixture_acceptances"], 2)
            self.assertEqual(report["parent_sha256"], file_hash(Path(report["parent_program"])))
            self.assertEqual(value(Path(report["parent_program"])), 2)
            self.assertEqual(report["budget"]["model_slots_used"], 3)
            self.assertLessEqual(report["budget"]["trial_slots_used"], 30)
            self.assert_no_real_publication(config, report)

    def test_regression_failure_rejects_candidate_and_preserves_parent(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"].update(max_model_calls=1, max_attempts_per_round=1)
            backend = FakeBackend((8,))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertIn({"version": 8, "seed": 2},
                          [{k: row[k] for k in ("version", "seed")} for row in backend.trials])
            self.assertTrue(any(t["version"] == 8 and t["seed"] == 1 for t in backend.trials))
            self.assertEqual(report["fixture_acceptances"], 0)
            self.assertEqual(report["parent_sha256"], config["parent_sha256"])
            self.assert_no_real_publication(config, report)

    def test_invalid_generation_consumes_one_slot_and_never_runs_candidate(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"].update(max_model_calls=1, max_attempts_per_round=1)
            backend = FakeBackend(("invalid",))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertEqual(len(backend.generations), 1)
            self.assertTrue(all(t["version"] == 0 for t in backend.trials))
            self.assertEqual(report["budget"]["model_slots_used"], 1)
            self.assertEqual(report["fixture_acceptances"], 0)
            self.assert_no_real_publication(config, report)

    def test_unknown_generation_stops_without_spending_a_second_request(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            backend = FakeBackend(("unknown", 1))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertEqual(len(backend.generations), 1)
            self.assertEqual(report["budget"]["model_slots_used"], 1)
            self.assertEqual(report["fixture_acceptances"], 0)
            self.assertTrue(all(t["version"] == 0 for t in backend.trials))
            self.assert_no_real_publication(config, report)

    def test_trial_budget_exhaustion_does_not_start_an_extra_trial_or_model(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"]["max_trials"] = 1
            backend = FakeBackend((1,))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertLessEqual(len(backend.trials), 1)
            self.assertEqual(len(backend.generations), 0)
            self.assertLessEqual(report["budget"]["trial_slots_used"], 1)
            self.assertEqual(report["status"], "budget_exhausted")

    def test_model_budget_exhaustion_does_not_start_second_proposal(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"]["max_model_calls"] = 1
            backend = FakeBackend((9, 1))
            report = self.run_fixture(config, Path(tmp) / "campaign", backend)
            self.assertEqual(len(backend.generations), 1)
            self.assertEqual(report["budget"]["model_slots_used"], 1)
            self.assertEqual(report["fixture_acceptances"], 0)
            self.assert_no_real_publication(config, report)

    def test_resource_busy_does_not_consume_trial_or_model_and_resume_can_continue(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2), available=False)
            stopped = self.run_fixture(config, output, backend)
            self.assertEqual(stopped["status"], "resource_unavailable")
            self.assertEqual(stopped["budget"]["trial_slots_used"], 0)
            self.assertEqual(stopped["budget"]["model_slots_used"], 0)
            self.assertFalse(backend.trials)
            backend.available = True
            resumed = self.run_fixture(config, output, backend, resume=True)
            self.assertEqual(resumed["fixture_acceptances"], 2)
            self.assert_no_real_publication(config, resumed)

    def test_completed_resume_has_no_additional_model_or_trial_effects(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            initial = self.run_fixture(config, output, backend)
            counts = len(backend.generations), len(backend.trials)
            repeated = self.run_fixture(config, output, backend, resume=True)
            self.assertEqual((len(backend.generations), len(backend.trials)), counts)
            self.assertEqual(repeated["parent_sha256"], initial["parent_sha256"])
            for field in ("model_slots_used", "trial_slots_used", "model_requests_observed", "limits"):
                self.assertEqual(repeated["budget"][field], initial["budget"][field])
            self.assertGreaterEqual(repeated["budget"]["wall_seconds"], initial["budget"]["wall_seconds"])
            self.assert_no_real_publication(config, repeated)

    def test_wall_deadline_stops_before_another_bounded_operation(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"]["max_wall_seconds"] = 25
            clock = [1000.0]
            backend = FakeBackend((1,))
            original = backend.trial

            def advancing_trial(*args):
                row = original(*args)
                clock[0] += 16
                return row

            backend.trial = advancing_trial
            report = self.run_fixture(config, Path(tmp) / "campaign", backend, now=lambda: clock[0])
            self.assertEqual(len(backend.trials), 1)
            self.assertFalse(backend.generations)
            self.assertEqual(report["budget"]["trial_slots_used"], 1)
            self.assertEqual(report["status"], "budget_exhausted")

    def test_resume_recovers_completed_trial_without_repeating_its_effect(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            original = backend.trial
            crash = [True]

            def persisted_then_interrupted(*args):
                row = original(*args)
                if crash[0]:
                    crash[0] = False
                    raise RuntimeError("Injected interruption after durable fixture trial")
                return row

            backend.trial = persisted_then_interrupted
            with self.assertRaisesRegex(RuntimeError, "Injected interruption"):
                self.run_fixture(config, output, backend)
            self.assertEqual(len(backend.trials), 1)
            report = self.run_fixture(config, output, backend, resume=True)
            self.assertEqual(sum(t["version"] == 0 and t["seed"] == 2 for t in backend.trials), 2,
                             "The original search and its independent confirmation may each run once")
            self.assertEqual(report["fixture_acceptances"], 2)
            self.assert_no_real_publication(config, report)

    def test_interrupted_trial_without_a_result_is_not_automatically_repeated(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1,))
            attempted = []

            def interrupted_trial(*args):
                attempted.append(args)
                raise RuntimeError("Injected unknown fixture trial outcome")

            backend.trial = interrupted_trial
            with self.assertRaisesRegex(RuntimeError, "unknown fixture"):
                self.run_fixture(config, output, backend)
            self.assertEqual(len(attempted), 1)
            report = self.run_fixture(config, output, backend, resume=True)
            self.assertEqual(len(attempted), 1)
            self.assertEqual(report["status"], "interrupted_unknown")
            self.assertEqual(report["budget"]["trial_slots_used"], 1)
            self.assertFalse(backend.generations)

    def test_resume_recovers_completed_generation_without_a_second_request(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            config["budget"]["max_model_calls"] = 2
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            original = backend.generate
            crash = [True]

            def persisted_then_interrupted(*args):
                record = original(*args)
                if crash[0]:
                    crash[0] = False
                    raise RuntimeError("Injected interruption after durable fixture generation")
                return record

            backend.generate = persisted_then_interrupted
            with self.assertRaisesRegex(RuntimeError, "durable fixture generation"):
                self.run_fixture(config, output, backend)
            self.assertEqual(len(backend.generations), 1)
            recovered = self.run_fixture(config, output, backend, resume=True)
            self.assertEqual([g["parent"] for g in backend.generations], [0, 1])
            self.assertEqual(recovered["budget"]["model_slots_used"], 2)
            self.assertEqual(recovered["budget"]["model_requests_observed"], 2)
            self.assertEqual(recovered["fixture_acceptances"], 2)
            self.assert_no_real_publication(config, recovered)

    def test_controller_lock_excludes_other_handles_and_processes_then_releases(self):
        with local_tempdir() as tmp:
            lock = Path(tmp) / "controller.lock"
            child = (
                "from pathlib import Path\n"
                "import os,sys\n"
                "from rsi_loop.campaign import campaign_lock\n"
                "try:\n"
                "    with campaign_lock(Path(sys.argv[1])):\n"
                "        if sys.argv[2]=='crash': os._exit(0)\n"
                "except ValueError:\n"
                "    sys.exit(23)\n"
            )

            def probe(mode="normal"):
                return subprocess.run(
                    [sys.executable, "-c", child, str(lock), mode], cwd=ROOT,
                    capture_output=True, text=True, timeout=15, check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)

            with campaign_lock(lock):
                with self.assertRaisesRegex(ValueError, "already running"):
                    with campaign_lock(lock):
                        self.fail("A second controller handle acquired the held lock")
                denied = probe()
                self.assertEqual(denied.returncode, 23, denied.stderr)
            released = probe()
            self.assertEqual(released.returncode, 0, released.stderr)
            crashed = probe("crash")
            self.assertEqual(crashed.returncode, 0, crashed.stderr)
            with campaign_lock(lock):
                pass  # OS released the lock on abrupt child termination.

    def test_explicit_model_execution_switch_is_required_even_in_fixture_mode(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            backend = FakeBackend((1,))
            report = run_campaign(config, Path(tmp) / "campaign", backend, demo=True)
            self.assertFalse(backend.generations)
            self.assertEqual(report["budget"]["model_slots_used"], 0)
            self.assert_no_real_publication(config, report)

    def test_fixture_backend_is_rejected_without_explicit_demo_mode(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            backend = FakeBackend((1,))
            with self.assertRaises((ValueError, RuntimeError)):
                run_campaign(config, Path(tmp) / "campaign", backend, allow_model=True)
            self.assertFalse(backend.generations)
            self.assertFalse(backend.trials)

    def test_resume_rejects_changed_protocol_before_any_additional_effect(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            self.run_fixture(config, output, backend)
            counts = len(backend.generations), len(backend.trials)
            changed = copy.deepcopy(config)
            changed["budget"]["max_model_calls"] += 1
            with self.assertRaises((ValueError, RuntimeError)):
                self.run_fixture(changed, output, backend, resume=True)
            self.assertEqual((len(backend.generations), len(backend.trials)), counts)

    def test_resume_rejects_changed_backend_identity(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            self.run_fixture(config, output, backend)
            counts = len(backend.generations), len(backend.trials)
            backend.identity_version = 2
            with self.assertRaises((ValueError, RuntimeError)):
                self.run_fixture(config, output, backend, resume=True)
            self.assertEqual((len(backend.generations), len(backend.trials)), counts)

    def test_resume_rejects_tampered_trial_source(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            self.run_fixture(config, output, backend)
            counts = len(backend.generations), len(backend.trials)
            source = Path(backend.trials[0]["row"]["artifact_dir"]) / "input_program.py"
            source.write_text("VALUE = 9\n", encoding="utf-8")
            with self.assertRaises((ValueError, RuntimeError)):
                self.run_fixture(config, output, backend, resume=True)
            self.assertEqual((len(backend.generations), len(backend.trials)), counts)

    def test_resume_rejects_tampered_completed_generation_record(self):
        with local_tempdir() as tmp:
            config = self.config(tmp)
            output = Path(tmp) / "campaign"
            backend = FakeBackend((1, 2))
            self.run_fixture(config, output, backend)
            counts = len(backend.generations), len(backend.trials)
            records = list(output.rglob("generation.json"))
            self.assertTrue(records)
            record = read_json(records[0])
            record["request_count"] = 0
            write_json(records[0], record)
            with self.assertRaises((ValueError, RuntimeError)):
                self.run_fixture(config, output, backend, resume=True)
            self.assertEqual((len(backend.generations), len(backend.trials)), counts)


if __name__ == "__main__":
    unittest.main()
