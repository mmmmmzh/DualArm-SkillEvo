"""Offline controller-to-registry transitions with synthetic test doubles.

No model, GPU, simulator, generated program or real physical auditor is executed.
The backend below deliberately supplies robotwin-shaped *synthetic metadata* to
exercise the production registry branch. Its temporary registry and reports are
test artifacts, never evidence of a real robotic repair or real publication.
"""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from rsi_loop.campaign import _Campaign, run_campaign
from rsi_loop.campaign_registry import publish_verified
from rsi_loop.io_utils import file_hash, read_json, write_json
from rsi_loop.runner import AW0_REVISION
from tests.test_campaign import FakeBackend, local_tempdir, value


class PublicationTransitionDouble(FakeBackend):
    """No external effects; only emulate the production backend's record shape."""

    kind = "robotwin"

    def identity(self):
        return {"kind": "offline-publication-transition-double", "physical_evidence": False,
                "revision": self.identity_version, "backend_fingerprint": "f" * 64}

    def trial(self, program, seed, output, timeout_seconds):
        row = super().trial(program, seed, output, timeout_seconds)
        row.update(evidence_kind="robotwin", upstream_revision=AW0_REVISION,
                   scene_task_config="test-only-synthetic-metadata",
                   scene_seed_source="test-only-synthetic-scene",
                   detail="Invented transition-test metadata; no simulator or physical evidence")
        write_json(Path(output) / "result.json", row)
        return row

    def audit_trial(self, row):
        # This is a test substitute for the production raw physical audit.
        artifact = Path(row["artifact_dir"])
        if row != read_json(artifact / "result.json"):
            raise ValueError("Synthetic transition result changed")
        if row["program_sha256"] != file_hash(artifact / "input_program.py"):
            raise ValueError("Synthetic transition program changed")
        if (row["evidence_kind"] != "robotwin" or row["status"] != "completed" or
                row["scene_task_config"] != "test-only-synthetic-metadata"):
            raise ValueError("Invalid synthetic transition record")
        return {"accepted": True, "test_only": True, "physical_evidence": False}


class CampaignPublicationTransitionTests(unittest.TestCase):
    def config(self, folder):
        root = Path(folder)
        parent = root / "parent.py"
        parent.write_text("VALUE = 0\n", encoding="utf-8")
        return {"schema_version": 1, "task": "adjust_bottle",
                "parent_program": str(parent.resolve()), "parent_sha256": file_hash(parent),
                "search_seeds": [2, 3], "regression_seeds": [1, 4],
                "initial_evidence": [], "runner": {"timeout_seconds": 10},
                "generator": {"timeout_seconds": 1}, "review": {},
                "registry": str((root / "synthetic-test-registry").resolve()),
                "budget": {"max_model_calls": 2, "max_trials": 13,
                           "max_rounds": 2, "max_attempts_per_round": 1,
                           "max_wall_seconds": 1000}}

    def assert_two_versions(self, config, report):
        task_dir = Path(config["registry"]) / "adjust_bottle"
        active = read_json(task_dir / "active.json")
        self.assertEqual(value(Path(active["program"])), 2)
        self.assertEqual(active["program_sha256"], report["parent_sha256"])
        versions = [path for path in task_dir.iterdir() if path.is_dir()]
        self.assertEqual(len(versions), 2)
        self.assertEqual(len(report["publications"]), 2)
        self.assertEqual(report["fixture_acceptances"], 0)
        self.assertEqual([row["parent_sha256"] for row in report["publications"]],
                         [config["parent_sha256"], report["publications"][0]["program_sha256"]])
        for version in versions:
            self.assertTrue((version / "transaction.json").is_file())
            self.assertTrue((version / "evidence.json").is_file())
            self.assertTrue((version / "commit.json").is_file())
        return (task_dir / "active.json").read_bytes()

    def assert_same_budget(self, before, after):
        for field in ("model_slots_used", "trial_slots_used", "model_requests_observed", "limits"):
            self.assertEqual(after["budget"][field], before["budget"][field], field)
        self.assertEqual(after["budget"]["model_slots_used"], 2)
        self.assertEqual(after["budget"]["model_requests_observed"], 2)
        self.assertEqual(after["budget"]["trial_slots_used"], 13)

    def test_two_published_rounds_resume_without_republishing_old_head_or_recharging(self):
        with local_tempdir() as folder:
            config = self.config(folder)
            output = Path(folder) / "campaign"
            backend = PublicationTransitionDouble((1, 2))
            # wraps executes the actual production registry implementation.
            with patch("rsi_loop.campaign_registry.publish_verified", wraps=publish_verified) as writer:
                first = run_campaign(config, output, backend, allow_model=True)
                self.assertEqual(writer.call_count, 2)
                self.assertEqual(first["status"], "max_rounds")
                active_before = self.assert_two_versions(config, first)
                counts = len(backend.generations), len(backend.trials)
                with patch.object(backend, "generate", side_effect=AssertionError("Unexpected model resend")), \
                        patch.object(backend, "trial", side_effect=AssertionError("Unexpected trial replay")), \
                        patch.object(backend, "admit", side_effect=AssertionError("Unexpected GPU admission")):
                    resumed = run_campaign(config, output, backend, resume=True, allow_model=True)
                self.assertEqual(writer.call_count, 2, "Completed publications must use their sealed receipt")
                self.assertEqual((len(backend.generations), len(backend.trials)), counts)
                self.assertEqual(self.assert_two_versions(config, resumed), active_before)
                self.assert_same_budget(first, resumed)

    def test_second_active_commit_without_action_completion_recovers_without_external_replay(self):
        with local_tempdir() as folder:
            config = self.config(folder)
            output = Path(folder) / "campaign"
            backend = PublicationTransitionDouble((1, 2))
            original_complete = _Campaign._complete
            interrupted_actions = []

            def interrupt_second_publish(controller, action, spec, result):
                if spec["kind"] == "publish" and spec["key"] == "round-2-attempt-1":
                    active = read_json(Path(config["registry"]) / "adjust_bottle/active.json")
                    self.assertEqual(active["program_sha256"], spec["details"]["candidate_sha256"])
                    self.assertEqual(value(Path(active["program"])), 2)
                    self.assertTrue((action / "payload/publication.json").is_file())
                    self.assertFalse((action / "complete.json").exists())
                    interrupted_actions.append(action)
                    raise RuntimeError("Injected interruption after second registry commit")
                return original_complete(controller, action, spec, result)

            with patch("rsi_loop.campaign_registry.publish_verified", wraps=publish_verified) as writer:
                with patch.object(_Campaign, "_complete", new=interrupt_second_publish):
                    with self.assertRaisesRegex(RuntimeError, "after second registry commit"):
                        run_campaign(config, output, backend, allow_model=True)
                self.assertEqual(writer.call_count, 2)
                self.assertEqual(len(interrupted_actions), 1)
                action = interrupted_actions[0]
                self.assertTrue((action / "started.json").is_file())
                self.assertFalse((action / "complete.json").exists())
                before = read_json(output / "report.json")
                counts = len(backend.generations), len(backend.trials)
                active_path = Path(config["registry"]) / "adjust_bottle/active.json"
                active_before = active_path.read_bytes()
                with patch.object(backend, "generate", side_effect=AssertionError("Unexpected model resend")), \
                        patch.object(backend, "trial", side_effect=AssertionError("Unexpected trial replay")), \
                        patch.object(backend, "admit", side_effect=AssertionError("Unexpected GPU admission")):
                    resumed = run_campaign(config, output, backend, resume=True, allow_model=True)
                self.assertEqual(writer.call_count, 3,
                                 "Only the interrupted publication may reconcile its existing transaction")
                self.assertEqual((len(backend.generations), len(backend.trials)), counts)
                self.assertTrue((action / "complete.json").is_file())
                self.assertEqual(self.assert_two_versions(config, resumed), active_before)
                self.assertEqual(active_path.read_bytes(), active_before)
                self.assert_same_budget(before, resumed)


if __name__ == "__main__":
    unittest.main()
