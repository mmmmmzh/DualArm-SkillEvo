"""CPU-only publication contracts; mocked audits do not prove physical success."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_loop.campaign_registry import _registry_lock, publish_verified
from rsi_loop.io_utils import file_hash, read_json, write_json
from rsi_loop.runner import AW0_REVISION


ROOT = Path(__file__).resolve().parents[1]


def local_tempdir():
    base = ROOT / "runs/test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


class CampaignRegistryTests(unittest.TestCase):
    def setup_case(self, folder):
        folder = Path(folder)
        parent, program = folder / "parent.py", folder / "candidate.py"
        parent.write_text("x = 1\n", encoding="utf-8")
        program.write_text("x = 2\n", encoding="utf-8")
        parent_hash, candidate_hash = file_hash(parent), file_hash(program)
        rows = []
        for digest in (parent_hash, candidate_hash):
            for seed in (2, 1):
                rows.append({"program_sha256": digest, "task": "adjust_bottle", "seed": seed,
                    "scene_seed": seed, "scene_task_config": "demo_clean",
                    "backend_fingerprint": "f" * 64, "upstream_revision": AW0_REVISION,
                    "evidence_kind": "robotwin", "status": "completed", "returncode": 0,
                    "success": not (digest == parent_hash and seed == 2)})
        return folder / "registry", program, parent_hash, rows

    @staticmethod
    def fixture_audit(parent, candidate):
        # Intentionally synthetic. These tests exercise registry transitions,
        # not the production audit_real_trial/audit_paired_trials functions.
        return {"accepted": True, "test_only": True, "seed": parent["seed"],
                "parent": parent["program_sha256"], "candidate": candidate["program_sha256"]}

    def publish(self, case, **kwargs):
        registry, program, parent_hash, rows = case
        return publish_verified(registry, program, parent_hash, "adjust_bottle",
                                rows, [2], [1], "round_01", audit_pair=kwargs.get("audit", self.fixture_audit))

    def test_real_gate_commit_and_identical_retry_are_idempotent(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            first = self.publish(case)
            second = self.publish(case)
            self.assertEqual(first, second)
            task_dir = case[0] / "adjust_bottle"
            versions = [path for path in task_dir.iterdir() if path.is_dir()]
            self.assertEqual(len(versions), 1)
            active = read_json(task_dir / "active.json")
            self.assertEqual(active["program_sha256"], file_hash(case[1]))
            self.assertEqual(file_hash(Path(active["program"])), file_hash(case[1]))
            self.assertTrue((versions[0] / "transaction.json").is_file())
            self.assertTrue((versions[0] / "commit.json").is_file())

    def test_prepared_publication_resumes_without_rewriting_input(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            original = write_json
            def interrupt(path, value):
                if path.name == "evidence.json":
                    raise RuntimeError("simulated interruption before evidence")
                original(path, value)
            with patch("rsi_loop.campaign_registry.write_json", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interruption"):
                    self.publish(case)
            self.assertFalse((case[0] / "adjust_bottle/active.json").exists())
            record = self.publish(case)
            self.assertEqual(file_hash(Path(record["program"])), file_hash(case[1]))

    def test_active_commit_before_completion_recovers(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            original = write_json
            def interrupt(path, value):
                original(path, value)
                if path.name == "active.json":
                    raise RuntimeError("simulated interruption after active")
            with patch("rsi_loop.campaign_registry.write_json", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "after active"):
                    self.publish(case)
            record = self.publish(case)
            self.assertTrue((Path(record["program"]).parent / "commit.json").exists())
            self.assertEqual(self.publish(case), record)

    def test_fixture_no_gain_and_regression_are_rejected(self):
        for mode in ("fixture", "no_gain", "regression"):
            with self.subTest(mode=mode), local_tempdir() as folder:
                case = self.setup_case(folder)
                rows = case[3]
                if mode == "fixture":
                    for row in rows:
                        row["evidence_kind"] = "fixture"
                else:
                    selected = 2 if mode == "no_gain" else 1
                    next(row for row in rows if row["program_sha256"] == file_hash(case[1])
                         and row["seed"] == selected)["success"] = False
                with self.assertRaisesRegex(ValueError, "Publication denied"):
                    self.publish(case)
                self.assertFalse(case[0].exists())

    def test_raw_audit_rejection_and_source_mutation_prevent_commit(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            with self.assertRaisesRegex(ValueError, "audit did not accept"):
                self.publish(case, audit=lambda a, b: {"accepted": False})
            self.assertFalse(case[0].exists())
            def mutate(a, b):
                case[1].write_text("x = 3\n", encoding="utf-8")
                return {"accepted": True}
            with self.assertRaisesRegex(ValueError, "source changed"):
                self.publish(case, audit=mutate)
            self.assertFalse(case[0].exists())

    def test_changed_prepared_input_or_program_is_rejected(self):
        for mode in ("input", "program"):
            with self.subTest(mode=mode), local_tempdir() as folder:
                case = self.setup_case(folder)
                record = self.publish(case)
                if mode == "input":
                    case[3][0]["extra"] = "changed after publication"
                else:
                    Path(record["program"]).write_text("x = 99\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differs"):
                    self.publish(case)

    def test_active_other_parent_and_old_lock_are_rejected(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            task_dir = case[0] / "adjust_bottle"
            task_dir.mkdir(parents=True)
            write_json(task_dir / "active.json", {"program_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "Active parent changed"):
                self.publish(case)
            (task_dir / "active.json").unlink()
            (task_dir / ".publish.lock").write_text("old publisher")
            with self.assertRaisesRegex(RuntimeError, "Historical publisher"):
                self.publish(case)

    def test_committed_pointer_missing_does_not_silently_reactivate(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            self.publish(case)
            (case[0] / "adjust_bottle/active.json").unlink()
            with self.assertRaisesRegex(ValueError, "committed active version is missing"):
                self.publish(case)

    def test_committed_program_missing_is_not_repaired_as_an_interruption(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            record = self.publish(case)
            Path(record["program"]).unlink()
            with self.assertRaisesRegex(ValueError, "missing its program"):
                self.publish(case)
            self.assertFalse(Path(record["program"]).exists())

    def test_registry_lock_is_exclusive_and_reusable(self):
        with local_tempdir() as folder:
            task_dir = Path(folder) / "task"
            task_dir.mkdir()
            with _registry_lock(task_dir):
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    with _registry_lock(task_dir):
                        self.fail("Second lock unexpectedly acquired")
            with _registry_lock(task_dir):
                pass

    def test_existing_parent_pointer_is_checked_before_advancing(self):
        with local_tempdir() as folder:
            case = self.setup_case(folder)
            task_dir = case[0] / "adjust_bottle"
            task_dir.mkdir(parents=True)
            write_json(task_dir / "active.json", {"program_sha256": case[2],
                "program": str((Path(folder) / "parent.py").resolve()), "run_id": "initial"})
            result = self.publish(case)
            self.assertEqual(read_json(task_dir / "active.json")["program"], result["program"])


if __name__ == "__main__":
    unittest.main()
