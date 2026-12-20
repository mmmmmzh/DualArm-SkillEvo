"""Offline producer/consumer and frozen-backend tests; no API or simulation."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_loop.campaign_backend import RobotwinBackend
from rsi_loop.io_utils import file_hash, read_json, write_json
from rsi_loop.roborsi_generator import MODEL, MODULES, _json_bytes


def digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


class CampaignBackendTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "runs" / "test-tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        for name in MODULES.values():
            path = self.source.joinpath(*name.split(".")).with_suffix(".py")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# qualified fake source\n", encoding="utf-8")
        self.parent = self.root / "parent.py"
        self.parent.write_text("GRIP_RAISE = 0.06\nLIFT_MIN = 0.04\n", encoding="utf-8", newline="")
        self.code = "GRIP_RAISE = 0.08\nLIFT_MIN = 0.04\n"
        self.config = {"task": "put_bottles_dustbin",
                       "runner": {"timeout_seconds": 600,
                                  "environment": {"CUDA_VISIBLE_DEVICES": "GPU-fixture"}},
                       "review": {"generated_profile": "bin-motion-parameters-v1",
                                  "allowed_sites": ["assignment:GRIP_RAISE"]},
                       "generator": {"source": str(self.source),
                                     "credential_path": str(self.root / "missing-secret.json"),
                                     "timeout_seconds": 20, "max_output_tokens": 10000}}
        self.backend = RobotwinBackend(self.config)

    def tearDown(self):
        self.temp.cleanup()

    def generation(self, raw=None, status="generated", error=None, code=None):
        folder = self.root / ("generation-" + str(len(list(self.root.glob("generation-*")))))
        folder.mkdir()
        code = self.code if code is None else code
        proposal = {"name": self.config["task"], "kind": "update", "category": "program/robotwin",
                    "new_code": code, "rationale": "Test one bounded grasp intervention."}
        raw = json.dumps({"decision": "defer", "reason": "A testable hypothesis, not a success claim.",
                          "code_proposal": proposal}, indent=2) if raw is None else raw
        request = {"kind": "code_revision_request", "name": self.config["task"],
                   "native_source": self.parent.read_text(), "native_source_sha256": file_hash(self.parent)}
        payload = {"source": str(self.source), "request": request, "base_system": "Bounded authoring",
                   "model": MODEL, "execute": True, "timeout_seconds": 20.0,
                   "max_output_tokens": 10000, "credential_path": self.config["generator"]["credential_path"]}
        prompt = {"model": MODEL, "messages": [{"role": "system", "content": "Native bounded authoring"},
                                              {"role": "user", "content": json.dumps(request)}],
                  "tools": [], "tool_choice": "none", "thinking_budget": 0}
        module = next(self.source.rglob("native.py"))
        modules = {"roborsi.agents.roles.manager.native": {"path": str(module), "sha256": file_hash(module)}}
        sources = {"modules": modules, "loaded_sources_sha256": digest(modules)}
        wire = {"model": "qwen3.6-plus", "messages": prompt["messages"], "max_tokens": 10000,
                "extra_body": {"enable_thinking": False}}
        for name, value in (("worker_input.json", payload), ("prompt.json", prompt),
                            ("source.json", sources), ("wire_request.json", wire),
                            ("request_started.json", {"request_count": 1, "model": "qwen3.6-plus",
                                "max_output_tokens": 10000, "sdk_retries": 0, "application_retries": 0}),
                            ("provider_response.json", {"choices": [{"message": {"content": raw},
                                                                     "finish_reason": "stop"}]})):
            write_json(folder / name, value)
        (folder / "raw_response.txt").write_bytes(raw.encode("utf-8"))
        record = {"schema": "robotwin-rsi.roborsi-generation.v1", "status": status,
                  "model": MODEL, "execute": True, "request_count": 1,
                  "sdk_retries": 0, "application_retries": 0, "parent_sha256": file_hash(self.parent),
                  "request_sha256": digest(request),
                  "base_system_sha256": hashlib.sha256(payload["base_system"].encode()).hexdigest(),
                  "adapter_sha256": file_hash(Path(__file__).resolve().parents[1] / "rsi_loop/roborsi_generator.py"),
                  "max_output_tokens": 10000,
                  "transport": {"returned": True, "choice_count": 1, "finish_reason": "stop",
                                "has_tool_calls": False, "usage": {"prompt_tokens": 10,
                                    "completion_tokens": 20, "total_tokens": 30},
                                "wire_request_sha256": file_hash(folder / "wire_request.json")}}
        for name, key in (("worker_input.json", "worker_input_sha256"), ("prompt.json", "prompt_sha256"),
                          ("source.json", "source_receipt_sha256"), ("raw_response.txt", "raw_response_sha256")):
            record[key] = file_hash(folder / name)
        if status == "generated":
            (folder / "candidate.py").write_text(code, encoding="utf-8", newline="")
            record["candidate_sha256"] = file_hash(folder / "candidate.py")
        if error is not None:
            record["error_type"] = error
        write_json(folder / "generation.json", record)
        return folder

    def test_identity_is_read_only_and_binds_runtime_and_source(self):
        with patch("rsi_loop.campaign_backend._backend_fingerprint", return_value="f" * 64):
            first = self.backend.identity()
            self.assertFalse(first["credential_contents_read"])
            self.assertEqual(first["backend_fingerprint"], "f" * 64)
            self.assertTrue(first["files"])
            next(self.source.rglob("native.py")).write_text("# changed\n")
            second = self.backend.identity()
        self.assertNotEqual(first["files"], second["files"])

    def test_gpu_admission_preserves_actual_samples_and_refuses_busy_or_missing(self):
        for sample, available in (("GPU-other, 0, 0\nGPU-fixture, 0, 0\n", True),
                                  ("GPU-fixture, 3000, 0\n", False),
                                  ("GPU-fixture, 0, 50\n", False),
                                  ("GPU-other, 0, 0\n", False)):
            with self.subTest(sample=sample), patch("rsi_loop.campaign_backend.subprocess.check_output", return_value=sample), \
                    patch("rsi_loop.campaign_backend.time.sleep"):
                receipt = self.backend.admit()
                self.assertEqual(receipt["available"], available)
                self.assertEqual(receipt["raw_snapshot"], sample)
                self.assertIn("checked_at", receipt)

    def test_trial_does_not_change_the_frozen_fingerprint_timeout(self):
        output = self.root / "trial"
        output.mkdir()
        expected = {"status": "completed", "success": False}
        with patch("rsi_loop.campaign_backend.run_trial", return_value=expected) as run, \
                patch.object(self.backend, "audit_trial", return_value={"accepted": True}):
            self.assertEqual(self.backend.trial(self.parent, 2, output, 610), expected)
            self.assertEqual(run.call_args.args[0]["timeout_seconds"], 600)
            self.assertEqual(self.backend.runner["timeout_seconds"], 600)
            with self.assertRaises(ValueError):
                self.backend.trial(self.parent, 2, self.root / "never", 599)
        self.assertTrue((output / "campaign-audit.json").exists())

    def test_generation_uses_current_measured_feedback_and_one_existing_boundary(self):
        failure = {"success": False, "program_sha256": file_hash(self.parent), "seed": 8,
                   "scene_seed": 8, "program_error": False, "artifact_dir": str(self.root)}
        audited = {"reset_state": {"example": "initial"}, "final_state": {"example": "measured_failure"}}
        self.backend.generator["request_template"] = {"failure_evidence": {"invented": True},
                                                      "previous_authoring_response": "placeholder"}
        output = self.root / "generation-mocked"
        def fake_generate(*args, **kwargs):
            Path(args[4]).mkdir()
            return {"status": "fixture_not_sent", "request_count": 0}
        with patch.object(self.backend, "audit_trial", return_value=audited), \
                patch("rsi_loop.campaign_backend.generate_once", side_effect=fake_generate) as call:
            result = self.backend.generate(self.parent, failure,
                [{"attempt": 1, "status": "rejected", "reason": "Actual earlier failure", "trials": []}],
                [1, 4], output, 20)
        self.assertEqual(result["request_count"], 0)
        self.assertEqual(call.call_count, 1)
        request = call.call_args.args[1]
        self.assertEqual(request["failure_evidence"]["final_state"], audited["final_state"])
        self.assertNotIn("invented", json.dumps(request))
        self.assertNotIn("previous_authoring_response", request)
        self.assertEqual(request["previous_attempts"][0]["reason"], "Actual earlier failure")
        self.assertEqual(request["validation_contract"]["regression_seeds"], [1, 4])
        self.assertEqual(request["motion_parameter_ranges"]["GRIP_RAISE"]["maximum"], 0.10)
        self.assertTrue(call.call_args.kwargs["execute"])
        self.assertEqual(call.call_args.kwargs["timeout_seconds"], 20)
        self.assertFalse(Path(self.config["generator"]["credential_path"]).exists())

    def test_exact_model_candidate_passes_without_execution_or_recovery(self):
        folder = self.generation()
        result = self.backend.candidate(folder, self.parent)
        self.assertEqual(result["status"], "candidate", result)
        self.assertFalse(result["recovered"])
        self.assertEqual(Path(result["program"]).read_bytes(), self.code.encode())
        self.assertFalse((folder / "recovery").exists())

    def test_source_or_raw_or_worker_tampering_stops_instead_of_retrying(self):
        for name in ("raw_response.txt", "worker_input.json", "provider_response.json", "candidate.py"):
            with self.subTest(name=name):
                folder = self.generation()
                path = folder / name
                path.write_bytes(path.read_bytes() + b" ")
                # Provider JSON whitespace is semantically identical, so alter its content.
                if name == "provider_response.json":
                    value = read_json(path)
                    value["choices"][0]["message"]["content"] = "wrong provider response"
                    write_json(path, value)
                result = self.backend.candidate(folder, self.parent)
                self.assertEqual(result["status"], "unknown", result)
                self.assertTrue(result["evidence_invalid"])

    def test_wrong_task_and_edited_threshold_cannot_reach_the_runner(self):
        folder = self.generation(code="GRIP_RAISE = 0.08\nLIFT_MIN = 0.00\n")
        result = self.backend.candidate(folder, self.parent)
        self.assertEqual(result["status"], "invalid", result)
        self.assertFalse(result["review"]["passed"])
        raw = json.dumps({"decision": "defer", "reason": "wrong task",
                          "code_proposal": {"name": "other", "kind": "update", "category": "program/robotwin",
                                            "new_code": self.code, "rationale": "a guess"}})
        result = self.backend.candidate(self.generation(raw=raw), self.parent)
        self.assertEqual(result["status"], "invalid", result)

    def test_narrow_recovery_is_exact_idempotent_and_preserves_original_error(self):
        proposal = {"name": self.config["task"], "kind": "update", "category": "program/robotwin",
                    "new_code": self.code, "rationale": "Test a bounded intervention."}
        raw = '{\n  "decision": "defer",\n  "reason": "quoted "bad" narrative",\n  "code_proposal": ' + json.dumps(proposal) + '\n}'
        folder = self.generation(raw=raw, status="invalid_response", error="JSONDecodeError")
        before = (folder / "generation.json").read_bytes()
        first = self.backend.candidate(folder, self.parent)
        second = self.backend.candidate(folder, self.parent)
        self.assertEqual(first["status"], "candidate", first)
        self.assertTrue(first["recovered"])
        self.assertEqual(first, second)
        self.assertEqual(Path(first["program"]).read_bytes(), self.code.encode())
        self.assertEqual((folder / "generation.json").read_bytes(), before)
        self.assertEqual(read_json(folder / "generation.json")["status"], "invalid_response")
        self.assertEqual(len(list(folder.glob("request_started.json"))), 1)

    def test_unknown_request_and_known_no_code_are_distinct(self):
        folder = self.generation()
        record = read_json(folder / "generation.json")
        record.update(status="request_failed_unknown", outcome_unknown=True)
        write_json(folder / "generation.json", record)
        self.assertEqual(self.backend.candidate(folder, self.parent)["status"], "unknown")
        raw = json.dumps({"decision": "defer", "reason": "No concrete hypothesis", "code_proposal": None})
        folder = self.generation(raw=raw, status="invalid_response", error="ValueError")
        result = self.backend.candidate(folder, self.parent)
        self.assertEqual(result["status"], "invalid", result)


if __name__ == "__main__":
    unittest.main()
