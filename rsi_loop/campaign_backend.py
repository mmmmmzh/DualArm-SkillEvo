"""Real, single-effect adapters for the bounded campaign controller.

This module never starts work at import time. Model requests remain the existing
one-request RoboRSI subprocess; trials remain the existing pinned AW replay.
The controller owns authorization, budgets and recovery of interrupted actions.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

from .io_utils import file_hash, read_json, write_json
from .response_recovery import extract_code_proposal, materialize_recovered_candidate
from .review import _BIN_MOTION_LITERALS, review_program
from .roborsi_generator import MODEL, MODULES, _json_bytes, generate_once
from .runner import _backend_fingerprint, run_trial
from .validation_audit import audit_paired_trials, audit_real_trial


_SCHEMA = "robotwin-rsi.campaign-backend.v1"
_SUPPORTED_TASKS = {"adjust_bottle", "put_bottles_dustbin"}


def _hash_json(value) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _positive(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be a finite positive number")
    return float(value)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def _strict(text: str):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def _tail(path: Path, lines: int, characters: int) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])[-characters:]


class RobotwinBackend:
    """A real backend; construction and identity checks never read credentials."""

    kind = "robotwin"

    def __init__(self, config: dict):
        self.config = deepcopy(config)
        self.task = config["task"]
        if self.task not in _SUPPORTED_TASKS:
            raise ValueError("No qualified campaign authoring contract for task: " + str(self.task))
        self.runner = deepcopy(config["runner"])
        self.policy = deepcopy(config["review"])
        self.policy["generated_strict"] = True
        self.generator = deepcopy(config["generator"])
        self.generator.setdefault("model", MODEL)
        self.generator.setdefault("timeout_seconds", 240)
        self.generator.setdefault("max_output_tokens", 10000)
        if self.generator["model"] != MODEL:
            raise ValueError("The existing qualified generator supports only " + MODEL)
        _positive(self.runner.get("timeout_seconds", 600), "runner.timeout_seconds")
        _positive(self.generator["timeout_seconds"], "generator.timeout_seconds")
        if (type(self.generator["max_output_tokens"]) is not int or
                not 1 <= self.generator["max_output_tokens"] <= 65536):
            raise ValueError("Invalid generator.max_output_tokens")
        if not isinstance(self.policy.get("allowed_sites"), list) or not self.policy["allowed_sites"]:
            raise ValueError("An explicit nonempty edit policy is required")
        if self.task == "put_bottles_dustbin" and self.policy.get("generated_profile") != "bin-motion-parameters-v1":
            raise ValueError("The bin task requires its qualified numeric-motion profile")

    def identity(self) -> dict:
        source = Path(self.generator["source"]).resolve()
        if not (source / "roborsi").is_dir():
            raise ValueError("The configured RoboRSI source package is missing")
        source_paths = set()
        for name in MODULES.values():
            parts = name.split(".")
            module_path = source.joinpath(*parts).with_suffix(".py")
            if not module_path.is_file():
                raise ValueError("Missing qualified RoboRSI source: " + name)
            source_paths.add(module_path)
            for size in range(1, len(parts)):
                init = source.joinpath(*parts[:size], "__init__.py")
                if init.is_file():
                    source_paths.add(init)
        package = Path(__file__).resolve().parent
        implementation = [package / name for name in (
            "campaign_backend.py", "roborsi_generator.py", "review.py", "response_recovery.py",
            "runner.py", "validation_audit.py", "evidence.py", "io_utils.py")]
        # Bind controller code when present, without importing it or any runtime.
        implementation.extend(package.glob("campaign*.py"))
        files = {str(path.resolve()): file_hash(path) for path in sorted(set(implementation) | source_paths)}
        template = self.generator.get("request_template")
        if isinstance(template, str):
            path = Path(template).resolve()
            files[str(path)] = file_hash(path)
        return {"schema": _SCHEMA, "kind": self.kind, "task": self.task,
                "backend_fingerprint": _backend_fingerprint(self.runner),
                "config_sha256": _hash_json(self.config), "files": files,
                "credential_contents_read": False,
                "scope": "Declared replay inputs, controller files and qualified authoring module sources"}

    def admit(self) -> dict:
        uuid = self.runner.get("environment", {}).get("CUDA_VISIBLE_DEVICES")
        result = {"checked_at": datetime.now(timezone.utc).isoformat(), "gpu_uuid": uuid,
                  "available": False, "memory_limit_mib": 2048, "utilization_limit_percent": 10}
        if not isinstance(uuid, str) or not uuid.startswith("GPU-") or "," in uuid:
            return dict(result, reason="One explicit GPU UUID is required")
        try:
            # A completed replay can leave the previous utilization sample high
            # for one sampling period even after its process and memory exit.
            # Preserve the same small settling delay as the established driver.
            time.sleep(2)
            result["checked_at"] = datetime.now(timezone.utc).isoformat()
            snapshot = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=15)
            result["raw_snapshot"] = snapshot
            rows = [line.split(",") for line in snapshot.splitlines()]
            selected = [row for row in rows if row and row[0].strip() == uuid]
            if len(selected) != 1 or len(selected[0]) != 3:
                raise ValueError("Selected GPU is not uniquely present")
            used, utilization = (int(value.strip()) for value in selected[0][1:])
            if used < 0 or not 0 <= utilization <= 100:
                raise ValueError("Invalid GPU resource measurements")
            result.update(memory_used_mib=used, utilization_percent=utilization,
                          available=used <= 2048 and utilization <= 10)
            result["reason"] = "available" if result["available"] else "GPU is busy; no trial started"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result["reason"] = "GPU admission unavailable: " + type(error).__name__
        return result

    def trial(self, program: Path, seed: int, output: Path, timeout_seconds: float) -> dict:
        limit = _positive(timeout_seconds, "trial timeout allowance")
        fixed = float(self.runner.get("timeout_seconds", 600))
        if limit < fixed:
            raise ValueError("Remaining time is shorter than the frozen replay timeout")
        # timeout_seconds is part of the runner fingerprint. Do not shorten it.
        result = run_trial(deepcopy(self.runner), Path(program), self.task, seed, Path(output))
        if result.get("status") == "completed":
            write_json(Path(output) / "campaign-audit.json", self.audit_trial(result))
        return result

    def audit_trial(self, row: dict) -> dict:
        observed = audit_real_trial(row)
        if observed.get("task") != self.task:
            raise ValueError("Trial belongs to a different campaign task")
        if observed.get("backend_fingerprint") != _backend_fingerprint(self.runner):
            raise ValueError("Trial belongs to a different current replay backend")
        return observed

    def audit_pair(self, first: dict, second: dict) -> dict:
        self.audit_trial(first)
        self.audit_trial(second)
        return audit_paired_trials(first, second)

    def review(self, parent: Path, candidate: Path) -> dict:
        return review_program(Path(parent), Path(candidate), self.policy)

    def _feedback(self, row: dict) -> dict:
        audited = self.audit_trial(row)
        root = Path(row["artifact_dir"])
        return {"task": self.task, "requested_seed": row["seed"], "scene_seed": row["scene_seed"],
                "program_sha256": row["program_sha256"], "official_success": row["success"],
                "program_error": row["program_error"],
                "stdout_tail": _tail(root / "stdout.log", 120, 18000),
                "stderr_tail": _tail(root / "stderr.log", 40, 5000),
                "reset_state": audited["reset_state"], "final_state": audited["final_state"],
                "scope": "Privileged offline simulator diagnostics; hypotheses do not establish root cause"}

    def _history_feedback(self, parent: Path, history: list[dict]) -> list[dict]:
        items = []
        parent_hash = file_hash(parent)
        for old in history[-4:]:
            item = {key: old[key] for key in ("attempt", "status", "candidate_sha256", "reason") if key in old}
            item["trials"] = [self._feedback(row) for row in old.get("trials", [])]
            folder = Path(old.get("generation_dir", ""))
            if folder.is_dir() and (folder / "generation.json").is_file():
                record = read_json(folder / "generation.json")
                item["original_generation_status"] = record.get("status")
                item["original_error_type"] = record.get("error_type")
                if not item["trials"]:
                    item["response_excerpt"] = _tail(folder / "raw_response.txt", 40, 1500)
                if record.get("parent_sha256") == parent_hash:
                    programs = [folder / "candidate.py", folder / "recovery" / "candidate.py"]
                    for program in programs:
                        if program.is_file() and file_hash(program) == old.get("candidate_sha256"):
                            diff = "".join(difflib.unified_diff(
                                parent.read_text(encoding="utf-8").splitlines(True),
                                program.read_text(encoding="utf-8").splitlines(True),
                                fromfile="current_parent.py", tofile="rejected_candidate.py"))
                            item["candidate_diff"] = diff[:12000]
                            break
            items.append(item)
        return items

    def generate(self, parent: Path, failure: dict, history: list[dict], regression_seeds: list[int],
                 output: Path, timeout_seconds: float) -> dict:
        parent, output = Path(parent).resolve(), Path(output).resolve()
        limit = _positive(timeout_seconds, "model timeout allowance")
        fixed = float(self.generator["timeout_seconds"])
        if limit < fixed:
            raise ValueError("Remaining time is shorter than the frozen request timeout")
        if failure.get("success") is not False or failure.get("program_sha256") != file_hash(parent):
            raise ValueError("Authoring requires a verified failure of the current parent")
        feedback = self._feedback(failure)
        source = parent.read_bytes().decode("utf-8")
        request = {"kind": "code_revision_request", "name": self.task,
                   "native_source": source, "native_source_sha256": file_hash(parent),
                   "native_source_path": "AW-0/" + self.task + "/current_parent.py",
                   "revision_request": (
                       "Diagnose the actual failure and author one minimal testable repair as the COMPLETE program. "
                       "Use the previous attempts as negative evidence, not as proof of root cause. "
                       "decision=defer defers APPROVAL until simulation; it does not prohibit a code hypothesis. "
                       "Do not echo the unchanged parent or a placeholder. All noneditable code remains frozen."),
                   "failure_evidence": feedback,
                   "previous_attempts": self._history_feedback(parent, history),
                   "allowed_edit_sites": self.policy["allowed_sites"],
                   "validation_contract": {"selection_seeds": [failure["seed"]],
                       "regression_seeds": list(regression_seeds),
                       "task_success": "Unchanged external RoboTwin official task_completed",
                       "strict_improvement": True, "zero_regressions": True},
                   "state_evidence_scope": "Privileged simulator state, not camera-only feedback; no runtime evaluator access"}
        template = self.generator.get("request_template")
        if isinstance(template, str):
            template = read_json(Path(template))
        if template is not None and not isinstance(template, dict):
            raise ValueError("request_template must be an object or a JSON file path")
        if template:
            # Never inherit old failures, seed-specific verbal diagnoses, source,
            # instructions or prior model responses from a historical packet.
            for name in ("public_aw_prompt", "public_aw_api"):
                if isinstance(template.get(name), str):
                    request[name] = template[name][:30000]
        if self.task == "put_bottles_dustbin":
            request["motion_parameter_ranges"] = {
                name.removeprefix("assignment:"): {"length": length, "minimum": low, "maximum": high}
                for name, (length, low, high) in _BIN_MOTION_LITERALS.items()
                if name in self.policy["allowed_sites"]}
            constraints = (
                "Only the declared numeric motion assignments may change. Function bodies, imports, guards, "
                "attempt counts and all other assignments must remain semantically unchanged. "
                "A higher grasp target moves grasp and lift absolute targets together; it does not directly "
                "increase the grip-to-lift distance. Check code formulas and report uncertainty.")
        else:
            constraints = (
                "Only allowed_edit_sites may change. Preserve MIN_RISE, lift_and_check and its min_rise argument, "
                "honest failure checks, signatures and fixed imports. GRASP_MULTS has 1..6 values in (0,4], "
                "LIFT_LADDER has 1..6 values in (0,0.25]. Use only the existing qualified helper operations.")
        system = (
            "You are the RoboRSI authoring stage for an AW Python robotics program. " + constraints +
            " Return exactly one valid JSON object with decision='defer', reason containing your actual diagnosis "
            "and uncertainty, and code_proposal containing name='" + self.task +
            "', kind='update', category='program/robotwin', new_code with the COMPLETE changed program, "
            "and rationale explaining the proposed intervention. Escape all string quotes correctly. "
            "If the evidence supports no concrete bounded hypothesis, code_proposal may be null; explain the "
            "specific missing evidence. Do not claim a proposed change works or change an evaluator. "
            "Do not generate SKILL.md, a new harness or tools. No prose outside the JSON object.")
        result = generate_once(Path(self.generator["source"]), request, system, self.generator["model"],
                               output, Path(self.generator["credential_path"]),
                               max_output_tokens=self.generator["max_output_tokens"],
                               timeout_seconds=fixed, execute=True)
        # These are redundant readable snapshots. worker_input.json is always the
        # authoritative packet even if the controller stops before these writes.
        write_json(output / "campaign-authoring-request.json", request)
        (output / "campaign-authoring-system.txt").write_text(system, encoding="utf-8")
        return result

    def _generation_origin(self, folder: Path, parent: Path, record: dict) -> tuple[str, dict]:
        if (record.get("schema") != "robotwin-rsi.roborsi-generation.v1" or
                record.get("model") != self.generator["model"] or record.get("execute") is not True or
                record.get("request_count") != 1 or record.get("application_retries") != 0 or
                record.get("sdk_retries") != 0 or record.get("parent_sha256") != file_hash(parent)):
            raise ValueError("Generation does not belong to this current one-request authoring contract")
        for name, field in (("worker_input.json", "worker_input_sha256"), ("prompt.json", "prompt_sha256"),
                            ("source.json", "source_receipt_sha256"), ("raw_response.txt", "raw_response_sha256")):
            if file_hash(folder / name) != record.get(field):
                raise ValueError("Generation artifact hash mismatch: " + name)
        if record.get("adapter_sha256") != file_hash(Path(__file__).parent / "roborsi_generator.py"):
            raise ValueError("The single-request generation adapter changed")
        payload = read_json(folder / "worker_input.json")
        request = payload.get("request", {})
        if (Path(payload.get("source", "")).resolve() != Path(self.generator["source"]).resolve() or
                payload.get("model") != self.generator["model"] or payload.get("execute") is not True or
                payload.get("max_output_tokens") != self.generator["max_output_tokens"] or
                payload.get("timeout_seconds") != float(self.generator["timeout_seconds"]) or
                record.get("max_output_tokens") != self.generator["max_output_tokens"] or
                request.get("kind") != "code_revision_request" or request.get("name") != self.task or
                request.get("native_source_sha256") != file_hash(parent) or
                request.get("native_source", "").encode("utf-8") != parent.read_bytes() or
                record.get("request_sha256") != _hash_json(request) or
                record.get("base_system_sha256") != hashlib.sha256(payload.get("base_system", "").encode("utf-8")).hexdigest()):
            raise ValueError("Worker input does not match the frozen authoring request")
        readable = folder / "campaign-authoring-request.json"
        if readable.exists() and read_json(readable) != request:
            raise ValueError("Readable request and actual worker request disagree")
        prompt = read_json(folder / "prompt.json")
        messages = prompt.get("messages", [])
        if (prompt.get("model") != self.generator["model"] or prompt.get("tools") != [] or
                prompt.get("tool_choice") != "none" or prompt.get("thinking_budget") != 0 or
                len(messages) != 2 or messages[0].get("role") != "system" or
                messages[1].get("role") != "user" or _strict(messages[1].get("content", "")) != request):
            raise ValueError("Actual prompt differs from the declared one-request input")
        source_receipt = read_json(folder / "source.json")
        modules = source_receipt.get("modules", {})
        if not modules or source_receipt.get("loaded_sources_sha256") != _hash_json(modules):
            raise ValueError("Missing or inconsistent imported source receipt")
        source = Path(self.generator["source"]).resolve()
        for item in modules.values():
            path = Path(item["path"]).resolve()
            if not path.is_relative_to(source) or file_hash(path) != item["sha256"]:
                raise ValueError("An imported RoboRSI source is changed or outside the configured checkout")
        transport = record.get("transport", {})
        if (transport.get("returned") is not True or transport.get("choice_count") != 1 or
                transport.get("finish_reason") != "stop" or transport.get("has_tool_calls") is not False or
                not transport.get("usage") or any(type(value) is not int or value < 0
                    for value in transport["usage"].values())):
            raise ValueError("No single complete non-tool response and usage receipt")
        if file_hash(folder / "wire_request.json") != transport.get("wire_request_sha256"):
            raise ValueError("Actual wire request hash mismatch")
        wire = read_json(folder / "wire_request.json")
        if (wire.get("messages") != messages or wire.get("model") != self.generator["model"].split("/", 1)[1] or
                wire.get("tools") or wire.get("max_tokens") != self.generator["max_output_tokens"]):
            raise ValueError("Actual wire request changed model, messages, output budget or tools")
        started = read_json(folder / "request_started.json")
        if (started.get("request_count") != 1 or started.get("model") != wire["model"] or
                started.get("sdk_retries") != 0 or started.get("application_retries") != 0 or
                started.get("max_output_tokens") != self.generator["max_output_tokens"]):
            raise ValueError("No consistent single-request boundary receipt")
        raw = (folder / "raw_response.txt").read_bytes().decode("utf-8")
        choices = read_json(folder / "provider_response.json").get("choices", [])
        if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError("Provider did not return exactly one complete response")
        choice = choices[0]
        message = choice.get("message")
        if isinstance(message, dict):
            content, tools = message.get("content"), message.get("tool_calls")
        else:
            # The generator's test/SDK compatibility receipt uses this shape.
            content, tools = choice.get("content"), choice.get("has_tool_calls")
        if content != raw or tools:
            raise ValueError("Raw response differs from provider content or includes tool calls")
        return raw, payload

    def candidate(self, generation_dir: Path, parent: Path) -> dict:
        """Re-read candidate provenance. Never retry a request or change code."""
        folder, parent = Path(generation_dir).resolve(), Path(parent).resolve()
        try:
            record = read_json(folder / "generation.json")
            if record.get("outcome_unknown") is True or "unknown" in str(record.get("status", "")):
                return {"status": "unknown", "reason": "Model request outcome is unknown; no automatic retry"}
            if record.get("status") in {"starting", "source_changed", "artifact_failed"}:
                return {"status": "unknown", "reason": "Generation source or artifact outcome is incomplete",
                        "evidence_invalid": True}
            if record.get("status") not in {"generated", "invalid_response"}:
                return {"status": "invalid", "reason": "No generated candidate: " + str(record.get("status"))}
            if (record["status"] == "invalid_response" and
                    (record.get("transport", {}).get("finish_reason") != "stop" or
                     record.get("transport", {}).get("choice_count") != 1 or
                     record.get("transport", {}).get("has_tool_calls") is not False)):
                return {"status": "invalid", "reason": "Truncated, multiple or tool-calling model response"}
            try:
                raw, _ = self._generation_origin(folder, parent, record)
            except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
                return {"status": "unknown", "evidence_invalid": True,
                        "reason": "Generation evidence binding failed: " + str(error)}
            recovered = False
            try:
                parsed = _strict(raw)
            except json.JSONDecodeError:
                if (record.get("status") != "invalid_response" or record.get("error_type") != "JSONDecodeError" or
                        self.generator.get("allow_response_recovery", True) is not True):
                    raise ValueError("Malformed JSON has no qualified recovery")
                proposal = extract_code_proposal(raw)
                recovered = True
            else:
                if (record.get("status") != "generated" or not isinstance(parsed, dict) or
                        set(parsed) != {"decision", "reason", "code_proposal"} or
                        parsed.get("decision") != "defer" or not isinstance(parsed.get("reason"), str)):
                    raise ValueError("Response is not a successful authoring contract")
                proposal = parsed.get("code_proposal")
            fields = {"name", "kind", "category", "new_code", "rationale"}
            if (not isinstance(proposal, dict) or set(proposal) != fields or
                    proposal.get("name") != self.task or proposal.get("kind") not in {"new", "update"} or
                    proposal.get("category") != "program/robotwin" or
                    any(not isinstance(proposal[key], str) or not proposal[key].strip() for key in fields)):
                raise ValueError("No unique complete proposal for the configured task")
            code = proposal["new_code"].encode("utf-8")
            compile(code, "<campaign-model-candidate>", "exec", dont_inherit=True)
            if ast.dump(ast.parse(code)) == ast.dump(ast.parse(parent.read_bytes())):
                raise ValueError("The candidate is an unchanged parent echo")
            if recovered:
                target = folder / "recovery"
                if not target.exists():
                    materialize_recovered_candidate(folder / "raw_response.txt", parent, self.policy, target)
                receipt = read_json(target / "recovery.json")
                program = target / "candidate.py"
                if (receipt.get("raw_sha256") != file_hash(folder / "raw_response.txt") or
                        receipt.get("parent_sha256") != file_hash(parent) or
                        receipt.get("candidate_sha256") != hashlib.sha256(code).hexdigest() or
                        receipt.get("policy_sha256") != _hash_json(self.policy) or
                        receipt.get("original_generation_record_untouched") is not True or
                        read_json(target / "proposal.json") != proposal):
                    return {"status": "unknown", "evidence_invalid": True,
                            "reason": "Recovery receipt does not match original model code"}
            else:
                program = folder / "candidate.py"
                if record.get("candidate_sha256") != hashlib.sha256(code).hexdigest():
                    return {"status": "unknown", "evidence_invalid": True,
                            "reason": "Generated candidate receipt disagrees with exact model code"}
            if program.read_bytes() != code:
                return {"status": "unknown", "evidence_invalid": True,
                        "reason": "Candidate is not the exact original model-authored code"}
            review = self.review(parent, program)
            if not review["passed"]:
                return {"status": "invalid", "reason": "Candidate violates the frozen edit policy", "review": review}
            return {"status": "candidate", "program": str(program), "program_sha256": file_hash(program),
                    "recovered": recovered, "original_generation_status": record["status"], "review": review}
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, SyntaxError, OverflowError) as error:
            return {"status": "invalid", "reason": str(error), "error_type": type(error).__name__}
