"""Invented outcomes to exercise the real controller; no model or physics."""
from pathlib import Path
import re

from .io_utils import file_hash, read_json, write_json


def _version(path):
    match = re.fullmatch(r"VALUE = (\d+)\n", Path(path).read_text(encoding="utf-8"))
    if not match:
        raise ValueError("Not a fixture program")
    return int(match.group(1))


class DemoBackend:
    kind = "fixture"

    def identity(self):
        return {"kind": "fixture", "version": 1, "source_sha256": file_hash(Path(__file__))}

    def admit(self):
        return {"available": True, "fixture": True, "note": "No GPU queried"}

    def trial(self, program, seed, output, timeout_seconds):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        version = _version(program)
        success = seed in (1, 4) or version == 2 or (version == 1 and seed == 2)
        (output / "input_program.py").write_bytes(Path(program).read_bytes())
        row = {"schema_version": 1, "task": "adjust_bottle", "seed": seed,
               "program_sha256": file_hash(Path(program)), "evidence_kind": "fixture",
               "status": "completed", "success": success, "returncode": 0,
               "elapsed_seconds": 0.0, "artifact_dir": str(output.resolve()),
               "detail": "Invented outcome; no program execution or simulator"}
        write_json(output / "result.json", row)
        return row

    def audit_trial(self, row):
        folder = Path(row["artifact_dir"])
        if (row != read_json(folder / "result.json") or row["evidence_kind"] != "fixture" or
                file_hash(folder / "input_program.py") != row["program_sha256"]):
            raise ValueError("Fixture receipt changed")
        return {"accepted": True, "fixture": True}

    def audit_pair(self, left, right):
        self.audit_trial(left)
        self.audit_trial(right)
        if left["seed"] != right["seed"]:
            raise ValueError("Unpaired fixture seeds")
        return {"accepted": True, "fixture": True}

    def generate(self, parent, failure, history, regression_seeds, output, timeout_seconds):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        version = 2 if _version(parent) == 1 else 1 if history else 9
        (output / "candidate.py").write_text(f"VALUE = {version}\n", encoding="utf-8")
        record = {"status": "generated", "request_count": 0, "fixture": True,
                  "parent_sha256": file_hash(Path(parent)),
                  "candidate_sha256": file_hash(output / "candidate.py")}
        write_json(output / "fixture-feedback.json", {"failure": failure, "history": history,
                   "regression_seeds": regression_seeds})
        write_json(output / "generation.json", record)
        return record

    def candidate(self, generation_dir, parent):
        folder = Path(generation_dir)
        record = read_json(folder / "generation.json")
        program = folder / "candidate.py"
        if (record["parent_sha256"] != file_hash(Path(parent)) or
                record["candidate_sha256"] != file_hash(program)):
            return {"status": "unknown", "reason": "Fixture source changed"}
        return {"status": "candidate", "program": str(program.resolve()),
                "program_sha256": file_hash(program), "recovered": False}

    def review(self, parent, candidate):
        _version(parent)
        _version(candidate)
        return {"passed": True, "fixture": True}


def demo_config():
    program = Path(__file__).resolve().parents[1] / "examples/campaign/fixture_parent.py"
    return {"schema_version": 1, "task": "adjust_bottle", "parent_program": str(program),
            "parent_sha256": file_hash(program), "search_seeds": [2, 3], "regression_seeds": [1, 4],
            "initial_evidence": [], "runner": {"timeout_seconds": 5},
            "generator": {"timeout_seconds": 1}, "review": {},
            "budget": {"max_model_calls": 3, "max_trials": 25, "max_rounds": 2,
                       "max_attempts_per_round": 2, "max_wall_seconds": 3600}}
