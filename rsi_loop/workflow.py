"""A single-round loop with an explicit boundary for future candidate generators."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import difflib
import re
import shutil
import time
import uuid

from .evidence import promotion_decision, publish_version
from .io_utils import file_hash, read_json, write_json
from .review import review_program
from .selection import assess_coverage, allocate


def load_config(path: Path) -> dict:
    path = path.resolve()
    config = read_json(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported config schema")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("task", "")):
        raise ValueError("Invalid task identifier")
    config["config_path"] = str(path)
    config["config_sha256"] = file_hash(path)
    base = path.parent
    config["parent_program"] = str((base / config["parent_program"]).resolve())
    config["versions_dir"] = str((base / config.get("versions_dir", "../../versions")).resolve())
    candidates = config.get("candidates", [])
    ids = [c["id"] for c in candidates]
    if len(ids) != len(set(ids)) or "parent" in ids:
        raise ValueError("Candidate IDs must be unique and cannot be 'parent'")
    for candidate in candidates:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", candidate["id"]):
            raise ValueError("Invalid candidate identifier")
        candidate["program"] = str((base / candidate["program"]).resolve())
    for field in ("selection_seeds", "regression_seeds"):
        seeds = config["validation"][field]
        if (not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(seeds) != len(set(seeds))):
            raise ValueError(f"{field} must contain unique nonnegative integer seeds")
    if set(config["validation"]["selection_seeds"]) & set(config["validation"]["regression_seeds"]):
        raise ValueError("Selection and regression seeds overlap")
    runner = config["runner"]
    for key in ("repository", "python"):
        if runner.get(key):
            runner[key] = str((base / runner[key]).resolve())
    return config


def prepare(config: dict, output: Path, *, fixture_prediction: bool = False) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    parent_path = Path(config["parent_program"])
    parent_hash = file_hash(parent_path)
    if config.get("parent_sha256") != parent_hash:
        raise ValueError("Parent SHA256 changed; review/update the manifest explicitly")
    programs = output / "programs"
    programs.mkdir()
    parent_snapshot = programs / "parent.py"
    shutil.copyfile(parent_path, parent_snapshot)
    if file_hash(parent_snapshot) != parent_hash:
        raise ValueError("Parent changed during snapshot")
    accepted, rejected, coverage, scores = [], [], {}, {}
    seen_hashes = set()
    for candidate in config["candidates"]:
        snapshot = programs / (candidate["id"] + ".py")
        shutil.copyfile(candidate["program"], snapshot)
        sha = file_hash(snapshot)
        review = review_program(parent_snapshot, snapshot, config["review"])
        if sha in seen_hashes:
            review = {"passed": False, "changed_sites": review["changed_sites"],
                      "reasons": ["Duplicate candidate program hash; no extra validation slot"]}
        if review["passed"]:
            seen_hashes.add(sha)
        record = {**candidate, "program": str(snapshot), "program_sha256": sha,
                  "task": config["task"], "parent_sha256": parent_hash,
                  "edit_sites": review["changed_sites"], "review": review}
        diff = difflib.unified_diff(parent_snapshot.read_text(encoding="utf-8").splitlines(True),
                                    snapshot.read_text(encoding="utf-8").splitlines(True),
                                    fromfile="parent.py", tofile=candidate["id"] + ".py")
        (programs / (candidate["id"] + ".diff")).write_text("".join(diff), encoding="utf-8")
        if not review["passed"]:
            rejected.append(record)
            continue
        accepted.append(record)
        evidence = None
        if fixture_prediction:
            # Synthetic routing evidence tests the control flow, not robot behavior.
            recovery = candidate["id"] == "refresh_retry_axis"
            evidence = {"kind": "fixture", "program_sha256": sha, "task": config["task"],
                        "action_semantics_verified": True, "planner_isolated": True,
                        "prefix_changed": not recovery, "required_event": "bottle_lifted",
                        "events_within_horizon": ["bottle_lifted"],
                        "effect_after_feedback": recovery, "frame_visible": True}
            if not recovery:
                scores[candidate["id"]] = 0.8 if candidate["id"] == "grasp_nearer" else 0.4
        coverage[candidate["id"]] = assess_coverage(
            record, evidence, backend_qualified=fixture_prediction, allow_fixture=fixture_prediction)
    allocation = allocate(accepted, coverage, scores,
                          config["selection"]["candidate_budget"],
                          config["selection"].get("reserved_uncovered", 1))
    plan = {"schema_version": 1, "run_id": uuid.uuid4().hex,
            "task": config["task"], "parent_sha256": parent_hash,
            "parent_program": str(parent_snapshot), "candidates": accepted,
            "rejected": rejected, "coverage": coverage, "scores": scores,
            "allocation": allocation,
            "evidence_kind": "fixture" if fixture_prediction else "none",
            "prediction_status": "synthetic_demo_only" if fixture_prediction else "disabled_unqualified",
            "prediction_note": "DW05/Robometer adapters are not connected; no real scores produced",
            "created_at": datetime.now(timezone.utc).isoformat()}
    write_json(output / "plan.json", plan)
    request = {"task": config["task"], "parent_sha256": parent_hash,
               "allowed_sites": config["review"]["allowed_sites"],
               "instruction": "Diagnose from actual trial evidence. Propose full candidate source files; do not edit task success criteria or MIN_RISE. Bind proposals to this parent hash.",
               "generator_status": "manual_or_external; no LLM was called",
               "real_failure_evidence": None}
    write_json(output / "proposal_request.json", request)
    return plan


def _fixture_trial(program: Path, task: str, seed: int, output: Path, name: str) -> dict:
    """Deliberately invented outcomes. Never execute candidate Python or physics."""
    output.mkdir(parents=True, exist_ok=False)
    success = seed != 0 or name == "refresh_retry_axis"
    result = {"schema_version": 1, "task": task, "seed": seed,
              "program_sha256": file_hash(program), "evidence_kind": "fixture",
              "status": "completed", "success": success, "returncode": 0,
              "elapsed_seconds": 0.0, "command": [], "artifact_dir": str(output.resolve()),
              "detail": "Synthetic fixture outcome. No RoboTwin, model, or candidate code execution."}
    write_json(output / "trial.json", result)
    return result


def run_round(config: dict, output: Path, *, demo: bool = False, publish: bool = False) -> dict:
    if demo and publish:
        raise ValueError("Fixture mode cannot publish")
    if not demo:
        from .runner import doctor
        checks = doctor(config["runner"])
        if any(not item.get("ok", False) for item in checks):
            raise ValueError("Runner preflight failed: " + str(checks))
    started = time.monotonic()
    plan = prepare(config, output, fixture_prediction=demo)
    by_id = {c["id"]: c for c in plan["candidates"]}
    parent_path = Path(plan["parent_program"])
    validation = config["validation"]
    selection_seeds = validation["selection_seeds"]
    regression_seeds = validation["regression_seeds"]
    trials = []
    def stopped(reason: str) -> dict:
        report = {"schema_version": 1, "demo_only": demo, "task": config["task"],
                  "parent_sha256": plan["parent_sha256"], "status": "stopped",
                  "reason": reason, "decisions": {}, "winner": None, "published": False,
                  "selected": plan["allocation"]["selected"],
                  "unvalidated": [c["id"] for c in plan["candidates"]],
                  "trial_count": len(trials), "elapsed_seconds": time.monotonic() - started}
        write_json(output / "report.json", report)
        return report
    if not plan["allocation"]["selected"]:
        return stopped("No accepted candidates or no screening budget; no environment trials started")
    def trial(name: str, program: Path, seed: int, phase: str) -> dict:
        destination = output / "trials" / name / f"{phase}-seed-{seed}"
        if demo:
            result = _fixture_trial(program, config["task"], seed, destination, name)
        else:
            from .runner import run_trial
            result = run_trial(config["runner"], program, config["task"], seed, destination)
        result["phase"] = phase
        trials.append(result)
        write_json(output / "trials.json", {"trials": trials, "demo": demo})
        return result
    # Baseline and publication regressions are explicitly outside selection quota.
    parents = []
    for phase, seeds in (("selection", selection_seeds), ("regression", regression_seeds)):
        for seed in seeds:
            result = trial("parent", parent_path, seed, phase)
            parents.append(result)
            if (result["status"] != "completed" or type(result["success"]) is not bool
                    or result.get("returncode") != 0
                    or result.get("program_sha256") != plan["parent_sha256"]):
                return stopped("Parent evidence incomplete; candidate execution stopped")
    decisions = {}
    for name in plan["allocation"]["selected"]:
        candidate = by_id[name]
        path = Path(candidate["program"])
        own_trials = [trial(name, path, seed, "selection") for seed in selection_seeds]
        good_evidence = all(t["status"] == "completed" and type(t["success"]) is bool
                            for t in parents + own_trials)
        parent_count = sum(t["success"] is True for t in parents if t["phase"] == "selection")
        candidate_count = sum(t["success"] is True for t in own_trials)
        if good_evidence and candidate_count > parent_count:
            own_trials.extend(trial(name, path, seed, "regression") for seed in regression_seeds)
            decision = promotion_decision(plan["parent_sha256"], candidate["program_sha256"],
                                          config["task"], parents + own_trials,
                                          selection_seeds, regression_seeds, allow_fixture=demo)
        else:
            decision = {"eligible": False, "reasons": ["No improvement or incomplete selection evidence"],
                        "regression_status": "not_run"}
        if file_hash(path) != candidate["program_sha256"]:
            decision = {"eligible": False, "reasons": ["Candidate changed after review"]}
        decisions[name] = decision
    eligible = [name for name, decision in decisions.items() if decision["eligible"]]
    # Deterministic tie-breaking: gain, then original validation order.
    winner = max(eligible, key=lambda name: decisions[name].get("selection_success_gain", 0), default=None)
    publication = None
    if winner and publish:
        candidate = by_id[winner]
        evidence = [t for t in trials if t["program_sha256"] in
                    {plan["parent_sha256"], candidate["program_sha256"]}]
        publication = publish_version(Path(config["versions_dir"]), Path(candidate["program"]),
                                      plan["parent_sha256"], config["task"], evidence,
                                      selection_seeds, regression_seeds, plan["run_id"])
    report = {"schema_version": 1, "run_id": plan["run_id"], "demo_only": demo, "task": config["task"],
              "parent_sha256": plan["parent_sha256"], "decisions": decisions,
              "selected": plan["allocation"]["selected"],
              "unvalidated": plan["allocation"]["deferred"],
              "winner": winner, "published": publication is not None,
              "publication": publication, "trial_count": len(trials),
              "elapsed_seconds": time.monotonic() - started,
              "next_action": "Use a validated version as the next explicit parent; collect new real failure evidence",
              "limitation": "Fixture outcomes are invented; real-run decisions apply only to configured development cases"}
    write_json(output / "report.json", report)
    request = read_json(output / "proposal_request.json")
    request["real_failure_evidence"] = None if demo else str((output / "trials.json").resolve())
    write_json(output / "proposal_request.json", request)
    return report
