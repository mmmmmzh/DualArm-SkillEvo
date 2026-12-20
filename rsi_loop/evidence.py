"""Promotion depends only on complete, bound environment evidence."""
from __future__ import annotations

from pathlib import Path
import shutil

from .io_utils import file_hash, read_json, write_json
from .runner import AW0_REVISION


def promotion_decision(parent_hash: str, candidate_hash: str, task: str,
                       trials: list[dict], selection_seeds: list[int],
                       regression_seeds: list[int], *, allow_fixture: bool = False) -> dict:
    reasons, indexed = [], {}
    expected_kind = "fixture" if allow_fixture else "robotwin"
    if not selection_seeds or not regression_seeds:
        reasons.append("Both selection and regression seeds are required")
    if set(selection_seeds) & set(regression_seeds):
        reasons.append("Selection and regression seeds must be disjoint")
    if parent_hash == candidate_hash:
        reasons.append("Candidate equals parent")
    requested = set(selection_seeds + regression_seeds)
    for trial in trials:
        key = (trial.get("program_sha256"), trial.get("seed"))
        if key[0] not in {parent_hash, candidate_hash} or key[1] not in requested:
            reasons.append("Unexpected program or seed in promotion evidence")
        if key in indexed:
            reasons.append("Duplicate trial evidence")
        indexed[key] = trial
        if (trial.get("task") != task or trial.get("evidence_kind") != expected_kind
                or trial.get("status") != "completed" or type(trial.get("success")) is not bool
                or trial.get("returncode") != 0):
            reasons.append("Incomplete, failed, or mismatched environment evidence")
    for sha in (parent_hash, candidate_hash):
        for seed in requested:
            if (sha, seed) not in indexed:
                reasons.append(f"Missing trial for {sha[:12]} seed {seed}")
    if reasons:
        return {"eligible": False, "reasons": sorted(set(reasons)), "evidence_kind": expected_kind}
    if not allow_fixture:
        for seed in requested:
            parent_scene = indexed[(parent_hash, seed)].get("scene_seed")
            candidate_scene = indexed[(candidate_hash, seed)].get("scene_seed")
            if (type(parent_scene) is not int or type(candidate_scene) is not int
                    or not seed <= parent_scene < seed + 20
                    or parent_scene != candidate_scene):
                reasons.append(f"Missing or unpaired actual scene seed for requested seed {seed}")
        if reasons:
            return {"eligible": False, "reasons": reasons, "evidence_kind": expected_kind}
        # Reset retries must not turn distinct requested cases into repeated
        # evidence from one actual scene, within or across validation phases.
        scene_requests = {}
        for seed in sorted(requested):
            scene = indexed[(parent_hash, seed)]["scene_seed"]
            if scene in scene_requests:
                reasons.append(f"Actual scene seed {scene} is shared by requested seeds "
                               f"{scene_requests[scene]} and {seed}")
            else:
                scene_requests[scene] = seed
        if reasons:
            return {"eligible": False, "reasons": reasons, "evidence_kind": expected_kind}
        if any(trial.get("upstream_revision") != AW0_REVISION for trial in trials):
            reasons.append("Upstream revision must match the pinned AW-0 revision")
        for field in ("scene_task_config", "backend_fingerprint"):
            values = [trial.get(field) for trial in trials]
            if any(not isinstance(value, str) or not value.strip() for value in values):
                reasons.append(f"Missing or invalid {field} in environment evidence")
            elif len(set(values)) != 1:
                reasons.append(f"Mixed {field} in environment evidence")
        if reasons:
            return {"eligible": False, "reasons": reasons, "evidence_kind": expected_kind}
    def wins(sha, seeds):
        return sum(indexed[(sha, seed)]["success"] for seed in seeds)
    gain = wins(candidate_hash, selection_seeds) - wins(parent_hash, selection_seeds)
    losses = [seed for seed in requested if indexed[(parent_hash, seed)]["success"]
              and not indexed[(candidate_hash, seed)]["success"]]
    if gain <= 0:
        reasons.append("No strict improvement on selection seeds")
    if losses:
        reasons.append(f"Previously successful cases regressed: {sorted(losses)}")
    if not wins(parent_hash, regression_seeds):
        reasons.append("Regression set contains no successful parent case")
    return {"eligible": not reasons, "reasons": reasons, "selection_success_gain": gain,
            "regressed_seeds": sorted(losses), "evidence_kind": expected_kind,
            "scope": "configured development cases only; not a generalization claim"}


def publish_version(registry: Path, program: Path, parent_hash: str, task: str,
                    trials: list[dict], selection_seeds: list[int],
                    regression_seeds: list[int], run_id: str) -> dict:
    """Local publication only. Recompute the gate; never trust a supplied passed flag."""
    import re
    for value in (task, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("Unsafe task or run identifier")
    candidate_hash = file_hash(program)
    decision = promotion_decision(parent_hash, candidate_hash, task, trials,
                                  selection_seeds, regression_seeds)
    if not decision["eligible"]:
        raise ValueError("Publication denied: " + "; ".join(decision["reasons"]))
    task_dir = registry / task
    task_dir.mkdir(parents=True, exist_ok=True)
    active = task_dir / "active.json"
    # An exclusive lock prevents parallel promotions racing the parent check.
    lock = task_dir / ".publish.lock"
    lock_handle = lock.open("x", encoding="utf-8")
    try:
        if active.exists() and read_json(active).get("program_sha256") != parent_hash:
            raise ValueError("Active parent changed; revalidate against current parent")
        version_dir = task_dir / f"{candidate_hash[:12]}-{run_id}"
        version_dir.mkdir(exist_ok=False)
        target = version_dir / "program.py"
        shutil.copyfile(program, target)
        if file_hash(target) != candidate_hash:
            raise ValueError("Program changed while publishing")
        record = {"schema_version": 1, "task": task, "program_sha256": candidate_hash,
                  "parent_sha256": parent_hash, "program": str(target.resolve()),
                  "decision": decision, "trials": trials, "run_id": run_id,
                  "evidence_kind": "robotwin"}
        write_json(version_dir / "evidence.json", record)
        write_json(active, {"program_sha256": candidate_hash,
                            "program": str(target.resolve()), "run_id": run_id})
        return record
    finally:
        lock_handle.close()
        lock.unlink()
