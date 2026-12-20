"""Recoverable local publication for the bounded campaign controller.

The campaign uses its own registry by default. The operating-system lock below
coordinates this writer, but the historical ``publish_version`` writer uses a
different lock protocol. Do not run both writers against one registry at once.
This is a trusted-research consistency boundary, not a hostile-code sandbox.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Callable

from .evidence import promotion_decision
from .io_utils import file_hash, write_json


_SCHEMA = "robotwin-rsi.campaign-publication.v1"
_HASH = re.compile(r"[a-f0-9]{64}\Z")


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _unique_pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("Duplicate registry JSON key: " + key)
        value[key] = item
    return value


def _nonfinite(value):
    raise ValueError("Non-finite registry JSON: " + value)


def _read(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError("Registry file must not be a symlink: " + str(path))
    value = json.loads(path.read_text(encoding="utf-8"),
                       object_pairs_hook=_unique_pairs, parse_constant=_nonfinite)
    if not isinstance(value, dict):
        raise ValueError("Expected registry JSON object: " + str(path))
    return value


def _same_file(path: Path, expected: dict) -> None:
    if _json_bytes(_read(path)) != _json_bytes(expected):
        raise ValueError("Existing registry file differs: " + path.name)


@contextmanager
def _registry_lock(task_dir: Path):
    """Nonblocking OS lock; process death releases it without deleting a file."""
    path = task_dir / ".campaign-publish.lock"
    if path.is_symlink():
        raise ValueError("Registry lock must not be a symlink")
    handle = path.open("a+b")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Campaign registry publication is busy") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Campaign registry publication is busy") from error
        acquired = True
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _write_program(path: Path, source: bytes) -> None:
    if path.is_symlink():
        raise ValueError("Published program must not be a symlink")
    expected = hashlib.sha256(source).hexdigest()
    if path.exists():
        if file_hash(path) != expected:
            raise ValueError("Existing published program differs")
        return
    fd, temporary = tempfile.mkstemp(prefix=".program-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(source)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _active_state(active: Path, parent_hash: str, expected: dict,
                  committed: bool) -> str:
    if not active.exists():
        if committed:
            raise ValueError("Previously committed active version is missing")
        return "parent"
    current = _read(active)
    if _json_bytes(current) == _json_bytes(expected):
        return "candidate"
    if committed:
        raise ValueError("Previously committed active version changed")
    if current.get("program_sha256") != parent_hash:
        raise ValueError("Active parent changed; revalidate against current parent")
    path = current.get("program")
    if (not isinstance(path, str) or not path or not Path(path).is_absolute() or
            not Path(path).is_file() or file_hash(Path(path)) != parent_hash):
        raise ValueError("Active parent program is missing or changed")
    return "parent"


def publish_verified(registry: Path, program: Path, parent_hash: str, task: str,
                     trials: list[dict], selection_seeds: list[int],
                     regression_seeds: list[int], run_id: str, *,
                     audit_pair: Callable[[dict, dict], dict]) -> dict:
    """Audit, prepare and commit one real version, or recover that exact commit.

    Retrying this function never starts a model or simulator. Every invocation
    re-audits raw paired evidence through the supplied real audit function.
    Input changes, stale parents, fixture evidence and inconsistent prepared
    files are rejected. A transaction is prepared before copying any program;
    ``active.json`` is the atomic commit point. ``commit.json`` records that the
    pointer was observed committed, including recovery after process death.
    """
    for value in (task, run_id):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError("Unsafe task or run identifier")
    if not isinstance(parent_hash, str) or not _HASH.fullmatch(parent_hash):
        raise ValueError("Invalid parent SHA256")
    if (not isinstance(selection_seeds, list) or not isinstance(regression_seeds, list) or
            any(type(seed) is not int or seed < 0 for seed in selection_seeds + regression_seeds) or
            len(set(selection_seeds)) != len(selection_seeds) or
            len(set(regression_seeds)) != len(regression_seeds)):
        raise ValueError("Invalid or duplicate publication seeds")
    if not callable(audit_pair):
        raise ValueError("A real paired evidence audit is required")
    program = Path(program).resolve()
    source = program.read_bytes()
    candidate_hash = hashlib.sha256(source).hexdigest()
    frozen_trials = copy.deepcopy(trials)
    decision = promotion_decision(parent_hash, candidate_hash, task, frozen_trials,
                                  selection_seeds, regression_seeds)
    if decision["eligible"] is not True:
        raise ValueError("Publication denied: " + "; ".join(decision["reasons"]))
    indexed = {(row["program_sha256"], row["seed"]): row for row in frozen_trials}

    def audit():
        pairs = []
        for seed in selection_seeds + regression_seeds:
            result = audit_pair(indexed[(parent_hash, seed)], indexed[(candidate_hash, seed)])
            if not isinstance(result, dict) or result.get("accepted") is not True:
                raise ValueError("Paired raw evidence audit did not accept publication")
            pairs.append(result)
        if program.read_bytes() != source:
            raise ValueError("Candidate source changed during publication")
        return pairs

    pairs = audit()
    registry = Path(registry).resolve()
    task_dir = registry / task
    task_dir.mkdir(parents=True, exist_ok=True)
    if task_dir.is_symlink() or not task_dir.resolve().is_relative_to(registry):
        raise ValueError("Invalid registry task directory")
    version_dir = task_dir / f"{candidate_hash[:12]}-{run_id}"
    target = version_dir / "program.py"
    record = {"schema": _SCHEMA, "schema_version": 1, "task": task,
              "program_sha256": candidate_hash, "parent_sha256": parent_hash,
              "program": str(target.resolve()), "decision": decision,
              "trials": frozen_trials, "run_id": run_id, "evidence_kind": "robotwin",
              "selection_seeds": list(selection_seeds),
              "regression_seeds": list(regression_seeds), "paired_audits": pairs}
    pointer = {"program_sha256": candidate_hash,
               "program": str(target.resolve()), "run_id": run_id}
    transaction = {"schema": "robotwin-rsi.campaign-publication-transaction.v1",
                   "input_sha256": _digest({"parent_sha256": parent_hash,
                       "source_program": str(program), "record": record}),
                   "program_sha256": candidate_hash, "evidence_sha256": _digest(record),
                   "active": pointer}
    commit = {"schema": "robotwin-rsi.campaign-publication-commit.v1",
              "transaction_sha256": _digest(transaction), "active": pointer}
    with _registry_lock(task_dir):
        if (task_dir / ".publish.lock").exists():
            raise RuntimeError("Historical publisher lock exists; use a separate campaign registry")
        if version_dir.is_symlink():
            raise ValueError("Registry version must not be a symlink")
        active = task_dir / "active.json"
        for path in (active, target, version_dir / "transaction.json",
                     version_dir / "evidence.json", version_dir / "commit.json"):
            if path.is_symlink():
                raise ValueError("Registry file must not be a symlink: " + path.name)
        committed = (version_dir / "commit.json").exists()
        state = _active_state(active, parent_hash, pointer, committed)
        if version_dir.exists():
            unexpected = [path.name for path in version_dir.iterdir()
                          if path.name not in {"transaction.json", "program.py", "evidence.json", "commit.json"}
                          and not path.name.startswith((".json-", ".program-"))]
            if unexpected:
                raise ValueError("Unexpected prepared registry files: " + str(unexpected))
        version_dir.mkdir(exist_ok=True)
        transaction_path = version_dir / "transaction.json"
        if transaction_path.exists():
            _same_file(transaction_path, transaction)
        else:
            if state == "candidate" or any((version_dir / name).exists()
                    for name in ("program.py", "evidence.json", "commit.json")):
                raise ValueError("Prepared publication is missing its transaction")
            write_json(transaction_path, transaction)
        if state == "candidate" and not target.exists():
            raise ValueError("Committed publication is missing its program")
        _write_program(target, source)
        evidence = version_dir / "evidence.json"
        if evidence.exists():
            _same_file(evidence, record)
        elif state == "candidate":
            raise ValueError("Committed publication is missing its evidence")
        else:
            write_json(evidence, record)
        if committed:
            _same_file(version_dir / "commit.json", commit)
        if _json_bytes(audit()) != _json_bytes(pairs):
            raise ValueError("Paired evidence changed while preparing publication")
        if file_hash(target) != candidate_hash:
            raise ValueError("Published program changed while preparing publication")
        # Recheck the compare-and-swap condition at the commit point. The lock
        # coordinates campaign writers only; old writers must remain stopped.
        state = _active_state(active, parent_hash, pointer, committed)
        if state != "candidate":
            write_json(active, pointer)
        if not committed:
            write_json(version_dir / "commit.json", commit)
        _same_file(active, pointer)
        _same_file(transaction_path, transaction)
        _same_file(evidence, record)
        _same_file(version_dir / "commit.json", commit)
        if file_hash(target) != candidate_hash:
            raise ValueError("Published program differs after commit")
        return record
