"""Fail-closed adapter for the pinned AW-0 fixed-program RoboTwin runner.

Only Python's standard library is imported. Importing this module does not load
models, import a simulator, start services, or query an LLM.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any

from .runtime import SCENE_RECEIPT_SCHEMA, SCENE_RECEIPT_SOURCE


AW0_REVISION = "7ad228bebb897bf01705cc10171e1d88cf5e9b22"
REPLAY_SCRIPT = Path("codegen/sim/iterate/scripts/replay_trial.py")
DEFAULT_CONFIG = "codegen/sim/iterate/configs/priv_clean.yaml"
_TRIAL_NAME = re.compile(
    r"trial_(\d+)_sandboxrc_(-?\d+)_reward_(-?\d+(?:\.\d+)?)_taskcompleted_([01])\Z"
)
_ENVIRONMENT_DEFECT = re.compile(
    r"^\[robotwin\] [A-Za-z][A-Za-z0-9_]*: check_success\(\) raised "
    r".* -> reward 0 \(environment defect, not the program\)\s*$"
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repository(config: dict) -> Path:
    if not config.get("repository"):
        raise ValueError("runner.repository is not configured")
    return Path(config["repository"]).expanduser().resolve()


def _config_path(config: dict, repository: Path) -> Path:
    relative = Path(config.get("config_path") or DEFAULT_CONFIG)
    if relative.is_absolute():
        raise ValueError("runner.config_path must be relative to the AW-0 repository")
    path = (repository / relative).resolve()
    if not path.is_relative_to(repository):
        raise ValueError("runner.config_path must stay inside the AW-0 repository")
    return path


def _backend_paths(config: dict) -> list[Path]:
    files = config.get("backend_files", [])
    if not isinstance(files, list) or any(not isinstance(item, str) or not item for item in files):
        raise ValueError("backend_files must be a list of absolute file path strings")
    paths = []
    for item in files:
        path = Path(item)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("Every backend_files entry must name an existing absolute file")
        paths.append(path.resolve())
    return sorted(set(paths), key=str)


def _canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _backend_fingerprint(config: dict) -> str:
    """Identify declared execution inputs, excluding program/seed/output paths.

    This detects accidental backend changes, not forged receipts or changes to
    undeclared dependencies. Only the digest is persisted; environment values
    and this intermediate identity stay in memory.
    """
    repository = _repository(config)
    config_path = _config_path(config, repository)
    python_path = Path(config["python"]).expanduser().resolve()
    identity = {
        "schema": "robotwin-rsi.backend.v1", "upstream_revision": AW0_REVISION,
        "repository": str(repository), "kind": config.get("kind", "aw0_replay"),
        "config": {"path": str(config_path), "sha256": _sha(config_path)},
        "python": {"path": str(python_path), "sha256": _sha(python_path)},
        "environment_sha256": _canonical_sha(config.get("environment", {})),
        "timeout_seconds": float(config.get("timeout_seconds", 600)),
        "require_scene_seed": config.get("require_scene_seed", False),
        "scene_seed_source": config.get("scene_seed_source", "episode_manifest"),
        "record_physical_state": config.get("record_physical_state", False),
        "backend_files": [{"path": str(path), "sha256": _sha(path)}
                          for path in _backend_paths(config)],
    }
    return _canonical_sha(identity)


def build_replay_command(
    runner_config: dict, program: Path, task: str, seed: int, output_dir: Path
) -> list[str]:
    """Build argv only; output_dir is the official script's --output-dir.

    The official runner inserts an ``oracle`` component before its final output
    directory name. ``run_trial`` accounts for that without globbing other runs.
    """
    if runner_config.get("kind", "aw0_replay") != "aw0_replay":
        raise ValueError("Unsupported runner kind")
    if not runner_config.get("python"):
        raise ValueError("runner.python must name the prepared RoboTwin interpreter")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", task):
        raise ValueError("Invalid RoboTwin task name")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    repository = _repository(runner_config)
    return [
        str(Path(runner_config["python"]).expanduser().resolve()),
        str(repository / REPLAY_SCRIPT),
        "--code", str(Path(program).resolve()),
        "--seed", str(seed),
        "--config", str(_config_path(runner_config, repository)),
        "--task", task,
        "--output-dir", Path(output_dir).resolve().as_posix(),
    ]


def doctor(runner_config: dict) -> list[dict]:
    """Cheap file/revision checks, not a claim that simulation is qualified.

    The upstream setup is Linux-oriented. Windows can run this framework's local
    checks and fixture demo; real replay is intentionally not marked ready there.
    """
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("runner_kind", runner_config.get("kind", "aw0_replay") == "aw0_replay", "Expected aw0_replay")
    add("host_platform", os.name == "posix", "Real upstream replay requires a prepared Linux host; Windows is fixture-only")
    python = runner_config.get("python")
    add("python", bool(python) and Path(python).expanduser().is_file(), "Configure the existing RoboTwin Python; this adapter installs nothing")
    try:
        repository = _repository(runner_config)
        add("repository", repository.is_dir(), str(repository))
        add("replay_script", (repository / REPLAY_SCRIPT).is_file(), str(repository / REPLAY_SCRIPT))
        config_path = _config_path(runner_config, repository)
        add("config_path", config_path.is_file(), str(config_path))
        if repository.is_dir():
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository,
                capture_output=True, text=True, timeout=10, check=False,
            )
            add("revision", revision.returncode == 0 and revision.stdout.strip() == AW0_REVISION,
                "Parser qualified by source inspection for " + AW0_REVISION)
            clean = subprocess.run(
                ["git", "diff", "--quiet", "HEAD", "--", "codegen/sim"], cwd=repository,
                capture_output=True, text=True, timeout=10, check=False,
            )
            add("tracked_runner_sources", clean.returncode == 0, "Tracked codegen/sim files must match the pinned revision")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        add("repository_setup", False, str(exc))
    env = runner_config.get("environment", {})
    add("environment", isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
        "Optional environment values must be strings; prepare site paths as documented upstream")
    try:
        _backend_paths(runner_config)
        add("backend_files", True, "Optional backend files are existing absolute paths")
    except (ValueError, OSError) as exc:
        add("backend_files", False, str(exc))
    add("record_physical_state", type(runner_config.get("record_physical_state", False)) is bool,
        "record_physical_state must be boolean; true assigns a per-trial diagnostic log")
    add("require_scene_seed", type(runner_config.get("require_scene_seed", False)) is bool,
        "require_scene_seed must be boolean; true requires recorded scene identity")
    add("scene_seed_source", runner_config.get("scene_seed_source", "episode_manifest") in ("episode_manifest", "reset_receipt"),
        "Scene identity must come from episode_manifest or reset_receipt")
    try:
        timeout = float(runner_config.get("timeout_seconds", 600))
        add("timeout", math.isfinite(timeout) and timeout > 0, "A finite positive timeout is required")
    except (ValueError, TypeError):
        add("timeout", False, "A finite positive timeout is required")
    return checks


def _normalized_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


def _read_environment_outcome(output_root: Path, program: Path, seed: int) -> dict:
    """Read environment-derived artifacts, never stdout or code_done.

    The upstream dataclass's ``success`` means *code execution* succeeded, not
    task success. We require the final task_completed field and a consistent
    single-trial aggregate, a completion marker, and matching supplied code.
    """
    marker = output_root / "aaa_done_flag" / "aaa_done_flag.txt"
    if not marker.is_file():
        raise ValueError("Official completion marker is absent")
    if _normalized_text(output_root / "oracle_code.py") != _normalized_text(program):
        raise ValueError("Saved oracle code differs from the immutable input program")
    trial_dirs = [p for p in output_root.glob("trial_*") if p.is_dir()]
    if len(trial_dirs) != 1:
        raise ValueError("Expected exactly one final trial directory")
    match = _TRIAL_NAME.fullmatch(trial_dirs[0].name)
    if match is None or int(match[1]) != seed:
        raise ValueError("Trial directory does not match the requested seed/schema")
    sandbox_rc, task_completed = int(match[2]), bool(int(match[4]))
    if not (trial_dirs[0] / "summary.txt").is_file():
        raise ValueError("Final per-trial environment summary is absent")
    summary = (output_root / "summaries.txt").read_text(encoding="utf-8")
    counts = re.findall(r"^Total number of trials: (\d+)\s*$", summary, re.MULTILINE)
    totals = re.findall(
        r"^Code generation success rate / Average reward / Task completed: \s*\n"
        r"([0-9.]+)/(-?[0-9.]+)/(\d+)\s*$", summary, re.MULTILINE,
    )
    if counts != ["1"] or len(totals) != 1:
        raise ValueError("Final aggregate is missing or is not a single trial")
    execution_rate, _reward, completed_count = totals[0]
    if completed_count not in ("0", "1") or int(completed_count) != int(task_completed):
        raise ValueError("Final aggregate and environment task-completion fields disagree")
    expected_execution_rate = 1.0 if sandbox_rc == 0 else 0.0
    if float(execution_rate) != expected_execution_rate:
        raise ValueError("Final aggregate and program execution status disagree")
    if sandbox_rc != 0 and task_completed:
        raise ValueError("Task success accompanied by a program error cannot promote this candidate")
    return {
        "success": task_completed,
        "environment_summary": str(trial_dirs[0] / "summary.txt"),
        "aggregate_summary": str(output_root / "summaries.txt"),
        "sandbox_rc": sandbox_rc,
        "program_error": sandbox_rc != 0,
    }


def _read_scene_seed(output_dir: Path, task: str, seed: int, success: bool,
                     source: str = "episode_manifest") -> dict:
    """Bind the requested trial to the scene actually recorded by upstream.

    The constructor may also finalize an initial seed-0 episode. Only the exact
    requested task/seed is relevant, but duplicate matching records are rejected.
    The pinned upstream can shift an unstable reset by at most 19 seeds.
    """
    if source == "reset_receipt":
        return _read_reset_receipt(output_dir, task, seed)
    if source != "episode_manifest":
        raise ValueError("Unsupported scene seed source")
    manifest = output_dir / "episode_data" / "manifest.jsonl"
    matches = []
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Scene manifest records must be objects")
            if record.get("seed") == seed and record.get("task_name") == task:
                matches.append(record)
    if len(matches) != 1:
        raise ValueError("Expected exactly one scene manifest record for the requested task/seed")
    record = matches[0]
    if type(record.get("seed")) is not int or type(record.get("ep_num")) is not int or record["ep_num"] != seed:
        raise ValueError("Scene manifest episode identity is invalid")
    scene_seed = record.get("scene_seed")
    if type(scene_seed) is not int or not seed <= scene_seed < seed + 20:
        raise ValueError("Scene manifest seed is outside the pinned reset retry range")
    if type(record.get("success")) is not bool or record["success"] != success:
        raise ValueError("Scene manifest success disagrees with final task-completion evidence")
    task_config = record.get("task_config")
    if not isinstance(task_config, str) or not task_config.strip():
        raise ValueError("Scene manifest task configuration is absent or invalid")
    return {"scene_seed": scene_seed, "scene_manifest": str(manifest), "scene_seed_source": source,
            "scene_task_config": task_config}


def _read_reset_receipt(output_dir: Path, task: str, seed: int) -> dict:
    log_path = output_dir / "scene_resets.jsonl"
    matches = []
    with log_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if (not isinstance(record, dict) or record.get("schema") != SCENE_RECEIPT_SCHEMA
                    or record.get("source") != SCENE_RECEIPT_SOURCE
                    or record.get("event") != "reset_completed"):
                raise ValueError("Unrecognized reset receipt schema/source/event")
            recorded_seed, scene_seed = record.get("seed"), record.get("scene_seed")
            if (type(recorded_seed) is not int or recorded_seed < 0
                    or type(scene_seed) is not int or not recorded_seed <= scene_seed < recorded_seed + 20):
                raise ValueError("Reset receipt has invalid requested/actual scene seeds")
            if (not isinstance(record.get("task_name"), str) or not record["task_name"]
                    or not isinstance(record.get("task_config"), str) or not record["task_config"]):
                raise ValueError("Reset receipt has invalid task identity")
            if recorded_seed == seed and record["task_name"] == task:
                matches.append(record)
    if len(matches) != 1:
        raise ValueError("Expected exactly one reset receipt for the requested task/seed")
    record = matches[0]
    return {"scene_seed": record["scene_seed"], "scene_manifest": str(log_path),
            "scene_seed_source": "reset_receipt", "scene_task_config": record["task_config"]}


def _terminate_owned_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=2)
        except (OSError, subprocess.SubprocessError):
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def run_trial(
    runner_config: dict, program: Path, task: str, seed: int, output_dir: Path
) -> dict:
    """Execute one fixed program in a new directory and preserve raw evidence.

    A nonzero exit or timeout cannot be rescued by a previously written success
    artifact. Missing or inconsistent final evidence produces success=None.
    """
    started = time.monotonic()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = output_dir / "input_program.py"
    snapshot.write_bytes(Path(program).read_bytes())
    digest = _sha(snapshot)
    result: dict[str, Any] = {
        "schema_version": 1, "task": task, "seed": seed,
        "program_sha256": digest, "evidence_kind": "robotwin",
        "status": "unavailable", "success": None, "elapsed_seconds": 0.0,
        "command": [], "returncode": None, "artifact_dir": str(output_dir),
        "detail": "", "upstream_revision": AW0_REVISION,
        "scene_seed": None, "backend_fingerprint": None,
    }
    process = None
    try:
        checks = doctor(runner_config)
        _write_json(output_dir / "preflight.json", checks)
        failures = [check["name"] for check in checks if not check["ok"]]
        if failures:
            result["detail"] = "Runner unavailable: " + ", ".join(failures)
            return result
        result["backend_fingerprint"] = _backend_fingerprint(runner_config)
        requested_root = output_dir / "upstream" / "replay"
        actual_root = requested_root.parent / "oracle" / requested_root.name
        argv = build_replay_command(runner_config, snapshot, task, seed, requested_root)
        result["command"] = argv
        _write_json(output_dir / "command.json", argv)
        repository = _repository(runner_config)
        env = os.environ.copy()
        env.update(runner_config.get("environment", {}))
        sim_root = str(repository / "codegen" / "sim")
        env["PYTHONPATH"] = sim_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["CODEGEN_SIM_ROOT"] = sim_root
        env["CAPX_SIM_ROOT"] = sim_root
        env["PYTHONUNBUFFERED"] = "1"
        if runner_config.get("record_physical_state", False):
            env["RSI_STATE_LOG"] = str(output_dir / "environment_state.jsonl")
        if runner_config.get("require_scene_seed", False):
            # Override caller values so trials cannot share scene evidence.
            if runner_config.get("scene_seed_source", "episode_manifest") == "reset_receipt":
                env["RSI_SCENE_LOG"] = str(output_dir / "scene_resets.jsonl")
            else:
                # Legacy recording YAML: save_episode_data: true and
                # save_dir: ${oc.env:RSI_EPISODE_DIR}.
                env["RSI_EPISODE_DIR"] = str(output_dir / "episode_data")
        popen_options: dict[str, Any] = {"start_new_session": True} if os.name != "nt" else {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
        }
        with (output_dir / "stdout.log").open("wb") as stdout, (output_dir / "stderr.log").open("wb") as stderr:
            process = subprocess.Popen(argv, cwd=sim_root, env=env, stdout=stdout, stderr=stderr,
                                       shell=False, **popen_options)
            try:
                result["returncode"] = process.wait(timeout=float(runner_config.get("timeout_seconds", 600)))
            except subprocess.TimeoutExpired:
                _terminate_owned_process_tree(process)
                result.update(status="timeout", detail="Owned replay process exceeded its time budget", returncode=process.returncode)
                return result
        if result["returncode"] != 0:
            result.update(status="error", detail="Replay process exited unsuccessfully; no outcome is accepted")
            return result
        # The pinned simulator catches check_success() exceptions and emits a
        # diagnostic before returning False. That False is missing environment
        # evidence, not a valid task failure. stderr can only veto an outcome;
        # stdout/stderr never establish success.
        with (output_dir / "stderr.log").open(encoding="utf-8", errors="replace") as stream:
            if any(_ENVIRONMENT_DEFECT.fullmatch(line.rstrip("\r\n")) for line in stream):
                result.update(status="error", detail="Environment check_success() raised; task outcome is unknown")
                return result
        if _sha(snapshot) != digest:
            raise ValueError("Input program changed during execution")
        outcome = _read_environment_outcome(actual_root, snapshot, seed)
        if runner_config.get("require_scene_seed", False):
            outcome.update(_read_scene_seed(output_dir, task, seed, outcome["success"],
                                           runner_config.get("scene_seed_source", "episode_manifest")))
        result.update(outcome)
        result.update(status="completed", detail="Accepted final environment task_completed evidence")
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        result.update(status="error", success=None, detail=f"{type(exc).__name__}: {exc}")
        if process is not None and process.poll() is None:
            _terminate_owned_process_tree(process)
    except KeyboardInterrupt:
        result.update(status="error", success=None, detail="Replay interrupted by the caller")
        if process is not None and process.poll() is None:
            _terminate_owned_process_tree(process)
        raise
    finally:
        if result["backend_fingerprint"] is not None:
            try:
                if _backend_fingerprint(runner_config) != result["backend_fingerprint"]:
                    result.update(status="error", success=None,
                                  detail="Backend identity changed during execution; task outcome is unknown")
            except (OSError, ValueError, TypeError) as exc:
                result.update(status="error", success=None,
                              detail=f"Backend identity could not be rechecked: {type(exc).__name__}: {exc}")
        result["elapsed_seconds"] = time.monotonic() - started
        _write_json(output_dir / "result.json", result)
    return result
