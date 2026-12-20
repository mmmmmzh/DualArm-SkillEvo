"""Budgeted multi-round orchestration; all external effects have durable receipts.

The backend supplies real generation, simulation and evidence audits. A fixture
backend is permitted only in explicit demo mode and never publishes a version.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .evidence import promotion_decision
from .io_utils import file_hash, read_json, write_json


SCHEMA = "robotwin-rsi.campaign.v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   allow_nan=False).encode("utf-8")).hexdigest()


@contextmanager
def campaign_lock(path):
    """Kernel lock is released even if this controller crashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError("Campaign is already running") from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError("Campaign is already running") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class _Stop(Exception):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason


def load_campaign_config(path):
    """Resolve a saved config. Loading never requests a model or simulator."""
    path = Path(path).resolve()
    config = read_json(path)
    base = path.parent
    for field in ("parent_program", "registry"):
        if config.get(field):
            config[field] = str((base / config[field]).resolve())
    for field in ("runner", "review"):
        if isinstance(config.get(field), str):
            config[field] = read_json((base / config[field]).resolve())
    initial = config.get("initial_evidence", [])
    if isinstance(initial, str):
        config["initial_evidence"] = read_json((base / initial).resolve())["trials"]
    generator = config.get("generator", {})
    for field in ("source", "credential_path", "request_template"):
        if isinstance(generator.get(field), str) and generator[field]:
            generator[field] = str((base / generator[field]).resolve())
    return config


def _validate(config, backend, demo):
    import re
    if config.get("schema_version") != 1 or not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("task", "")):
        raise ValueError("Invalid campaign schema/task")
    if backend.kind not in ("robotwin", "fixture") or (backend.kind == "fixture" and not demo):
        raise ValueError("Fixture backend requires explicit demo mode")
    if demo and backend.kind != "fixture":
        raise ValueError("Demo cannot use the real backend")
    parent = Path(config["parent_program"])
    if file_hash(parent) != config["parent_sha256"]:
        raise ValueError("Parent program hash mismatch")
    for name in ("search_seeds", "regression_seeds"):
        values = config[name]
        if (not isinstance(values, list) or not values or len(set(values)) != len(values) or
                any(type(x) is not int or x < 1 for x in values)):
            raise ValueError("Use distinct positive seeds: " + name)
    if set(config["search_seeds"]) & set(config["regression_seeds"]):
        raise ValueError("Initial search and regression seeds overlap")
    budget = config["budget"]
    for name in ("max_model_calls", "max_trials", "max_rounds", "max_attempts_per_round"):
        value = budget[name]
        if type(value) is not int or value < (1 if name in ("max_rounds", "max_attempts_per_round") else 0):
            raise ValueError("Invalid budget: " + name)
    for value in (budget["max_wall_seconds"], config["runner"].get("timeout_seconds", 600),
                  config["generator"].get("timeout_seconds", 240)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid finite time limit")
    if config.get("prediction", {}).get("enabled") or config.get("scoring", {}).get("enabled"):
        raise ValueError("DW05 and Robometer remain disabled for this controller")


def _payload_hashes(path):
    files = {}
    if path.exists():
        for item in sorted(path.rglob("*")):
            if "roborsi_home" in item.parts or "__pycache__" in item.parts:
                continue
            if item.is_symlink():
                raise ValueError("Symlink in operation evidence")
            if item.is_file():
                files[item.relative_to(path).as_posix()] = file_hash(item)
    return files


class _Campaign:
    def __init__(self, config, output, backend, allow_model, demo, now):
        self.config, self.root, self.backend = config, output, backend
        self.allow_model, self.demo, self.now = allow_model, demo, now
        self.protocol = read_json(output / "protocol.json")
        if self.protocol["config"] != config or self.protocol["demo"] != demo:
            raise ValueError("Frozen campaign configuration changed")
        if self.protocol["identity"] != backend.identity():
            raise ValueError("Campaign backend/source fingerprint changed")
        if self.protocol["controller_sha256"] != file_hash(Path(__file__)):
            raise ValueError("Campaign controller changed; create a new campaign")
        self.parent = self.root / "parent.py"
        if file_hash(self.parent) != config["parent_sha256"]:
            raise ValueError("Campaign parent snapshot changed")
        self.cache, self.rounds, self.publications = {}, [], []
        self.fixture_acceptances, self.round_index = 0, 0
        self.initial = read_json(output / "initial-evidence.json")["trials"]
        if _digest(self.initial) != self.protocol["initial_evidence_sha256"]:
            raise ValueError("Initial evidence changed")
        self.model_slots = self.trial_slots = self.observed_calls = 0
        for folder in sorted((output / "actions").glob("*")):
            if (folder / "started.json").exists():
                spec = read_json(folder / "operation.json")
                self.model_slots += int(spec["kind"] == "generate")
                self.trial_slots += int(spec["kind"] == "trial")
                receipt = folder / "complete.json"
                if spec["kind"] == "generate" and receipt.exists():
                    self.observed_calls += read_json(receipt)["result"].get("request_count", 0)
        if (self.model_slots > config["budget"]["max_model_calls"] or
                self.trial_slots > config["budget"]["max_trials"]):
            raise ValueError("Durable budget ledger exceeds frozen limits")

    def report(self, status, reason=""):
        report = {"schema": SCHEMA, "status": status, "reason": reason,
                  "demo_only": self.demo, "published": bool(self.publications) and not self.demo,
                  "fixture_acceptances": self.fixture_acceptances,
                  "imported_trial_count": len(self.initial),
                  "parent_program": str(self.parent.resolve()), "parent_sha256": file_hash(self.parent),
                  "round": self.round_index, "rounds": self.rounds, "publications": self.publications,
                  "budget": {"model_slots_used": self.model_slots, "trial_slots_used": self.trial_slots,
                             "model_requests_observed": self.observed_calls,
                             "limits": self.config["budget"],
                             "wall_seconds": max(0, self.now() - self.protocol["created_at_epoch"])},
                  "disabled": ["DW05", "Robometer"],
                  "scope": "Fixture routing only" if self.demo else "Configured development cases only"}
        write_json(self.root / "report.json", report)
        return report

    def _time(self, required):
        if self.now() + required > self.protocol["deadline_epoch"]:
            raise _Stop("budget_exhausted", "Insufficient remaining wall time for a bounded operation")

    def _assert_head(self):
        if self.protocol["identity"] != self.backend.identity():
            raise ValueError("Backend or controller sources changed during the campaign")
        if self.demo:
            return
        active = self.registry / self.config["task"] / "active.json"
        if active.exists() and read_json(active).get("program_sha256") != file_hash(self.parent):
            raise ValueError("Registry active version changed outside this campaign")

    def effect(self, kind, key, details, invoke, recover=None):
        spec = {"kind": kind, "key": key, "details": details}
        action = self.root / "actions" / (_digest(spec)[:24] + "-" + kind)
        payload = action / "payload"
        if action.exists():
            if read_json(action / "operation.json") != spec:
                raise ValueError("Operation identity collision")
            if (action / "complete.json").exists():
                receipt = read_json(action / "complete.json")
                if (receipt["spec_sha256"] != _digest(spec) or
                        receipt["payload_hashes"] != _payload_hashes(payload) or
                        receipt["result_sha256"] != _digest(receipt["result"])):
                    raise ValueError("Completed operation evidence changed")
                return receipt["result"], payload
            if (action / "started.json").exists():
                if recover is None:
                    raise _Stop("interrupted_unknown", "Unresolved external operation; automatic replay denied")
                result = recover(payload)
                if result is None:
                    raise _Stop("interrupted_unknown", "No complete original receipt; operation will not be repeated")
                return self._complete(action, spec, result), payload
            # No reservation exists, so this directory has had no effect.
        self._assert_head()
        required = (self.config["generator"].get("timeout_seconds", 240) + 60 if kind == "generate" else
                    self.config["runner"].get("timeout_seconds", 600) + 10 if kind == "trial" else 1)
        self._time(required)
        if kind == "generate":
            if not self.allow_model:
                raise _Stop("model_execution_disabled", "Model execution was not enabled; no request sent")
            if self.model_slots >= self.config["budget"]["max_model_calls"]:
                raise _Stop("budget_exhausted", "Model-call budget exhausted")
        if kind == "trial":
            if self.trial_slots >= self.config["budget"]["max_trials"]:
                raise _Stop("budget_exhausted", "Simulation-attempt budget exhausted")
            admission = self.backend.admit()
            admission_dir = self.root / "admissions"
            admission_dir.mkdir(exist_ok=True)
            write_json(admission_dir / f"{len(list(admission_dir.iterdir())):05d}.json", admission)
            if admission.get("available") is not True:
                raise _Stop("resource_unavailable", "GPU admission denied; no trial slot consumed")
            self._time(required)
        action.mkdir(parents=True, exist_ok=True)
        write_json(action / "operation.json", spec)
        # Reservation is persisted before the model/simulator/publication boundary.
        write_json(action / "started.json", {"reserved_at_epoch": self.now(), "spec_sha256": _digest(spec)})
        self.model_slots += int(kind == "generate")
        self.trial_slots += int(kind == "trial")
        self.report("running", kind)
        try:
            result = invoke(payload)
        except Exception as error:
            write_json(action / "error.json", {"error_type": type(error).__name__,
                       "outcome": "unresolved; no automatic external replay"})
            raise
        return self._complete(action, spec, result), payload

    def _complete(self, action, spec, result):
        write_json(action / "complete.json", {"spec_sha256": _digest(spec), "result": result,
                   "result_sha256": _digest(result), "payload_hashes": _payload_hashes(action / "payload")})
        if spec["kind"] == "generate":
            self.observed_calls += result.get("request_count", 0)
        return result

    def checked(self, row, program, seed):
        self.backend.audit_trial(row)
        if (row.get("task") != self.config["task"] or row.get("seed") != seed or
                row.get("program_sha256") != file_hash(program) or
                row.get("evidence_kind") != self.backend.kind or row.get("status") != "completed" or
                type(row.get("success")) is not bool or row.get("returncode") != 0):
            raise ValueError("Incomplete or mismatched trial")
        if not self.demo and row.get("backend_fingerprint") != self.protocol["identity"]["backend_fingerprint"]:
            raise ValueError("Trial backend fingerprint differs")
        return row

    def trial(self, program, seed, role, *, cached=True):
        sha = file_hash(program)
        if cached and (sha, seed) in self.cache:
            return self.checked(self.cache[sha, seed], program, seed)
        key = f"round-{self.round_index}-{role}-{sha}-{seed}"
        def recover(payload):
            path = payload / "result.json"
            return self.checked(read_json(path), program, seed) if path.exists() else None
        row, _ = self.effect("trial", key, {"program_sha256": sha, "seed": seed, "role": role},
                             lambda out: self.backend.trial(program, seed, out,
                                 self.config["runner"].get("timeout_seconds", 600)), recover)
        self.checked(row, program, seed)
        self.cache[sha, seed] = row
        return row

    def _generation(self, failure, history, regressions, attempt):
        parent_sha = file_hash(self.parent)
        def invoke(payload):
            record = self.backend.generate(self.parent, failure, history, regressions, payload,
                                           self.config["generator"].get("timeout_seconds", 240))
            # Complete any exact response recovery before sealing the operation.
            self.backend.candidate(payload, self.parent)
            return record
        def recover(payload):
            path = payload / "generation.json"
            if not path.exists():
                return None
            result = read_json(path)
            if result.get("status") == "starting":
                return None
            self.backend.candidate(payload, self.parent)
            return result
        record, payload = self.effect("generate", f"round-{self.round_index}-attempt-{attempt}",
            {"parent_sha256": parent_sha, "failure": _digest(failure), "history": _digest(history),
             "regressions": regressions},
            invoke, recover)
        candidate = self.backend.candidate(payload, self.parent)
        if record.get("outcome_unknown") or candidate.get("status") == "unknown":
            raise _Stop("generation_unknown", "Request or its evidence is unresolved; automatic retry denied")
        return candidate, payload

    def _publish(self, candidate, parents, own, regressions, attempt):
        sha, parent_sha = file_hash(candidate), file_hash(self.parent)
        selection = [parents[0]["seed"]]
        trials = parents + own
        decision = promotion_decision(parent_sha, sha, self.config["task"], trials, selection,
                                      regressions, allow_fixture=self.demo)
        if not decision["eligible"]:
            raise ValueError("Promotion evidence incomplete: " + str(decision["reasons"]))
        def publish(out):
            out.mkdir(exist_ok=True)
            for left, right in zip(parents, own):
                self.backend.audit_pair(left, right)
            if self.demo:
                result = {"program": str(candidate.resolve()), "program_sha256": sha,
                          "parent_sha256": parent_sha, "evidence_kind": "fixture",
                          "fixture_only": True, "decision": decision}
            else:
                from .campaign_registry import publish_verified
                result = publish_verified(self.registry, candidate, parent_sha, self.config["task"],
                    trials, selection, regressions, f"{self.root.name}-r{self.round_index}-a{attempt}",
                    audit_pair=self.backend.audit_pair)
            write_json(out / "publication.json", result)
            return result
        result, _ = self.effect("publish", f"round-{self.round_index}-attempt-{attempt}",
            {"parent_sha256": parent_sha, "candidate_sha256": sha, "trials": _digest(trials)}, publish,
            # The registry transaction reconciles a prepared/committed publication.
            lambda out: publish(out))
        if file_hash(Path(result["program"])) != sha:
            raise ValueError("Published program differs from validated candidate")
        for left, right in zip(parents, own):
            self.backend.audit_pair(left, right)
        self.parent = Path(result["program"])
        if self.demo:
            self.fixture_acceptances += 1
        else:
            self.publications.append(result)
        return result

    def run(self):
        self.registry = Path(self.config.get("registry", self.root / "registry")).resolve()
        for row in self.initial:
            self.checked(row, self.parent, row["seed"])
            key = (row["program_sha256"], row["seed"])
            if key in self.cache:
                raise ValueError("Duplicate imported trial")
            self.cache[key] = row
        protected = list(self.config["regression_seeds"])
        for index in range(1, self.config["budget"]["max_rounds"] + 1):
            self.round_index = index
            failure = None
            parent_sha = file_hash(self.parent)
            for seed in self.config["search_seeds"]:
                if seed in protected:
                    continue
                row = self.trial(self.parent, seed, "search")
                if not row["success"]:
                    failure = row
                    break
                protected.append(seed)
            if failure is None:
                return self.report("search_complete", "No failure remains in the declared search pool")
            discovered = failure
            if self.config.get("confirm_failure", True):
                failure = self.trial(self.parent, failure["seed"], "confirmation", cached=False)
                self.backend.audit_pair(discovered, failure)
                if failure["success"]:
                    return self.report("unstable_failure", "Failure did not repeat; no authoring request")
            regressions = list(protected)
            parents = [failure]
            for seed in regressions:
                row = self.trial(self.parent, seed, "baseline-regression")
                if not row["success"]:
                    return self.report("invalid_regression_baseline", "A protected parent case failed")
                parents.append(row)
            if not self.demo:
                scenes = [row.get("scene_seed") for row in parents]
                if (any(type(seed) is not int for seed in scenes) or len(set(scenes)) != len(scenes) or
                        len({row.get("scene_task_config") for row in parents}) != 1):
                    raise ValueError("Parent cohort has aliased physical scenes or mixed task configurations")
            history, seen, accepted = [], {parent_sha}, False
            for attempt in range(1, self.config["budget"]["max_attempts_per_round"] + 1):
                # Do not spend a model call when the worst-case validation cohort cannot fit.
                generation_key = f"round-{index}-attempt-{attempt}"
                prior = list((self.root / "actions").glob("*-generate"))
                already_started = any(read_json(p / "operation.json")["key"] == generation_key for p in prior)
                if (not already_started and self.config["budget"]["max_trials"] - self.trial_slots < len(parents)):
                    raise _Stop("budget_exhausted", "Insufficient trial slots for selection plus all regressions")
                if not already_started:
                    self._time(self.config["generator"].get("timeout_seconds", 240) + 60 +
                               len(parents) * (self.config["runner"].get("timeout_seconds", 600) + 10))
                candidate, folder = self._generation(failure, history, regressions, attempt)
                feedback = {"attempt": attempt, "generation_dir": str(folder),
                            "status": candidate.get("status"), "reason": candidate.get("reason", ""), "trials": []}
                def save_feedback():
                    write_json(self.root / "rounds" / f"round-{index:04d}" / f"attempt-{attempt:03d}.json", feedback)
                if candidate.get("status") != "candidate":
                    save_feedback()
                    history.append(feedback)
                    continue
                program = Path(candidate["program"])
                sha = file_hash(program)
                feedback["candidate_sha256"] = sha
                if sha != candidate["program_sha256"]:
                    raise ValueError("Candidate hash changed")
                review = self.backend.review(self.parent, program)
                if not review.get("passed") or sha in seen:
                    feedback.update(status="rejected", reason="Edit policy failed or duplicate candidate")
                    save_feedback()
                    history.append(feedback)
                    continue
                seen.add(sha)
                own = [self.trial(program, failure["seed"], f"candidate-{attempt}-selection", cached=False)]
                self.backend.audit_pair(failure, own[0])
                feedback["trials"] = own
                if not own[0]["success"]:
                    feedback.update(status="selection_failed", reason="Candidate did not repair the failure")
                    save_feedback()
                    history.append(feedback)
                    continue
                for baseline in parents[1:]:
                    row = self.trial(program, baseline["seed"], f"candidate-{attempt}-regression", cached=False)
                    self.backend.audit_pair(baseline, row)
                    own.append(row)
                    if not row["success"]:
                        break
                if any(not row["success"] for row in own):
                    feedback.update(status="regression_failed", reason="Candidate regressed a protected success")
                    save_feedback()
                    history.append(feedback)
                    continue
                publication = self._publish(program, parents, own, regressions, attempt)
                feedback.update(status="accepted", reason="Selection improved and protected cases passed")
                save_feedback()
                self.rounds.append({"round": index, "parent_sha256": parent_sha, "failure_seed": failure["seed"],
                                    "attempts": attempt, "rejected_attempts": history, "publication": publication})
                protected.append(failure["seed"])
                accepted = True
                self.report("running", "Version accepted; advancing to the next round")
                break
            if not accepted:
                self.rounds.append({"round": index, "parent_sha256": parent_sha, "failure_seed": failure["seed"],
                                    "rejected_attempts": history, "accepted": False})
                return self.report("attempt_limit", "No accepted candidate within the per-round limit")
        return self.report("max_rounds", "Declared round budget completed")


def run_campaign(config, output, backend, *, resume=False, allow_model=False,
                 demo=False, now=time.time, prepare_only=False):
    """Run/resume a fixed protocol. No inferred authority to make model calls.

    ``allow_model`` must be explicitly enabled at execution. Reservations count
    conservatively even if a crash prevents proving an external effect finished.
    The wall deadline includes downtime; resume never silently extends a budget.
    """
    config = json.loads(json.dumps(config, allow_nan=False))
    _validate(config, backend, demo)
    output = Path(output).resolve()
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", output.name):
        raise ValueError("Use a plain campaign directory name (letters, digits, underscore or hyphen)")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise ValueError("Cannot resume a missing campaign")
    with campaign_lock(output / ".controller.lock"):
        if not resume:
            initial = config.get("initial_evidence", [])
            if not isinstance(initial, list):
                raise ValueError("initial_evidence must be a list of audited original trial records")
            (output / "actions").mkdir()
            parent = Path(config["parent_program"])
            (output / "parent.py").write_bytes(parent.read_bytes())
            write_json(output / "initial-evidence.json", {"trials": initial})
            created = now()
            write_json(output / "protocol.json", {"schema": SCHEMA, "config": config, "demo": demo,
                "created_at_epoch": created, "deadline_epoch": created + config["budget"]["max_wall_seconds"],
                "initial_evidence_sha256": _digest(initial), "identity": backend.identity(),
                "controller_sha256": file_hash(Path(__file__))})
        controller = _Campaign(config, output, backend, allow_model, demo, now)
        if prepare_only:
            for row in controller.initial:
                controller.checked(row, controller.parent, row["seed"])
            return controller.report("prepared", "No model, simulation or publication operation started")
        try:
            result = controller.run()
            controller._assert_head()
            return result
        except _Stop as stop:
            return controller.report(stop.status, stop.reason)
        except Exception as error:
            controller.report("evidence_or_execution_error", type(error).__name__)
            raise
