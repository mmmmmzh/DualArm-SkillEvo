"""Optional observation-only wrapper for the pinned RoboTwin task.

Importing this module loads only the standard library. The factory is called by
the upstream config loader inside an explicitly launched simulator process.
Receipts establish scene identity, never task success. They are provenance for
trusted research code, not a security boundary against a malicious program.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


SCENE_RECEIPT_SCHEMA = "robotwin-rsi.scene-reset.v1"
SCENE_RECEIPT_SOURCE = "rsi_loop.runtime.make_robotwin_task"


def _append_reset_receipt(log_path: Path, environment) -> None:
    seed = environment._reset_seed
    scene_seed = environment._scene_seed
    if type(seed) is not int or seed < 0 or type(scene_seed) is not int or not seed <= scene_seed < seed + 20:
        raise ValueError("Official reset returned an invalid requested/actual scene seed")
    task_name = environment.task_name
    task_config = environment.task_config
    if not isinstance(task_name, str) or not task_name or not isinstance(task_config, str) or not task_config:
        raise ValueError("Official reset returned invalid task identity")
    record = {"schema": SCENE_RECEIPT_SCHEMA, "source": SCENE_RECEIPT_SOURCE,
              "event": "reset_completed", "seed": seed, "scene_seed": scene_seed,
              "task_name": task_name, "task_config": task_config}
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def make_robotwin_task(**kwargs):
    """Instantiate official RoboTwinTask, recording identity after each reset.

    The runner supplies a new absolute RSI_SCENE_LOG path for every process.
    Creating it exclusively prevents accidental reuse of another trial's log.
    No frames, HDF5, extra rollouts, retries, or success checks are added here.
    """
    configured_path = os.environ.get("RSI_SCENE_LOG", "")
    if not configured_path or not Path(configured_path).is_absolute():
        raise ValueError("RSI_SCENE_LOG must be an explicit absolute path")
    log_path = Path(configured_path)
    with log_path.open("x", encoding="utf-8"):
        pass

    from capsim.envs.simulators.robotwin import RoboTwinTask

    class RecordedRoboTwinTask(RoboTwinTask):
        def reset(self, *, seed=None, options=None):
            outcome = super().reset(seed=seed, options=options)
            _append_reset_receipt(log_path, self)
            return outcome

    return RecordedRoboTwinTask(**kwargs)
