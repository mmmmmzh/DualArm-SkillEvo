"""Local-only CLI. Real execution is always an explicit command."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

from .io_utils import file_hash
from .workflow import load_config, prepare, run_round


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Minimal robot program RSI prototype")
    parser.add_argument("command", choices=("doctor", "plan", "demo", "run"))
    parser.add_argument("--config", type=Path, default=Path("examples/adjust_bottle/config.json"))
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are never reused")
    parser.add_argument("--publish", action="store_true", help="run only: promote a passing real version locally")
    args = parser.parse_args(argv)
    try:
        if args.publish and args.command != "run":
            raise ValueError("--publish is only valid for real run, never demo/plan")
        config = load_config(args.config)
        if args.command == "doctor":
            from .runner import doctor
            parent = Path(config["parent_program"])
            info = {"python": sys.executable, "task": config["task"],
                    "parent_exists": parent.is_file(),
                    "parent_hash_matches": parent.is_file() and file_hash(parent) == config["parent_sha256"],
                    "runner": doctor(config["runner"]),
                    "prediction": "disabled: DW05, Robometer and action-prefix probe not connected",
                    "generator": "file-based candidate templates; no LLM API configured"}
        else:
            output = args.output or Path("runs") / (
                args.command + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                + "-" + uuid.uuid4().hex[:8])
            if args.command == "plan":
                result = prepare(config, output)
                info = {"output": str(output.resolve()), "selected": result["allocation"]["selected"],
                        "unvalidated": result["allocation"]["deferred"],
                        "prediction_status": result["prediction_status"],
                        "execution": "none"}
            else:
                result = run_round(config, output, demo=args.command == "demo", publish=args.publish)
                info = {"output": str(output.resolve()), **result}
        print(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error), "published": False}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
