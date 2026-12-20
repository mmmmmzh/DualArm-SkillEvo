"""Reproduce the retrospective reach diagnosis, or scan a local controller log."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .approach_warning import POLICIES, stream
from .approach_evidence import need, WARN


DEFAULT = Path(__file__).resolve().parents[1] / "examples/bottle_monitors/reach"


def restore(record):
    """Preserve raw line gaps so separate messages cannot become adjacent."""
    need(set(record) == {"id", "printed"}, "Unexpected observation fields")
    last = 0
    for line, text in record["printed"]:
        need(type(line) is int and last < line < 100000, "Invalid or duplicate line")
        need(isinstance(text, str) and WARN.fullmatch(text), "Non-motion input")
        for _ in range(last + 1, line):
            yield ""
        yield text
        last = line


def predict(records):
    decisions = {}
    for rec in records:
        key = rec["id"]
        need(isinstance(key, str) and key and key not in decisions, "Repeated sample")
        decisions[key] = list(stream(restore(rec)))
    return decisions


def score(decisions, labels):
    need(len(labels) == len(decisions) and {r["id"] for r in labels} == set(decisions), "Bad join")
    cohorts = {}
    groups = {}
    for r in labels:
        need(type(r["success"]) is bool and type(r["stopped"]) is bool, "Non-boolean target")
        need(r["cohort"] in ("history", "abc12"), "Unknown cohort")
        need(groups.setdefault(r["layout"], r["cohort"]) == r["cohort"], "Layout overlap")
        cohorts.setdefault(r["cohort"], []).append(r)
    results = {}
    for name, rows in cohorts.items():
        targets = {r["id"] for r in rows if r["stopped"]}
        successes = {r["id"] for r in rows if r["success"]}
        policies = {}
        for rule in POLICIES:
            alert = {r["id"] for r in rows if any(rule in a.policies for a in decisions[r["id"]])}
            policies[rule] = dict(hit=len(targets & alert), missed=len(targets - alert),
                                  false_alarm=len(alert - targets), touched_success=len(alert & successes),
                                  hit_layouts=sorted({r["layout"] for r in rows if r["id"] in alert & targets}))
        results[name] = dict(episodes=len(rows), halt_episodes=len(targets), successful=len(successes),
                             layouts=len({r["layout"] for r in rows}), policies=policies)
    return results


def run(root=DEFAULT):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())

    def load(key):
        raw = (root / key).read_bytes()
        need(sha256(raw).hexdigest() == manifest["sha256"][key], "Changed input: " + key)
        return [json.loads(x) for x in raw.splitlines()]

    decisions = predict(load("observations.jsonl"))
    labels = load("outcomes.jsonl")
    results = score(decisions, labels)
    need(results == manifest["expected"], "Mismatch with full source logs")
    return results


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", help="Path to one stdout.log, or - for stdin. Report only two nearby moves.")
    p.add_argument("--input", type=Path, default=DEFAULT)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.log:
        def scan(lines):
            for event in stream(lines):
                if "nearby" in event.policies:
                    print(json.dumps(asdict(event), allow_nan=False), flush=True)
        if args.log == "-":
            scan(sys.stdin)
        else:
            with Path(args.log).open(encoding="utf-8-sig") as src:
                scan(src)
        return
    results = run(args.input)
    if args.json:
        print(json.dumps(results, indent=2))
        return
    print("Retrospective only. The target is a halted approach. No commands were sent.")
    for name, m in results.items():
        print(f"\n{name}: {m['episodes']} runs, {m['layouts']} layouts, {m['halt_episodes']} runs with halt")
        print(f"{'rule':12} {'hit':>4} {'miss':>5} {'false':>6} {'successful runs flagged':>24}  layouts hit")
        for policy, r in m["policies"].items():
            print(f"{policy:12} {r['hit']:4} {r['missed']:5} {r['false_alarm']:6}"
                  f" {r['touched_success']:24}  {', '.join(r['hit_layouts']) or '-'}")


if __name__ == "__main__":
    cli()
