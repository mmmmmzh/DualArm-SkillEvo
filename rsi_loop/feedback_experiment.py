"""Information barrier and fixed-budget decision rule shared by both pilot machines."""
from __future__ import annotations
import json
import re
from collections import Counter
from pathlib import Path

from .feedback_pilot import (
    BOTTLES, GUIDE, MAX_TOKENS, MODEL, NOTES, OPS, PARENT, SCHEMA, SEEDS, SLOTS, TASK,
    compile_patch, digest, encode, read, require, review,
)

MOTORS = ("goto_home_joint_position", "goto_pose", "open_gripper", "close_gripper")
EVENTS = ("BOTTLES ", "ORDER ", "ARMS ", "no grasp ", "folded-back ", "GRASP ", "approach blocked ",
          "stopped short ", "cannot reach ", "STAGED ", "DROP ", "BINNED ", "[goto] ", "over-shoot ",
          "staging: ", "RSI_", "DONE leftover ")


def protocol():
    return dict(schema="robotwin.feedback-pilot.v1", task=TASK, parent_sha256=PARENT,
                scenes=SEEDS, slots=SLOTS, physical_run_cap=9, model=MODEL,
                max_output_tokens_per_proposal=MAX_TOKENS, max_request_bytes=90000,
                proposal_cap_total=3, arms={"S": ["K", "S"], "R": ["K", "R"]},
                candidate_eval_cap_per_arm=4, physical_comparison="same seed, same GPU and backend, "
                "named bottles and dustbin translation and quaternion within 1e-6",
                issue_order=["K", "S", "R"], history={"K": [], "S": [], "R": ["K"]},
                parents="All proposals from P. No mutation of active program. K is retained even on failure.",
                checks="P target twice failed, same bottles; P guard success. No outcome-based resampling.",
                invalid="Fail closed on infrastructure or identity errors. No replacement draw. "
                "Static rejection consumes the proposal, no robot score. Equal duplicate programs still replay.",
                primary="R-selected minus S-selected tasks solved across one development target and one guard.",
                acceptance="Both layouts pass, no program error. Minimize total movement commands, then prefer K. "
                "Otherwise return P, counting its first target and guard exactly once.",
                limits="Development wiring test; shared observations. No generalization or promotion claim.",
                instructions_sha256=digest(GUIDE.encode()), grammar_sha256=digest(encode(SCHEMA)))


def summarize(path, observation):
    """Trace and outcome are authoritative; only recognized execution log lines describe symptoms."""
    path = Path(path)
    trace = read(path / "trace.json")
    require(digest((path / "trace.json").read_bytes()) == observation["trace_sha256"], "Trace digest")
    require(len(trace) == observation["trace_steps"] and len(trace) > 0, "Trace length")
    require(all(row["step"] == i for i, row in enumerate(trace)), "Discontinuous trace")
    require(observation["status"] == "valid" and set(observation["in_bin"]) == set(BOTTLES), "Trial")
    require(all(type(v) is bool for v in observation["in_bin"].values()), "Bottle state")
    require(all(observation["in_bin"].values()) is observation["official_success"], "Conjunction")
    summary = (path / "summary.txt").read_text(encoding="utf-8")
    output = summary.rsplit("Environment response:", 1)[-1].split("  Stdout: ", 1)[-1].split("  Stderr:", 1)[0]
    lines = [ln.strip()[:350] for ln in output.splitlines() if ln.strip().startswith(EVENTS)]
    require(not any("sk-" in ln or "/mnt/" in ln for ln in lines), "Unexpected record content")
    counters = Counter(t["function"] for t in trace if t["function"] in MOTORS)
    samples = []
    for t in trace:
        if t["function"] != "sample_grasp_pose":
            continue
        result = t.get("result", {}).get("result")
        samples.append([t["step"], t["args"]["arg0"], t["args"]["hand"],
                        None if not result else [[round(c, 5) for c in a] for a in result]])
    return dict(success=observation["official_success"], program_error=observation["program_error"],
                bottles=observation["in_bin"],
                final_xyz={k: [round(c, 5) for c in v] for k,v in observation["final_positions_m"].items()},
                calls=dict(counters), motion_count=sum(counters.values()), events=lines,
                samples_step_bottle_hand_pose=samples,
                branches=dict(Counter(ln.split()[0] for ln in lines if ln.startswith("RSI_"))))


def baseline(rows):
    require(all(k in rows for k in ("01", "02", "03")), "Missing baseline")
    t, t2, g = (rows[k] for k in ("01", "02", "03"))
    require(not any(o["program_error"] for o in (t, t2, g)), "Baseline program error")
    require(not t["success"] and t["bottles"] == t2["bottles"] and g["success"], "No repeatable failure or lost guard")
    return {"target": t, "guard": g}


def delta(before, after):
    return {"gained": [b for b in BOTTLES if after["bottles"][b] and not before["bottles"][b]],
            "lost": [b for b in BOTTLES if before["bottles"][b] and not after["bottles"][b]],
            "motion_delta": after["motion_count"] - before["motion_count"]}


def prompt(role, parent, rows, shared=None):
    require(role in ("K", "S", "R") and digest(parent) == PARENT, "Bad author request")
    p = baseline(rows)
    # Construct a new visible view; never serialize the ledger, candidate pool, or file paths.
    view = {"starting_program": parent.decode(), "failed": p["target"],
            "replication": rows["02"], "protected": p["guard"]}
    if role == "R":
        require(shared and "04" in rows and "05" in rows, "Missing first-trial feedback")
        review(parent, shared, compile_patch(parent, shared))
        view["previous_trial"] = {"patch": shared, **{
            scene: {"verified_execution": rows[i], "change": delta(p[scene], rows[i])}
            for i, scene in (("04", "target"), ("05", "guard"))}}
    else:
        require(shared is None, "History leakage")
    body = encode({"model": MODEL, "store": False, "instructions": GUIDE,
                   "input": encode(view).decode("ascii"), "max_output_tokens": MAX_TOKENS,
                   "reasoning": {"effort": "medium"}, "text": {"format": {
                       "type": "json_schema", "name": "bottle_repair", "strict": True, "schema": SCHEMA}}})
    require(len(body) <= protocol()["max_request_bytes"], "Input exceeds common limit")
    return body


def parse_response(doc):
    require(doc["status"] == "completed" and doc["model"] == MODEL, "Incomplete completion or model drift")
    output, = [p["text"] for m in doc["output"] if m["type"] == "message"
               for p in m["content"] if p["type"] == "output_text"]
    result = json.loads(output)
    require(set(result) == set(OPS) | set(NOTES), "Wrong output keys")
    require(not re.search(r"sk-[A-Za-z0-9_-]{24,}", output), "Unexpected text")
    require(all(type(result[k]) is str and len(result[k]) < 1800 for k in NOTES), "Note")
    return ({k: result[k] for k in OPS}, {k: result[k] for k in NOTES})


def decide(rows, sources):
    p = baseline(rows)
    pairs = {"P": p}
    for role, t, g in (("K","04","05"), ("S","06","09"), ("R","07","08")):
        if role in sources:
            pairs[role] = {"target": rows[t], "guard": rows[g]}
    def score(v):
        return {"tasks": sum(int(r["success"]) for r in v.values()),
                "bottles": sum(sum(r["bottles"].values()) for r in v.values()),
                "cost": sum(r["motion_count"] for r in v.values()),
                "eligible": all(r["success"] and not r["program_error"] for r in v.values()),
                "vs_P": {s: delta(p[s], r) for s,r in v.items()}}
    scores = {k: score(v) for k,v in pairs.items()}
    selected = {"P": "P"}
    for role in ("S", "R"):
        good = [k for k in ("K", role) if k in scores and scores[k]["eligible"]]
        selected[role] = min(good, key=lambda k: scores[k]["cost"], default="P")
    results = {}
    for a,b in (("R","S"), ("R","P"), ("S","P")):
        ra, rb = (pairs[selected[z]] for z in (a,b))
        results[a+"-"+b] = {
            "task_net": scores[selected[a]]["tasks"] - scores[selected[b]]["tasks"],
            "rescued": [s for s in ra if ra[s]["success"] and not rb[s]["success"]],
            "lost": [s for s in ra if not ra[s]["success"] and rb[s]["success"]],
            "per_bottle": {s: delta(rb[s], ra[s]) for s in ra}}
    return {"candidate_scores": scores, "selected": selected, "contrasts": results,
            "denominator": 2, "updated_active_program": False,
            "selected_program_sha256": {k: sources[v] for k,v in selected.items()}}
