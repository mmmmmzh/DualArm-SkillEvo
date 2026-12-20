"""Recreate policy updates, predict on opaque prefix cards, then open labels.

Only uses the Python standard library. Never contacts a model or a simulator.
The two studies use different observation times, endpoints and development sets.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from . import approach_monitor as plan
from . import lift_monitor as lift

DEFAULT = Path(__file__).resolve().parents[1] / "examples" / "bottle_monitors"
STUDIES = ("lift", "approach")
BLOCKS = ("dev1","heldout","dev2")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]


def lift_policies(groups, model_rules):
    """Learn in chronological blocks. Rotating labels retains block frequencies."""
    active, null = lift.Rule(), lift.Rule()
    matched, rotated, actions = [], [], []
    require([x["name"] for x in groups] == list(BLOCKS), "Unexpected block order")
    for group in groups:
        block=[lift.Feedback(x["layout"],lift.Lift(**x["observation"]),x["failed"]) for x in group["rows"]]
        matched.extend(block)
        rotated.extend(lift.Feedback(x.layout,x.observation,y.failed) for x,y in zip(block,block[1:]+block[:1]))
        active, details = lift.update(active,matched)
        null, _ = lift.update(null,rotated)
        actions.append({"name":group["name"],"accepted":details["accepted"],"after":asdict(active)})
    ps={"continue":lift.Rule(),"under":lift.Rule("under_false"),"fixed80":lift.Rule("gap_ge",80),
        "incremental":active,"pooled":lift.fit(matched),"rotated":null}
    require(set(model_rules)=={"matched","no_history","rotated"},"Unexpected stored model arms")
    ps.update({"model_"+k:lift.Rule(**v) for k,v in model_rules.items()})
    return ps, actions, {x.layout for x in matched}


def plan_policies(episodes):
    """The first half of the 12 new layouts is explicitly development here."""
    history, all_rows, rotated = [], [], []
    for e in episodes:
        key=e["layout"]
        require(key.startswith("seed-") or key in {"L01","L02","L03","L04","L05","L06"},"Held-out label in training")
        xs, ys = e["observations"], e["failed"]
        require(len(xs)==len(ys)==3 and all(type(y) is bool for y in ys),"Invalid training triplet")
        block=[(key,plan.Plan(**obs),y) for obs,y in zip(xs,ys)]
        if key.startswith("seed-"):
            history.extend(block)
        all_rows.extend(block)
        rotated.extend((key,x,y) for (_,x,_),y in zip(block,ys[1:]+ys[:1]))
    ps={"silent":plan.Rule(),"refused_one":plan.Rule(1,"any"),"refused_both":plan.Rule(2,"any"),
        "historical":plan.fit(history),"rotated":plan.fit(rotated),"updated":plan.fit(all_rows)}
    return ps,[],{k for k,_,_ in all_rows}


def predict(cards, kind, policies):
    """Input schema is closed. No version, episode, reward or layout reaches a policy."""
    factory = {"lift":lift.Lift, "approach":plan.Plan}[kind]
    result={}
    for card in cards:
        require(set(card)=={"id","observation"} and isinstance(card["id"],str),"Unexpected feature or label")
        key=card["id"]
        require(key and key not in result,"Repeated card")
        x=factory(**card["observation"])
        result[key]={name:policy.predict(x) for name,policy in policies.items()}
    return result


def score(labels, flags, train_layouts, policies):
    ids={r["id"] for r in labels}
    require(len(labels)==len(ids),"Repeated label")
    require(not train_layouts.intersection({r["layout"] for r in labels}),"Train/test overlap within study")
    require(set(flags)=={r["id"] for r in labels if r["available"]},"Bad card-to-label join")
    require(all(type(r["available"]) is bool and type(r["failed"]) is bool for r in labels),"Missing outcome")
    visible=[r for r in labels if r["available"]]
    result={}
    for name in policies:
        m=lift.metrics((flags[r["id"]][name],r["failed"]) for r in visible)
        hits={r["layout"] for r in visible if flags[r["id"]][name] and r["failed"]}
        false={r["layout"] for r in visible if flags[r["id"]][name] and not r["failed"]}
        result[name]={**m,"true_alert_layouts":sorted(hits),"false_alert_layouts":sorted(false)}
    return dict(layouts=len({x["layout"] for x in labels}),bottles=len(labels),eligible=len(visible),
                failures=sum(r["failed"] for r in labels),outside_cut_failures=sum(r["failed"] and not r["available"] for r in labels),
                policies=result)


def verify(root, manifest, file):
    path=root/file
    require(sha256(path.read_bytes()).hexdigest()==manifest["files"][file],"Changed file "+file)
    return path


def run(root=DEFAULT):
    root=Path(root)
    manifest=load(root/"manifest.json")
    out={}
    for kind in STUDIES:
        def fetch(file):
            return verify(root,manifest,kind+"/"+file)
        train=load(fetch("calibration.json"))
        if kind=="lift":
            rules, actions, layouts=lift_policies(train["groups"],train["cached_model_rules"])
        else:
            rules, actions, layouts=plan_policies(train)
        policy_data={k:asdict(v) for k,v in rules.items()}
        require(policy_data==manifest[kind]["policies"],"Policy reconstruction mismatch")
        flags=predict(read_lines(fetch("cards.jsonl")),kind,rules)
        # The evaluation outcome file is first accessed after prediction.
        labels=read_lines(fetch("labels.jsonl"))
        summary=score(labels,flags,layouts,rules)
        for name,results in manifest[kind]["expected_counts"].items():
            require(all(summary["policies"][name][k]==v for k,v in results.items()),"Mismatch for "+name)
        out[kind]={"rules":policy_data,"updates":actions,**summary}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=DEFAULT)
    p.add_argument("--json",action="store_true")
    args=p.parse_args()
    reports=run(args.input)
    if args.json:
        print(json.dumps(reports,indent=2))
    else:
        for key,r in reports.items():
            print(f"\n{key}: {r['layouts']} layouts, {r['eligible']}/{r['bottles']} eligible; {r['outside_cut_failures']} failures outside cut")
            print(f"{'policy':22s}  TP   FP   FN   TN   hit layouts")
            for name,counts in r["policies"].items():
                print(f"{name:22s} {counts['tp']:3}  {counts['fp']:3}  {counts['fn']:3}  {counts['tn']:3}   {len(counts['true_alert_layouts'])}")
