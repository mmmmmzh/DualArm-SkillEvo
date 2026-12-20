"""Three-round, paired RoboTwin comparison. This file is identical on both hosts."""
from __future__ import annotations
from copy import deepcopy
import json
import re

from . import feedback_pilot as v1
from .feedback_pilot import BOTTLES, PARENT, MODEL, MAX_TOKENS, NOTES, digest, encode, require
from .feedback_experiment import delta, summarize

DEV = {"reach":3480, "obstruction":1620, "release":4160, "withdrawal":5120, "guard":8120}
ARMS = {"S":("K","S2","S3"),"R":("K","R2","R3")}
PHASES = {"first":5,"second":15,"third":25,"blind":49}
HISTORY = {"S2":(), "S3":(), "R2":("K",), "R3":("K","R2")}
BUDGET = 120000
KNOWN = "63ed1a50ff26ace1b7d4acf6c952b3416138b172dce6a93dac3eaf0f1e21e71a"
EXTRA = {"blocked":("keep","sweep","early"), "bin_aim":("keep","center_first","split_y","split_wide")}
OPS = {**v1.OPS, **EXTRA}
DEFAULT = {k:v[0] for k,v in OPS.items()}
SCHEMA = deepcopy(v1.SCHEMA)
for k,v in EXTRA.items():
    SCHEMA["properties"][k] = {"type":"string","enum":list(v)}
    SCHEMA["required"].append(k)
GUIDE = v1.GUIDE + """
You are improving ONE reusable program over a set of distinct layouts. Treat EACH
item of baseline as verified historical execution of the supplied starting program.
If previous_trials is present, it contains earlier program edits and their real executions
in this same study. No previous program can be invoked at runtime. Return the whole
patch relative to starting_program. Maintain success on guard first, then maximize solved
layouts, then the total number of individual bottles passing, then minimize motor calls.
Preserve effective changes and address unresolved failure modes. A failed or partly successful
prior attempt can still inform your patch. A program's BINNED print is only an intermediate
read. Official final state wins. A successful mover return need not imply tip arrival.
The locked bin criterion per bottle is abs(x+0.45)<0.221, abs(y)<0.325, 0.2<z<0.7.
Small boundary differences may reflect simulation noise. Do not change scoring or guards.
Two more independent controls are available, including with entry=unchanged:
blocked: keep unchanged, sweep tries an alternative only in final non-strict sweep if an
existing corridor is blocked, early tries it on any blocked reach. A small fixed set of
natural orientations is checked for the same jaw clearance before any motion. No extra grasp
attempts. bin_aim: keep uses original offsets. center_first tries center and symmetric
+/- 50mm Y, then some original offsets. split_y and split_wide prefer spaced targets
based on the number of bottles released in this run, with lateral Y changes 65 or 100 mm.
All choices preserve tolerance and number of offset attempts. Do not hard-code objects or scenes.
"""
UNBLOCK = '''
def alternate_corridor(name, hand, gp, gq, info, binned, clear):
    d = gp[:2] - np.asarray(ARM_BASE_XY[hand], float)
    radial = float(np.degrees(np.arctan2(d[1], d[0])))
    a = horizontal(approach_axis(gq))
    orig = float(np.degrees(np.arctan2(a[1], a[0])))
    for deg in (radial, 90.0, radial - 30.0, radial + 30.0, radial - 60.0, radial + 60.0):
        q = yawed(gq, deg - orig)
        axis = horizontal(approach_axis(q))
        if natural(hand, axis, gp) and corridor_blocker(name, gp, axis, info, binned, clear) is None:
            return q, axis
    return None


'''
AIM = '''
_releases = []

def release_offsets():
    if AIM_POLICY == "center_first":
        return ((0.,0.),(0.,.05),(0.,-.05),(.05,0.),(.1,0.),(.1,-.05))
    span = .065 if AIM_POLICY == "split_y" else .100
    aim = (-span,span,0.)[len(_releases) % 3]
    return ((0.,aim),(.05,aim),(0.,0.),(.05,0.),(.1,0.),(.1,-.05))


'''

def compile_study(parent, patch):
    require(digest(parent)==PARENT and type(patch) is dict and set(patch)==set(OPS),"Study fields")
    require(all(type(patch[k]) is str and patch[k] in OPS[k] for k in OPS),"Study choice")
    require(patch!=DEFAULT, "Empty edit")
    core = {k:patch[k] for k in v1.OPS}
    if all(core[k]==DEFAULT[k] for k in core):
        source = parent
    else:
        source = v1.compile_patch(parent,core)
        v1.review(parent,core,source)
    text = source.decode()
    def replace(old,new):
        nonlocal text
        require(text.count(old)==1, "Missing or duplicate study site")
        text = text.replace(old,new)
    if patch["blocked"] != "keep":
        replace("def grasp_and_lift(",UNBLOCK+"def grasp_and_lift(")
        anchor = "        if blocker is not None:"
        condition = "not strict" if patch["blocked"]=="sweep" else "True"
        replace(anchor,'''        if blocker is not None and ''' + condition + ''':
            alternate = alternate_corridor(name, hand, gp, gq, info, binned, clear)
            if alternate is not None:
                gq, a = alternate
                blocker = corridor_blocker(name, gp, a, info, binned, clear)
                print("RSI_CORRIDOR", name, hand, rp(a), blocker is None)
            else:
                print("RSI_NO_CLEARANCE", name, hand)
''' + anchor)
    if patch["bin_aim"]!="keep":
        replace("def drop_in_bin(",AIM.replace("AIM_POLICY",repr(patch["bin_aim"]))+"def drop_in_bin(")
        replace("        for dx, dy in BIN_OFFSETS:", "        for dx, dy in release_offsets():")
        replace("                open_gripper(hand)\n                home(hand)",
                '                print("RSI_AIM", dx, dy)\n                open_gripper(hand)\n'
                '                _releases.append((dx, dy))\n                home(hand)')
    require(text.split("# [setup]")[1]==parent.decode().split("# [setup]")[1],"Outer loop")
    for token in ("if off > STALL_TOL:", "if rose is not None and rose > LIFT_MIN:",
                  "if blocker is not None:", "close_gripper(hand)", "range(GRASP_TRIES)", "if err < OVER_TOL:"):
        require(text.count(token)==1,"Safety invariant changed")
    compile(text,"controlled.py","exec")
    return text.encode()


def features(rec):
    return {k:rec[k] for k in ("success","bottles","final_xyz","motion_count","events","branches","program_error")}


def payload(role, parent, base, records, tickets):
    require(role in HISTORY and digest(parent)==PARENT and set(base)==set(DEV),"Scope")
    view = {"starting_program":parent.decode(),"baseline":{k:features(base[k]) for k in DEV}}
    if HISTORY[role]:
        feedback = []
        for name in HISTORY[role]:
            ticket = tickets[name]
            if ticket["decision"]=="reject":
                feedback.append({"static_rejection": True,"reason":ticket.get("reason","invalid edit")})
                continue
            require(digest(compile_study(parent,ticket["patch"]))==ticket["program_sha256"],"Prior patch")
            trials={}
            for layout in DEV:
                rec=records[name][layout]
                trials[layout]={"execution":features(rec),"change_from_baseline":delta(base[layout],rec)}
            feedback.append({"patch":ticket["patch"],"trials":trials})
        view["previous_trials"]=feedback
    msg=encode({"model":MODEL,"store":False,"instructions":GUIDE,"input":encode(view).decode(),
              "max_output_tokens":MAX_TOKENS,"reasoning":{"effort":"medium"},
              "text":{"format":{"type":"json_schema","name":"reusable_bottle_policy","strict":True,"schema":SCHEMA}}})
    require(len(msg)<=BUDGET, "Prompt too large")
    return msg


def parse(doc):
    require(doc["status"]=="completed" and doc["model"]==MODEL,"Model call not complete")
    raw, = [c["text"] for m in doc["output"] if m["type"]=="message"
           for c in m["content"] if c["type"]=="output_text"]
    result=json.loads(raw)
    require(set(result)==set(OPS)|set(NOTES) and
            all(type(v) is str and len(v)<1800 for v in result.values()) and
            not re.search(r"sk-[a-zA-Z0-9_-]{24,}",raw),"Model schema")
    return {k:result[k] for k in OPS}, {k:result[k] for k in NOTES}


def score(by_layout):
    require(set(by_layout)==set(DEV),"Partial candidate")
    wins=[k for k in DEV if by_layout[k]["success"]]
    return dict(passed=wins, tasks=len(wins),
                bottles=sum(sum(x["bottles"].values()) for x in by_layout.values()),
                motions=sum(x["motion_count"] for x in by_layout.values()),
                eligible=bool("guard" in wins and not any(x["program_error"] for x in by_layout.values())))


def select(records, tickets):
    scores={k:score(records[k]) for k,t in tickets.items() if t["decision"]=="approve"}
    chosen={}
    for arm,names in ARMS.items():
        valid=[n for n in names if n in scores and scores[n]["eligible"]]
        chosen[arm]=max(valid,key=lambda n:(scores[n]["tasks"],scores[n]["bottles"],-scores[n]["motions"]),default="P")
    hashes={k:(PARENT if n=="P" else tickets[n]["program_sha256"]) for k,n in chosen.items()}
    return {"scores":scores,"chosen":chosen,"hashes":hashes,"same_program":hashes["R"]==hashes["S"]}


def validate_ticket(role, ticket, lock, parent, baseline, records, tickets):
    require(ticket["run"]==lock and ticket["role"]==role, "Ticket scope")
    if role=="K":
        require(ticket["program_sha256"]==KNOWN,"Not the common candidate")
    else:
        require(ticket["request_sha256"]==digest(payload(role,parent,baseline,records,tickets)),"Visible history mismatch")
    if ticket["decision"]=="reject":
        require(role!="K","Shared candidate")
        return None
    src=compile_study(parent,ticket["patch"])
    require(ticket["decision"]=="approve" and digest(src)==ticket["program_sha256"],"Candidate digest mismatch")
    return src
