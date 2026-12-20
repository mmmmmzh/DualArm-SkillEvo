"""Extract feedback for a later repair, without issuing a command.

For the three archived controllers a stopped-short branch reads the current tip
twice, after the last motion, before retreat and homing. The trace has API
returns but not unabridged motion vectors. Original numerical error comes
from stdout. We fail closed on ambiguous or mismatching records.
"""
from __future__ import annotations
import ast
import json
import math
import re


TAG = ("goto_pose","get_observation","get_observation","goto_pose","goto_home_joint_position")
LOG = re.compile(r"stopped short (bottles[123]) (left|right) tip (\[[^]]+\]) target (\[[^]]+\]) off ([.0-9]+)")
WARN = re.compile(r"^\[goto\] (left|right) commanded (\[[^]]+\]) achieved (\[[^]]+\]) miss ([.0-9]+) cm ([.0-9]+) deg$")


def need(condition,name):
    if not condition:
        raise ValueError(name)


def point(x):
    need(isinstance(x,(list,tuple)) and len(x)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in x),"Invalid xyz")
    return list(x)


def boolean(trace,i):
    v=trace[i].get("result",{}).get("result")
    need(type(v) is bool,"Unknown motion return")
    return v


def logged_events(lines):
    """Consume only runtime lines. Discard the source echo and all later text."""
    it=[]
    moves={}
    finished=False
    for n,s in enumerate(lines,1):
        s=s.strip()
        if s.startswith(("Generated program:","Code block 1 done")):
            break
        if s.startswith("DONE leftover "):
            finished=True
            break
        if s.startswith("stopped short "):
            m=LOG.fullmatch(s)
            need(m,"Invalid stopped-short line")
            b,h,a,d,off=m.groups()
            tip,target=point(json.loads(a)),point(json.loads(d))
            error=float(off)
            # tip and target are rounded to 1 mm per component, off to 1 mm.
            need(abs(math.dist(tip,target)-error)<=.0023,"Logged distance mismatch")
            it.append(dict(bottle=b,hand=h,line=n,tip=tip,target=target,off_m=error))
        if s.startswith("[goto] "):
            m=WARN.fullmatch(s)
            if m:
                h,cmd,achieved,miss,angle=m.groups()
                moves[n]=dict(line=n,hand=h,commanded=point(json.loads(cmd)),
                        achieved=point(json.loads(achieved)),error_mm=round(10*float(miss),3),angle_deg=float(angle))
    need(finished,"No normal runtime terminator")
    return it,moves


def params(program):
    names={"TIP_AHEAD","STALL_TOL","GRIP_RAISE"}
    vals={}
    for stmt in ast.parse(program).body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            key=stmt.targets[0].id
            if key in names:
                need(key not in vals,"Repeated controller constant")
                val=ast.literal_eval(stmt.value)
                need(type(val) in (float,int) and math.isfinite(val),"Invalid controller constant")
                vals[key]=val
    need(vals.keys()==names and vals["STALL_TOL"]==0.03 and vals["TIP_AHEAD"]==0.12 and vals["GRIP_RAISE"] in (.06,.02),
         "Outside intended controller family")
    return vals


def match(trace,events,moves,config):
    need([x["step"] for x in trace]==list(range(len(trace))),"Unordered API trace")
    anchors=[i for i in range(len(trace)-len(TAG)+1) if tuple(s["function"] for s in trace[i:i+len(TAG)])==TAG]
    need(len(anchors)==len(events),"Different counts of printed aborts and trace branches")
    records=[]
    for i,e in zip(anchors,events):
        hand=e["hand"]
        need(all(trace[t]["args"].get("arg0")==hand for t in (i,i+3,i+4)),"Hand mismatch")
        need(boolean(trace,i),"Unsuccessful terminal approach call")
        sample=next((t for t in range(i-1,-1,-1) if trace[t]["function"]=="sample_grasp_pose"),None)
        need(sample is not None and trace[sample]["args"].get("arg0")==e["bottle"],"Wrong grasp target")
        grasp=trace[sample]["result"]["result"]
        gp=point(grasp[0])
        gp[2]+=config["GRIP_RAISE"]
        need(max(abs(a-b) for a,b in zip(gp,e["target"]))<=.000501,"Logged target disagrees with grasp offset")
        seen=[]
        line=e["line"]-1
        while moves.get(line,{}).get("hand")==hand:
            seen.append(moves[line]);line-=1
        seen.reverse()
        if seen:
            end=seen[-1]
            need(math.dist(end["commanded"],gp)<.0001,"Command vs sample")
            need(math.dist(end["achieved"],e["tip"])<.0011,"Reported vs achieved")
            need(abs(end["error_mm"]-1000*e["off_m"])<=1.01,"Miss mismatch")
        records.append(dict(**e,sample_step=sample,approach_step=i,approach_return=True,
                observation_steps=[i+1,i+2],retreat_step=i+3,retreat_return=boolean(trace,i+3),
                home_step=i+4,home_return=boolean(trace,i+4),adjacent_logged_moves=seen))
    return records


def analyse(program,stdout,trace):
    cfg=params(program)
    events,motions=logged_events(stdout.splitlines())
    return dict(stops=match(trace,events,motions,cfg),
                messages_over_tolerance=[x for x in motions.values() if x["error_mm"]>1000*cfg["STALL_TOL"]])
