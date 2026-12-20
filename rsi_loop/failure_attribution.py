"""Evidence-backed attribution for the RoboTwin bottle task.

An attribution is an observation at a checkpoint, never a causal conclusion.
The model only gets the current arm's development view.  Event and trace IDs are
zero based and refer to distinct streams. Video times are never inferred from
API wall time. Nothing here changes an action, a reward, or a reset.
"""
from __future__ import annotations
from collections import Counter
from math import acos, degrees, dist, isfinite, sqrt
from pathlib import Path
import re

from .feedback_pilot import BOTTLES, require, read
from .feedback_experiment import summarize as simple_summary

DRIFT_MM = 30
TILT_DEG = 30
EDGE_MM = 5


def faces(p):
    x, y, z = p
    require(all(isfinite(a) for a in p), "Nonfinite position")
    return {"x_min": x + .671, "x_max": -.229 - x, "y_min": y + .325,
            "y_max": .325 - y, "z_min": z - .2, "z_max": .7 - z}


def inside(p):
    x, y, z = p
    return abs(x+.45) < .221 and abs(y) < .325 and .2 < z < .7


def tilt(q0, q1):
    """Angle between initial world vertical and the same direction carried by the object.

    WXYZ quaternions, relative rotation q1 * inverse(q0). Invariant to yaw
    about world vertical and quaternion sign. No assumption about the mesh's
    local up axis. It describes reorientation, not a calibrated absolute tilt.
    """
    def unit(q):
        require(len(q) == 4 and all(isfinite(a) for a in q), "Invalid rotation")
        norm = sqrt(sum(x*x for x in q))
        require(abs(norm-1)<.002, "Quaternion norm")
        return [v/norm for v in q]
    a,b,c,d = unit(q0)
    w,x,y,z = unit(q1)
    vx, vy = a*x-w*b-y*d+z*c, a*y-w*c-z*b+x*d
    return degrees(acos(max(-1., min(1., 1.-2*(vx*vx+vy*vy)))))


def pose(s):
    result = s.get("result", {}).get("result")
    if not result or result[0] is None:
        return None
    require(len(result[0]) == 3 and all(isfinite(c) for c in result[0]), "Malformed pose")
    return result


def event_owner(s):
    if s.startswith(("BOTTLES ", "ORDER ", "ARMS ")):
        return None
    found = re.search(r"\bbottles[123]\b", s)
    return found[0] if found else None


def match_streams(events, trace):
    """Match marks to observed signatures by identity AND order.

    The simulator does not log gripper arguments. A close is followed by
    lift motion, then an object observation. A stage has an explicit retreat
    with the right arm. A regular drop has a tip read and then left home.
    Ambiguous signatures produce no paired measurements for that stream.
    """
    require(all(t["step"] == i for i,t in enumerate(trace)), "Discontinuous trace")
    signatures = {k: [] for k in ("close","stage","drop")}
    calls = [t["function"] for t in trace]
    def home(i, hand):
        return (i < len(trace) and calls[i] == "goto_home_joint_position"
                and trace[i]["args"].get("arg0") == hand)
    def add(kind, i, j):
        if j < len(trace) and calls[j] == "get_object_pose" and trace[j]["args"].get("arg0") in BOTTLES:
            signatures[kind].append((trace[j]["args"]["arg0"], i, j))
    for i, f in enumerate(calls):
        if f == "close_gripper":
            j = i+1
            while j<len(trace) and calls[j]=="goto_pose":
                j+=1
            if j-i in (2,3):
                add("close",i,j)
        if f != "open_gripper" or i+1>=len(trace):
            continue
        j=i+1
        if calls[j] == "get_observation":
            j+=1
            while j<len(trace) and calls[j]=="goto_pose":
                j+=1
            if home(j,"right"):
                while home(j,"right"):
                    j+=1
                add("stage",i,j)
        elif i and calls[i-1]=="get_observation" and home(j,"left"):
            while home(j,"left"):
                j+=1
            add("drop",i,j)
    expect = {"stage":"STAGED ", "drop":"DROP ", "close":"GRASP "}
    mapping={}
    ambiguous=[]
    for kind, prefix in expect.items():
        want = [(event_owner(s),i) for i,s in enumerate(events)
                if s.startswith(prefix) and not s.startswith("DROP FAILED ")]
        observed=signatures[kind]
        if [w[0] for w in want] != [s[0] for s in observed] or (
            kind=="close" and calls.count("close_gripper")!=len(observed)):
            ambiguous.append(kind)
            continue
        for (_,e), (_,i,j) in zip(want,observed):
            mapping[e]=(i,j,pose(trace[j]))
    if [mapping[k][1] for k in sorted(mapping)]!=sorted(v[1] for v in mapping.values()):
        return {}, ["close","stage","drop"]
    return mapping,ambiguous


def handoff(events, owner, mapping):
    """Measure the first post-stage left lift, never a subsequent cleanup grasp."""
    for i, s in enumerate(events):
        if not s.startswith("STAGED "+owner+" "):
            continue
        h={"stage_event":i,"standing_check":s.endswith("standing True")}
        if i in mapping:
            h["stage_step"]=mapping[i][1]
        if not h["standing_check"]:
            return h
        for j in range(i+1,len(events)):
            line=events[j]
            if line.startswith(("STAGED ","DROP ","GRASP ")) and not line.startswith("GRASP "+owner+" left "):
                break
            if line.startswith("RSI_HANDOFF "+owner+" "):
                raw=line.split()[-1]
                gap=None if raw=="None" else float(raw)*1000
                require(gap is None or (isfinite(gap) and gap>=0), "Invalid pre-close measurement")
                h.setdefault("preclose",[]).append(dict(event=j,shift_mm=None if gap is None else round(gap,3)))
            if line.startswith("RSI_HANDOFF_STOP "+owner):
                h.setdefault("prevented_close",[]).append(j)
            if line.startswith("RSI_RESAMPLE "+owner):
                h.setdefault("new_sample_requested",[]).append(j)
            if line.startswith("RSI_STAGE_REJECT "+owner+" "):
                h["halt_event"]=j
                break
            if line.startswith(("stopped short "+owner+" left ","approach blocked "+owner+" left ",
                                "no grasp "+owner+" left ")):
                h["halt_event"]=j
                break
            if not line.startswith("GRASP "+owner+" left "):
                continue
            h["lift_event"]=j
            if i not in mapping or j not in mapping or not mapping[i][2] or not mapping[j][2]:
                return h
            before, q0 = mapping[i][2]
            after, q1 = mapping[j][2]
            rise=1000*(after[2]-before[2])
            shown=re.search(r" rose ([-0-9.e+]+) under ", line)
            if not shown or abs(1000*float(shown[1])-rise)>.501:
                h["inconsistent_read"]=True
                return h
            shift=1000*dist(before[:2], after[:2])
            theta=tilt(q0,q1)
            h.update(close_step=mapping[j][0], lift_step=mapping[j][1],
                     rise_mm=round(rise,3), drift_mm=round(shift,3), tilt_deg=round(theta,3),
                     already_inside=inside(after), above_lift_min=rise>40,
                     unstable=(shift>DRIFT_MM or theta>TILT_DEG) and not inside(after))
            return h
        return h
    return {}


def post_drop(events, owner, mapping):
    actual=[i for i,s in enumerate(events) if s.startswith("DROP "+owner+" ")]
    if not actual:
        return {}
    e=actual[-1]
    reported=next(((i,s) for i,s in enumerate(events) if i>e and s.startswith(("BINNED ","DROP "))),None)
    out=dict(event=e)
    if reported and reported[1].startswith("BINNED "+owner+" "):
        out.update(report_event=reported[0],reported_inside=reported[1].endswith(" True"))
    if e in mapping and mapping[e][2]:
        op,rd,(p,_)=mapping[e]
        out.update(open_step=op,read_step=rd,read_inside=inside(p),read_mm=[round(x*1000,3) for x in p])
    return out


def exposure(events):
    """Count actual attempts separately from proposals, checks and retries."""
    hits=Counter()
    for s in events:
        if s.startswith("RSI_"):
            mode=s.split()[0]
            hits[mode]+=1
            if mode=="RSI_REACH" and len(s.split())>3 and s.split()[3]=="1":
                hits["RETRY_REACH"]+=1
            if mode=="RSI_AIM" and float(s.split()[-1])!=0:
                hits["LATERAL_AIM"]+=1
    extra={name:hits[op] for name,op in [("stage_rejected","RSI_STAGE_REJECT"),
                                         ("stage_candidate","RSI_STAGE_CANDIDATE"),
                                         ("prevented_close","RSI_HANDOFF_STOP")] if hits[op]}
    return dict(proposed=hits["RSI_PROPOSE"], reach=hits["RSI_REACH"],
                retry_reach=hits["RETRY_REACH"], corridor_change=hits["RSI_CORRIDOR"],
                corridor_only_checked=hits["RSI_NO_CLEARANCE"], stage_target=hits["RSI_TRANSFER"],
                stage_pose=hits["RSI_STAGE_POSE"], checked=hits["RSI_HANDOFF"],
                resampled=hits["RSI_RESAMPLE"], release=hits["RSI_RELEASE"],
                aim_logic=hits["RSI_AIM"], lateral_aim=hits["LATERAL_AIM"], **extra)


def classify(ok, point, margin, h, d, lines):
    if ok:
        if h.get("already_inside") and not d:
            return "inside_before_normal_drop"
        if d.get("read_inside") is False:
            return "outside_then_inside"
        return "pass"
    if max(abs(c) for c in point)>3:
        return "extreme_endpoint"
    if h and h.get("standing_check") is False:
        return "stage_height_check_failed"
    if h and h.get("above_lift_min") is False and not h.get("already_inside"):
        return "low_left_lift"
    if h.get("unstable"):
        return "unstable_despite_lift"
    if h and "lift_event" not in h:
        if h.get("prevented_close"):
            return "preclose_withdrawal"
        if any(s.startswith("RSI_STAGE_REJECT ") for s in lines):
            return "staged_pose_rejected"
    if -EDGE_MM <= margin <= 0:
        return "boundary_miss"
    if d.get("read_inside"):
        return "inside_then_outside"
    if d:
        return "outside_after_drop"
    if any(s.startswith("DROP FAILED ") for s in lines):
        return "drop_unreached"
    if any(s.startswith("stopped short ") for s in lines):
        return "approach_short"
    if any(s.startswith("approach blocked ") for s in lines):
        return "corridor_blocked"
    if any(s.startswith(("no grasp ","cannot reach ","folded-back ")) for s in lines):
        return "grasp_unreached"
    return "unresolved"


def attribute(rec, trace, final):
    events=rec["events"]
    mapping, ambiguous=match_streams(events,trace)
    data={}
    for b in BOTTLES:
        point=final[b]
        ok=inside(point)
        require(ok is rec["bottles"][b], "Official label disagrees with endpoint")
        limits=faces(point)
        face=min(limits,key=limits.get)
        margin=1000*limits[face]
        last=next((s for s in reversed(trace) if s["function"]=="get_object_pose" and s["args"].get("arg0")==b),None)
        report=pose(last) if last else None
        h=handoff(events,b,mapping)
        d=post_drop(events,b,mapping)
        evidence=[(n,t) for n,t in enumerate(events) if event_owner(t)==b]
        lines=[s for _,s in evidence]
        marks={n:s.split()[0] for n,s in evidence if s.startswith("RSI_")}
        symptoms=classify(ok,point,margin,h,d,lines)
        flags=[]
        if abs(margin)<=EDGE_MM:
            flags.append("near_threshold")
        if h.get("unstable"):
            flags.append("large_handoff_motion")
        if h.get("above_lift_min") is False and not h.get("already_inside"):
            flags.append("first_lift_low")
        if "reported_inside" in d and d["reported_inside"]!=ok:
            flags.append("report_disagrees_with_final")
        if "read_inside" in d and d["read_inside"]!=ok:
            flags.append("post_read_differs_from_final")
        if h.get("inconsistent_read") or ambiguous:
            flags.append("incomplete_alignment")
        if max(abs(c) for c in point)>3:
            flags.append("extreme_coordinate")
        data[b]=dict(official=ok, checkpoint=symptoms, flags=flags,
                     face=face,margin_mm=round(margin,5), final_mm=[round(c*1000,4) for c in point],
                     last_position_step=last["step"] if last else None,
                     last_seen_inside=inside(report[0]) if report else None, stage=h, drop=d,
                     events=[n for n,_ in evidence],edit_events={str(k):v for k,v in marks.items()})
    require(all(row["official"] for row in data.values()) is rec["success"], "Conjunction")
    return dict(objects=data, exposure=exposure(events), unmatched=ambiguous,
                aligned_counts={s:sum(events[n].startswith(s+" ") for n in mapping)
                                for s in ("GRASP","STAGED","DROP")})


def summarize(path, observation):
    require(observation["status"] in ("valid","mismatched_seed"), "No official result")
    # The old projection insists on the literal 'valid'. Accept a differing
    # reset only for extracting evidence; the pairing layer checks eligibility.
    rec=simple_summary(path,dict(observation,status="valid"))
    if observation["status"]!="valid":
        rec["reset_status"]=observation["status"]
    rec["diagnosis"]=attribute(rec, read(Path(path)/"trace.json"), observation["final_positions_m"])
    return rec


def change_observations(before_patch, after_patch, before, after):
    """An inactive edit is never surfaced as the observed cause of a regression."""
    a,b=(r["diagnosis"]["exposure"] for r in (before,after))
    keys={"blocked":["corridor_change","corridor_only_checked"],"transfer":["stage_target"],
          "handoff":["checked","prevented_close","resampled"],"release_mm":["release"],"bin_aim":["aim_logic","lateral_aim"],
          "path":["reach"],"entry":["proposed","reach"],"second_turn":["retry_reach"],
          "staged_yaw":["stage_candidate","stage_rejected","stage_pose"],
          "staged_raise_mm":["stage_candidate","stage_rejected","stage_pose"]}
    details={}
    for k in sorted(after_patch):
        if after_patch[k]==before_patch[k]:
            continue
        names=keys.get(k,["proposed","reach"])
        counts={n:[a.get(n,0),b.get(n,0)] for n in names}
        if not any(x for pair in counts.values() for x in pair):
            kind="no_event"
        elif k=="blocked" and not any(counts["corridor_change"]):
            kind="only_checked"
        elif k=="handoff" and any(counts["prevented_close"]) and not any(counts["resampled"]):
            kind="prevented_without_resample"
        elif k=="handoff" and not any(counts["resampled"]):
            kind="checked_no_resample"
        elif k in ("staged_yaw","staged_raise_mm") and not any(counts["stage_pose"]):
            kind="staged_pose_not_reached"
        elif "proposed" in names and not any(counts["reach"]):
            kind="proposal_only"
        else:
            kind="event_observed"
        details[k]=dict(status=kind, counts=counts)
    return details
