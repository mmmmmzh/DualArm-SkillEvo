"""A clean move return can coexist with a failed approach to the bottle."""
from __future__ import annotations
import unittest
from rsi_loop import approach_evidence as diagnostics


SAMPLE = """
STALL_TOL=0.03
TIP_AHEAD=0.12
GRIP_RAISE=0.02
"""
PRINTED = """
[goto] right commanded [0.1, 0.1, 0.82] achieved [0.04, 0.1, 0.82] miss 6.0 cm 14 deg
 stopped short bottles3 right tip [0.04, 0.1, 0.82] target [0.1, 0.1, 0.82] off 0.06
DONE leftover 1
Generated program:
 stopped short bottles2 left tip [0, 0, 0] target [0, 0, 0] off 0
"""


def fixture():
    names=["sample_grasp_pose",*diagnostics.TAG]
    results=[[[.1,.1,.80],[1,0,0,0]],True,{}, {},False,True]
    return [dict(step=i,function=f,args={"arg0":"bottles3" if i==0 else "right"},
                 result={"result":results[i]}) for i,f in enumerate(names)]


class TestApproachEvidence(unittest.TestCase):
    def test_true_motion_false_retreat(self):
        data=diagnostics.analyse(SAMPLE,PRINTED,fixture())
        self.assertEqual(len(data["stops"]),1)
        s=data["stops"][0]
        self.assertEqual(s["sample_step"],0)
        self.assertTrue(s["approach_return"])
        self.assertFalse(s["retreat_return"])
        self.assertEqual(s["observation_steps"],[2,3])
        self.assertEqual(s["adjacent_logged_moves"][0]["error_mm"],60)

    def test_generic_warning_not_abort(self):
        data=diagnostics.analyse(SAMPLE,PRINTED.split(" stopped")[0]+"DONE leftover 0",[])
        self.assertEqual(len(data["messages_over_tolerance"]),1)
        self.assertFalse(data["stops"])

    def test_invalid_control_values(self):
        for old,new in [("0.03","0.04"),("0.02","0.06"),("0.12","0.13")]:
            with self.assertRaises(ValueError):
                diagnostics.analyse(SAMPLE.replace(old,new),PRINTED,fixture())

    def test_missing_or_wrong_branch(self):
        for index,field,new in [(1,"args",dict(arg0="left")),(4,"function","close_gripper"),
                                (0,"args",dict(arg0="bottles1")),(3,"step",9),(1,"result",dict(result=False))]:
            trace=fixture()
            trace[index][field]=new
            with self.assertRaises(ValueError):
                diagnostics.analyse(SAMPLE,PRINTED,trace)

    def test_bad_or_incomplete_log(self):
        for text in (PRINTED.replace("off 0.06","off 0.03"),
                     PRINTED.split("DONE")[0],PRINTED.replace("miss 6.0","miss 8.0")):
            with self.assertRaises(ValueError):
                diagnostics.analyse(SAMPLE,text,fixture())
