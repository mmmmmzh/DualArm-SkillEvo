"""Tests for matching time, units, strict inequalities and abstention."""
from __future__ import annotations
import math
import unittest
from rsi_loop.release_monitor import in_range, Feedback, Lookup, fit


class TestRelease(unittest.TestCase):
    def test_boundaries(self):
        self.assertTrue(in_range([-.45,0.,.21]))
        for xyz in [[-.45,0,.20],[-.45,0,.70],[-.45,.325,.30],[-.68,0,.25]]:
            self.assertFalse(in_range(xyz))

    def test_invalid_poses(self):
        for bad in [[0,1],None,[0,0,True],[0,math.nan,.3],[0,0,math.inf]]:
            with self.assertRaises(ValueError):
                in_range(bad)

    def test_skip_really_hides_pose(self):
        policy=Lookup(on_positive=True)
        self.assertEqual(policy.forecast(False,lambda:self.fail("queried unavailable information")),(True,False))
        self.assertEqual(Lookup().forecast(True,lambda:self.fail("unexpected read")),(False,False))
        with self.assertRaises(TypeError):
            policy.forecast(1,lambda:None)

    def test_exactly_one_read(self):
        history=[]
        def pose():
            history.append(1)
            return (-.45,0.,.199)
        self.assertEqual(Lookup(True).forecast(True,pose),(True,True))
        self.assertEqual(history,[1])

    def test_repeats_do_not_count_as_layouts(self):
        a=Feedback("L01",True,False,False)
        b=Feedback("L02",True,False,False)
        self.assertEqual(fit([a]*20)[0],Lookup())
        self.assertEqual(fit([a,b])[0],Lookup(True))

    def test_weighting_and_preserve_on_tie(self):
        a=Feedback("a",True,False,False)
        b=Feedback("b",True,False,False)
        c=Feedback("c",True,False,True)
        d=Feedback("d",True,False,True)
        self.assertEqual(fit([a,b]+[c]*50)[0],Lookup(True))
        self.assertEqual(fit([a,b,c,d])[0],Lookup())
        self.assertEqual(fit([])[0],Lookup())

    def test_separate_signals(self):
        changes=[Feedback(k,False,True,True) for k in ("x","y")]
        self.assertEqual(fit(changes)[0],Lookup(False,True))
        with self.assertRaises(ValueError):
            Feedback("x",True,True,0)
