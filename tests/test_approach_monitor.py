import unittest
from rsi_loop.approach_monitor import BOTTLES, Plan, Rule, fit, read_plan


class PlanningTest(unittest.TestCase):
    def stream(self):
        yield "BOTTLES "+repr(dict.fromkeys(BOTTLES, None))
        yield "folded-back approach rejected bottles3 right [1.0,0,0]"
        yield "no grasp bottles3 left unavailable"
        yield "ARMS "+repr(dict.fromkeys(BOTTLES, "left"))
        yield "ORDER "+repr(list(BOTTLES))+" blockers "+repr(
            {"bottles1":["bottles3"],"bottles2":[],"bottles3":[]})
        raise AssertionError("Read a future action")

    def test_cut_and_directed_edges(self):
        n,x=read_plan(self.stream())
        self.assertEqual(n,5)
        self.assertEqual(x["bottles1"],Plan(0,False,True))
        self.assertEqual(x["bottles3"],Plan(2,True,False))
        self.assertTrue(Rule(2,"blocks").predict(x["bottles3"]))
        self.assertFalse(Rule(2,"blocks").predict(x["bottles1"]))

    def test_requires_two_layouts_and_rejects_false_alarms(self):
        signal=Plan(2,True,False)
        rows=[("same",signal,True)]*9
        self.assertEqual(fit(rows),Rule())
        rows.append(("other",signal,True))
        self.assertTrue(fit(rows).predict(signal))
        self.assertEqual(fit(rows+[("new",signal,False)]),Rule())

    def test_conjunction(self):
        rows=[("x",Plan(2,False,False),False),("y",Plan(1,True,False),False),
              ("p",Plan(2,True,False),True),("q",Plan(2,True,False),True)]
        self.assertEqual(fit(rows),Rule(2,"blocks"))

    def test_bad_prefix(self):
        with self.assertRaises(ValueError):
            read_plan(["GRASP bottles1 left"])
        with self.assertRaises(ValueError):
            read_plan(["BOTTLES "+repr(dict.fromkeys(BOTTLES,None)),"no grasp bad left x"])
        with self.assertRaises(ValueError):
            Rule(1,"unknown")
        with self.assertRaises(TypeError):
            Rule().predict({"final_success":True})
