import math
import unittest

from rsi_loop.lift_monitor import Feedback, Lift, Rule, fit, metrics, update


class MonitorTests(unittest.TestCase):
    def test_strict_cut_validates_observation(self):
        with self.assertRaises(ValueError):
            Lift.from_log(.040, (0,0,0), (.1,.1,.5), True)
        with self.assertRaises(ValueError):
            Lift(41, math.inf, True)
        with self.assertRaises(TypeError):
            Lift(41, 100, 1)
        x = Lift.from_log(.041, (.03,.04,.8), (0,0,.5), True)
        self.assertEqual(x, Lift(41, 50., True))
        self.assertTrue(Rule("gap_ge",50).predict(x))
        self.assertFalse(Rule("gap_ge",51).predict(x))
        self.assertTrue(Rule("rise_le",41).predict(x))
        self.assertFalse(Rule("under_false").predict(x))

    def test_disallow_code_labels_and_non_numeric_thresholds(self):
        for rule in (("execute",1), ("gap_ge",251), ("gap_ge",-1), ("continue",1), ("rise_le",True)):
            with self.assertRaises(ValueError):
                Rule(*rule)
        with self.assertRaises(TypeError):
            Rule().predict({"official_success":True})
        with self.assertRaises(TypeError):
            metrics([(True,None)])

    def test_guard_catches_new_false_alert_even_with_net_gain(self):
        bad = [Feedback(str(i),Lift(100,90,True),True) for i in range(3)]
        good = Feedback("ok",Lift(100,50,True),False)
        records = bad+[good]
        rule, receipt = update(Rule(),records,Rule("gap_ge",40))
        self.assertFalse(receipt["accepted"])
        self.assertEqual(receipt["new_false_alerts"],1)
        self.assertEqual(rule, Rule())
        rule, receipt = update(rule, records)
        self.assertTrue(receipt["accepted"])
        self.assertEqual(rule, Rule("gap_ge",70))
        self.assertEqual(receipt["after"]["fp"],0)
        self.assertFalse(update(rule,records)[1]["accepted"])

    def test_update_is_conservative_without_both_labels(self):
        self.assertEqual(fit([]), Rule())
        self.assertEqual(fit([Feedback("x",Lift(100,200,False),True)]),Rule())
        self.assertIsNone(metrics([])["recall"])
        self.assertIsNone(metrics([(False,True)])["precision"])
        self.assertEqual(metrics([(True,False),(False,False)])["false_positive_rate"],.5)

    def test_layout_replication_does_not_change_max_margin_solution(self):
        a = Feedback("a",Lift(80,10.,True),False)
        b = Feedback("b",Lift(80,110.,True),True)
        self.assertEqual(fit([a,b]),fit([a]*7 + [b]))


if __name__ == "__main__":
    unittest.main()
