import math
import unittest

from rsi_loop.prediction import DisabledPredictor, DisabledScorer, PredictionUnavailable
from rsi_loop.selection import allocate, assess_coverage


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {"id": "A", "program_sha256": "a" * 64, "edit_sites": ["GRASP_MULTS"]}
        self.probe = {
            "kind": "runtime_probe",
            "program_sha256": "a" * 64,
            "action_semantics_verified": True,
            "planner_isolated": True,
            "prefix_changed": True,
            "required_event": "bottle_lifted",
            "events_within_horizon": ["approach", "gripper_closed", "bottle_lifted"],
            "effect_after_feedback": False,
            "frame_visible": True,
        }

    def state(self, probe=None, **kwargs):
        return assess_coverage(self.candidate, self.probe if probe is None else probe, True, **kwargs)["state"]

    def test_changed_approach_does_not_cover_lift(self):
        self.probe["events_within_horizon"] = ["approach"]
        self.assertEqual(self.state(), "deferred")

    def test_later_retry_is_not_rejected(self):
        self.probe.update(effect_after_feedback=True, prefix_changed=False)
        self.assertEqual(self.state(), "deferred")

    def test_backend_and_missing_probe_fail_closed(self):
        self.assertEqual(assess_coverage(self.candidate, self.probe, False)["state"], "unknown")
        self.assertEqual(assess_coverage(self.candidate, None, True)["state"], "unknown")

    def test_program_identity_is_bound(self):
        self.probe["program_sha256"] = "b" * 64
        self.assertEqual(self.state(), "unknown")

    def test_current_context_is_bound_when_supplied(self):
        self.candidate.update(task="adjust_bottle", seed=3, context_id="start-3")
        self.probe.update(task="adjust_bottle", seed=3, context_id="start-4")
        self.assertEqual(self.state(), "unknown")
        self.probe["context_id"] = "start-3"
        self.assertEqual(self.state(), "local_visible")

    def test_fixture_requires_explicit_demo_mode(self):
        self.probe["kind"] = "fixture"
        self.assertEqual(self.state(), "unknown")
        self.assertEqual(self.state(allow_fixture=True), "local_visible")

    def test_qualification_booleans_cannot_be_truthy_strings(self):
        self.probe["action_semantics_verified"] = "false"
        self.assertEqual(self.state(), "unknown")

    def test_invisible_event_is_unknown(self):
        self.probe["frame_visible"] = False
        self.assertEqual(self.state(), "unknown")

    def test_planning_side_effects_prevent_qualification(self):
        self.probe["planner_isolated"] = False
        self.assertEqual(self.state(), "unknown")

    def test_complete_local_event_is_not_complete_patch_claim(self):
        report = assess_coverage(self.candidate, self.probe, True)
        self.assertEqual(report["state"], "local_visible")
        self.assertIn("full-patch success is unproven", report["reason"])


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
        self.coverage = {
            "A": {"state": "local_visible"},
            "B": {"state": "local_visible"},
            "C": {"state": "deferred"},
        }

    def test_uncovered_slot_survives_low_or_misleading_score(self):
        result = allocate(self.candidates, self.coverage, {"A": 0.2, "B": 0.8, "C": -100.0}, 2)
        self.assertEqual(result["selected"], ["B", "C"])
        self.assertEqual(result["deferred"], ["A"])

    def test_missing_or_nonfinite_scores_keep_group_order(self):
        for bad in (None, math.nan, math.inf, -math.inf, True, "0.9"):
            with self.subTest(bad=bad):
                scores = {"A": bad, "B": 0.8}
                result = allocate(self.candidates, self.coverage, scores, 2)
                self.assertEqual(result["selected"], ["A", "C"])
                self.assertEqual(result["ranking_mode"], "stable_input_order")

    def test_empty_groups_return_unused_slots(self):
        result = allocate(self.candidates, {}, {}, 2)
        self.assertEqual(result["selected"], ["A", "B"])
        all_visible = {cid: {"state": "local_visible"} for cid in ("A", "B", "C")}
        result = allocate(self.candidates, all_visible, {"A": 0.2, "B": 0.8, "C": 0.5}, 2)
        self.assertEqual(result["selected"], ["B", "C"])

    def test_large_budget_and_zero_budget(self):
        result = allocate(self.candidates, self.coverage, {}, 20)
        self.assertEqual(set(result["selected"]), {"A", "B", "C"})
        self.assertEqual(result["deferred"], [])
        result = allocate(self.candidates, self.coverage, {}, 0)
        self.assertEqual(result["selected"], [])
        self.assertEqual(result["deferred"], ["A", "B", "C"])

    def test_ties_keep_order(self):
        result = allocate(self.candidates, self.coverage, {"A": 0.5, "B": 0.5}, 2)
        self.assertEqual(result["selected"], ["A", "C"])

    def test_unknowns_share_reserved_queue(self):
        self.coverage["C"] = {"state": "unknown"}
        result = allocate(self.candidates, self.coverage, {"A": 0.2, "B": 0.8}, 2)
        self.assertEqual(result["selected"], ["B", "C"])

    def test_duplicate_ids_fail(self):
        with self.assertRaises(ValueError):
            allocate([{"id": "A"}, {"id": "A"}], {}, {}, 2)

    def test_negative_fractional_and_boolean_budgets_fail(self):
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                allocate(self.candidates, self.coverage, {}, bad)
        with self.assertRaises(ValueError):
            allocate(self.candidates, self.coverage, {}, 2, reserved_uncovered=-1)


class DisabledBackendTests(unittest.TestCase):
    def test_disabled_backends_never_invent_score_or_video(self):
        with self.assertRaises(PredictionUnavailable):
            DisabledPredictor().predict(None)
        with self.assertRaises(PredictionUnavailable):
            DisabledScorer().score(None, "adjust the bottle")


if __name__ == "__main__":
    unittest.main()
