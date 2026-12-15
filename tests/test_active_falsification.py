"""The benchmark must not leak correctness, condition on a hit or spend extra queries."""
from dataclasses import replace
from itertools import permutations
from statistics import fmean
import unittest

from experiments.active_inquiry import Case, synthetic


def scene():
    training = {f"r{i}": {"A": True, "B": True, "C": False, "D": False, "E": True,
                           "K": True, "L": False, "M": True} for i in range(6)}
    return Case(71, training, {"A": True, "B": True, "C": False, "D": False, "E": True},
                {"K": True, "L": False, "M": True})


class BenchmarkTests(unittest.TestCase):
    def test_selecting_an_object_sees_no_held_measurement_and_retests_the_failed_law(self):
        from experiments.counterexample_search import evaluate
        rows = {str(i): {"A": i < 4, "B": i < 4 or i == 7, "C": i >= 4} for i in range(8)}
        cases = {n: Case(i, rows, {"A": True, "B": i == 0, "C": i == 1},
                         {"R": False, "S": False, "T": False}) for i, n in enumerate(("候选1", "候选2"))}
        trial = evaluate(cases, "B")
        self.assertEqual((trial["queries"], trial["choices"], trial["changed"]), (1, 2, 1))
        self.assertEqual((trial["refuted"], trial["original"], trial["random"], trial["retired"]), (1, 0, .5, 1))
        reversed_truth = {n: replace(c, available=dict(c.available, B=not c.available["B"]))
                          for n, c in cases.items()}
        twin = evaluate(reversed_truth, "B")
        self.assertEqual((twin["refuted"], twin["original"], twin["changed"]), (0, 1, 1))
        self.assertEqual(evaluate(cases, "R")["queries"], 0)
        self.assertEqual(evaluate({"一个": scene()}, "A")["choices"], 1)

    def test_global_audit_has_no_target_and_cannot_equate_agreement_with_correctness(self):
        from experiments.global_review import conduct
        observed = {name: {"A": True, "B": True, "C": True} for name in "甲乙丙"}
        observed["丁"] = {"A": True, "B": False, "C": True}
        truth = {**observed, "丁": {"A": True, "B": True, "C": True}}
        accurate = conduct(observed, truth, "accurate")
        self.assertEqual((accurate["repaired"], accurate["remaining"]), (1, 0))
        for mode, added, reads in (("misled", 1, 1), ("independent", 0, 2), ("shared", 1, 2)):
            test = conduct(observed, observed, mode)
            self.assertEqual((test["new"], test["readings"]), (added, reads))
        self.assertIs(observed["丁"]["B"], False)

    def test_global_trials_keep_empty_queries_and_abstentions(self):
        from experiments.global_review import conduct
        no_data = {"甲": {"A": True}, "乙": {"B": False}}
        self.assertEqual(conduct(no_data, no_data, "accurate")["queries"], 0)
        matrix = {name: {"A": True, "B": False} for name in "甲乙丙"}
        matrix["丁"] = {"A": True}
        result = conduct(matrix, matrix, "independent")
        self.assertEqual((result["queries"], result["readings"], result["remaining"]), (1, 1, 0))
        self.assertNotIn("B", matrix["丁"])

    def test_closed_loop_finds_one_bad_measurement_and_stops_after_repair(self):
        from experiments.active_falsification import evaluate
        result = evaluate(scene(), "corrupt")
        self.assertEqual(result["active"]["repaired"], 1)
        self.assertEqual(result["active"]["queries"], 1)
        self.assertEqual(result["active"]["first_hit"], 1)
        self.assertEqual(result["active"]["remaining"], 0)
        self.assertAlmostEqual(result["random"]["remaining"], .8)
        self.assertEqual(result["passive"]["remaining"], 1)

    def test_clean_no_query_is_in_the_denominator_and_budget_is_always_matched(self):
        from experiments.active_falsification import evaluate, summarize
        cases = [evaluate(scene(), "clean")]
        self.assertTrue(all(row["queries"] == 0 for row in cases[0].values()))
        cases += [evaluate(case, "corrupt") for case in synthetic(5102)]
        for result in cases:
            k = result["active"]["queries"]
            self.assertLessEqual(k, 2)
            for name, row in result.items():
                self.assertEqual(row["queries"], 0 if name == "passive" else k)
                self.assertAlmostEqual(row["remaining"], result["passive"]["remaining"] - row["repaired"] + row["new"])
        self.assertEqual(summarize(cases)["targets"], 9)

    def test_first_bad_recheck_and_random_expectation_are_scored_against_real_truth(self):
        from experiments.active_falsification import random_control, score
        case = scene()
        wrong = dict(case.available, B=False)
        for bad in (True, False):
            for k in (0, 1, 2):
                computed = random_control(case, wrong, k, bad)
                rows = [score(case, wrong, order, bad) for order in permutations(wrong, k)]
                for key in computed:
                    self.assertAlmostEqual(computed[key], fmean(row[key] for row in rows), places=12)

    def test_held_out_signs_never_participate_in_selection_or_refutation(self):
        from experiments.active_falsification import discovery, evaluate
        case = synthetic(5103)[2]
        twin = replace(case, sealed={k: not v for k, v in case.sealed.items()})
        for mode in ("corrupt", "clean", "bad_review", "three", "extended"):
            a = evaluate(case, mode)
            b = evaluate(twin, mode)
            for arm in a:
                a[arm].pop("brier")
                b[arm].pop("brier")
            self.assertEqual(a, b)
        self.assertEqual(discovery(case), discovery(twin))
        with self.assertRaises(ValueError):
            evaluate(replace(case, available={**case.available, **case.sealed}), "corrupt")

    def test_counterexample_is_counted_only_when_the_claim_is_retested(self):
        from experiments.active_falsification import discovery
        control = scene()
        self.assertEqual(discovery(control)["refuted"], 0)
        opposite = replace(control, available={k: not v for k, v in control.available.items()})
        self.assertEqual(discovery(opposite)["queries"], 0)

    def test_early_error_auditor_sees_no_order_and_only_touches_the_chosen_sign(self):
        from experiments.early_errors import CONDITIONS, _history, _pick, evaluate
        case = synthetic(5101)[0]
        for condition in CONDITIONS:
            order, recorded = _history(case, condition)
            issue = _pick(case.training, set(case.available), recorded, impact=True)
            self.assertEqual(issue, _pick(case.training, set(case.available),
                                          dict(reversed(list(recorded.items()))), impact=True))
            self.assertNotIn(issue.feature, case.sealed)
            report = evaluate(case, condition)
            wrong = {f for f, answer in recorded.items() if answer != case.available[f]}
            self.assertEqual(report["errors"], int(condition != "clean"))
            self.assertEqual(report["active"]["repaired"], int(issue.feature in wrong))
            self.assertAlmostEqual(report["random"], len(wrong) / len(order))
            self.assertEqual(report["first"], int(condition == "first") if condition != "random"
                             else int(order[0] in wrong))
            self.assertEqual(evaluate(case, condition, anchor=True)["active"]["anchor_changed_choice"], 0)

    def test_both_the_frozen_and_current_rankings_can_be_scored_on_the_same_three_answers(self):
        from experiments.active_falsification import discovery, evaluate
        case = synthetic(5101)[0]
        initial = evaluate(case, "three")
        current = evaluate(case, "three", current=True)
        self.assertEqual(initial["passive"], current["passive"])
        self.assertEqual(initial["active"]["queries"], 0)
        self.assertEqual(current["active"]["queries"], 2)
        self.assertEqual(current["active"]["repaired"], 1)
        self.assertAlmostEqual(current["random"]["repaired"], 2 / 3)
        twin = replace(case, sealed={k: not v for k, v in case.sealed.items()})
        self.assertEqual(discovery(case, current=True), discovery(twin, current=True))
