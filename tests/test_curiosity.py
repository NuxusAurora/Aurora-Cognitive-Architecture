"""Small counterexamples with exact predictions. No trained network or held-out truth."""
import math
import unittest

import numpy as np

from brain.curiosity import Observations, choose, rank_tests


def crossroads(known="", absent=""):
    # Gate splits two branches. Each branch has its own useful follow-up.
    rows = {"甲": set("SPXA"), "乙": set("SPB"), "丙": set("SYA"), "丁": set("SB")}
    checks = {n: set("SPXYAB") - row for n, row in rows.items()}
    return Observations({**rows, "新": set("S" + known)}, {**checks, "新": set(absent)})


class InformationGainTests(unittest.TestCase):
    def test_screen_rejects_independent_splits_and_leaves_explicit_gaps_available(self):
        yes, no = {"新": {"S"}}, {}
        for i in range(32):
            row = {f for j, f in enumerate("ABCD") if i & (1 << j)}
            yes[str(i)] = row | {"S"}
            no[str(i)] = set("ABCD") - row
        data = Observations(yes, no)
        self.assertTrue(rank_tests(data.compare("新")))
        self.assertIsNone(choose(data))
        self.assertEqual(choose(data, focus="新", needed=("A",)).kind, "gap")
        for i in range(32):
            (yes if i % 2 else no)[str(i)].add("E")
        supported = choose(Observations(yes, no))
        self.assertEqual(supported.feature, "A")
        gate = supported.basis["association"]
        self.assertEqual((gate["partner"], gate["counts"], gate["pairs"]), ("E", [16, 0, 0, 16], 10))
        self.assertLess(gate["p"], .005)

    def test_two_sided_exact_counts_use_only_jointly_observed_cells(self):
        from brain.curiosity import exact_probability
        self.assertAlmostEqual(exact_probability(8, 2, 1, 5), .034965034965034975)
        self.assertAlmostEqual(exact_probability(6, 2, 1, 4), .10256410256410257)
        self.assertEqual(exact_probability(0, 0, 2, 4), 1)
        yes, no = {"Z": {"S"}}, {}
        for i in range(32):
            n = str(i)
            yes[n], no[n] = {"S"}, set()
            (yes if i % 2 else no)[n].add("L" if i < 16 else "R")
        self.assertIsNone(choose(Observations(yes, no), focus="Z"))

    def test_balanced_test_has_reconstructible_entropy_gain(self):
        data = Observations({"甲": {"联机", "配音"}, "乙": {"联机"}, "丙": {"联机"}}, {"乙": {"配音"}})
        issue = choose(data)
        self.assertEqual((issue.kind, issue.target, issue.feature), ("distinguish", "丙", "配音"))
        score = issue.basis
        self.assertAlmostEqual(score["before_bits"], 1)
        self.assertAlmostEqual(score["peer_bits"], 1 + .9 * math.log2(.9) + .1 * math.log2(.1))
        self.assertAlmostEqual(score["other_bits"], 0)
        self.assertEqual(score["other_predictions"], [])
        self.assertTrue(all(row["matches"] == ["联机"] for row in score["hypotheses"]))
        self.assertAlmostEqual(score["peer_bits"], 1 - .5 * (score["yes_bits"] + score["no_bits"]))
        self.assertEqual(score["yes"], score["no"])
        self.assertEqual([h["name"] for h in score["hypotheses"]], ["乙", "甲"])
        self.assertIsNone(choose(data, attempted={issue.key}))

    def test_unchecked_peer_is_neutral_and_conflicting_measurements_cannot_vote(self):
        data = Observations({n: set(row) for n, row in zip("甲乙丙丁戊", ("SAP", "SA", "SA", "SAP", "SA"))},
                            {"乙": {"P"}, "丁": {"P"}})
        self.assertEqual(choose(data).kind, "conflict")
        test = choose(data, focus="戊")
        b = test.basis
        self.assertEqual([b[k] for k in ("yes", "no", "prediction")], [1, 1, .5])
        self.assertEqual(sum(h["observation"] == "unknown" for h in b["hypotheses"]), 2)
        self.assertIsNone(choose(data, focus="丁", attempted={("profile", "丁", "P")}))
        self.assertEqual(choose(data, focus="戊", needed=("A", "P")).kind, "gap")
        self.assertIsNone(choose(data, focus="陌生", needed=("P",)))
        self.assertIsNone(choose(data, focus="乙", needed=("P",)))

    def test_no_shared_cue_no_cross_domain_questions_and_no_singleton_leak(self):
        data = Observations({"甲": set("AB"), "乙": set("AC"), "丙": set("A"), "丁": set("BC")}, {})
        self.assertIsNone(choose(data, focus="丙"))
        self.assertIsNone(choose(Observations({}, {})))
        self.assertIsNone(choose(Observations({"甲": set("A"), "乙": set("ABC")}, {})))
        yes = {"甲": set("SAB"), "乙": set("SAB"), "丙": {"S"}}
        check = choose(Observations(yes, {}))
        self.assertEqual(check.kind, "corroborate")
        self.assertAlmostEqual(check.basis["score"], 0)
        yes["丙"].add("A")
        self.assertIsNone(choose(Observations(yes, {}), focus="丙"))

    def test_information_about_other_terms_matches_two_counterfactual_updates(self):
        data = crossroads()
        first = data.compare("新")
        for test in first.options():
            present = crossroads(test.feature).compare("新")
            absent = crossroads("", test.feature).compare("新")
            def entropy(c):
                return sum(-p * math.log2(p) - (1 - p) * math.log2(1 - p)
                           for f, p in c.predict().items() if f != test.feature)
            gain = entropy(first) - test.prediction * entropy(present) - (1 - test.prediction) * entropy(absent)
            self.assertAlmostEqual(test.other_bits, gain)
            self.assertGreaterEqual(test.other_bits, 0)
        np.testing.assert_allclose(first.weights, [.25] * 4)
        self.assertEqual(set(first.predict()), set("PXYAB"))

    def test_asking_changes_with_intervention_and_input_order_does_not(self):
        # The same split controls two pairs of associated properties.
        base = {"X1": "SGUP", "X2": "SGU", "X3": "SQ", "X4": "S"}
        def rows(known, missing, reverse=False):
            pairs = list(base.items())
            positive = {n: set(fs) for n, fs in (pairs[::-1] if reverse else pairs)}
            negative = {n: set("SGUPQ") - fs for n, fs in positive.items()}
            return Observations({**positive, "Z": set("S" + known)}, {**negative, "Z": set(missing)})
        first = choose(rows("", ""))
        self.assertEqual(first, choose(rows("", "", True)))
        self.assertEqual(first.feature, "G")
        self.assertAlmostEqual(first.basis["other_bits"],
                               sum(item["gain_bits"] for item in first.basis["other_predictions"]))
        self.assertEqual(first.basis["other_predictions"][0]["feature"], "U")
        self.assertEqual(first.basis["hypotheses"][0]["matches"], ["S"])
        self.assertEqual(choose(rows("G", "")).feature, "P")
        self.assertEqual(choose(rows("", "G")).feature, "Q")
        self.assertEqual(choose(rows("G", "")).basis["hypotheses"][2]["mismatches"], ["G"])
        self.assertEqual(choose(rows("G", ""), focus="Z", needed=("Q",)).feature, "Q")
        self.assertEqual(rank_tests(rows("", "").compare("Z"), excluded={"U", "G"})[0][1].feature, "P")

    def test_comparison_is_bounded_without_truncating_disputed_facts(self):
        many = {f"F{i}" for i in range(260)}
        large = Observations({"甲": many, "乙": many, "丙": {"F1"}}, {})
        self.assertFalse(large.within_limit)
        self.assertIsNone(choose(large))
        self.assertEqual(choose(large, focus="丙", needed=("F2",)).kind, "gap")
        extreme = Observations({"甲": set(list(sorted(many))[:255]), "乙": {"F0"}, "丙": {"F0", "last"}},
                               {"乙": set(list(sorted(many))[:255]) - {"F0"}})
        self.assertTrue(extreme.within_limit)
        self.assertTrue(np.isfinite(extreme.compare("甲").explain("last")["no_bits"]))
