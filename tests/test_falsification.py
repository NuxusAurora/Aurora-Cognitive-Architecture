"""Check counterevidence before exposing an answer to the selector."""
import random
import unittest

from brain.curiosity import Observations
from brain.exploration import find_inquiry


def panel(extra=(), count=3):
    return [(f"我观察到《参{i}》有哺乳、毛发", True) for i in range(count)] + [
        (f"我观察到《参{i}》没有产卵", True) for i in range(count)] + [
        ("我观察到《水鸟》没有哺乳", True), ("我观察到《水鸟》有产卵", True),
        ("我观察到《新》有哺乳", True), *((text, True) for text in extra)]


class FalsificationTests(unittest.TestCase):
    def test_vectorized_scores_match_an_independent_row_by_row_check(self):
        from brain.falsification import select
        rng = random.Random(5100)
        terms = tuple("ABCDEFGH")
        checked = 0
        for _ in range(40):
            rows = {str(i): {f: rng.choice([True, True, False, False, None]) for f in terms}
                    for i in range(15)}
            data = Observations(*({n: {f for f, value in row.items() if value is sign}
                                   for n, row in rows.items()} for sign in (True, False)))
            offers = []
            select(data, ranking=offers)
            scores = {}
            for n, row in rows.items():
                for feature, stored in row.items():
                    weights = {True: [], False: []}
                    for cue, value in row.items():
                        if cue == feature or value is None:
                            continue
                        others = [r for name, r in rows.items() if name != n and r[feature] is not None]
                        same = [r[feature] for r in others if r[cue] is value]
                        opposite = [r[feature] for r in others if r[cue] is not value and r[cue] is not None]
                        if len(same) < 3:
                            continue
                        prediction = same.count(True) > same.count(False)
                        s, d = same.count(prediction), same.count(not prediction)
                        if s / len(same) < .8 or (stored is None and d):
                            continue
                        weight = (s - d) / (len(same) + 2) * (1 + opposite.count(not prediction) / (len(opposite) + 2))
                        weights[prediction].append(weight)
                    if stored is None:
                        score = sum(max(values, default=0.) for values in weights.values())
                    else:
                        score = (sum(sorted(weights[not stored])[-2:]) - sum(sorted(weights[stored])[-2:]))
                    if round(score, 12) > 0:
                        scores[n, feature] = score
                    checked += 1
            self.assertEqual(set(scores), {(p.target, p.feature) for p in offers})
            for proposal in offers:
                self.assertAlmostEqual(proposal.score, scores[proposal.target, proposal.feature], places=12)
        self.assertEqual(checked, 4800)

    def test_limits_and_no_use_of_an_unreliable_field(self):
        from brain.falsification import select
        self.assertIsNone(select(Observations({"a": set(map(str, range(257)))}, {}),
                                 focus="a", needed=("1",)))
        self.assertIsNone(select(Observations({str(i): {"A"} for i in range(129)}, {})))
        with self.assertRaisesRegex(ValueError, "可靠"):
            find_inquiry(type("Failure", (), {"read": lambda self, key: None})(), challenge=True)

    def test_an_unchecked_high_impact_record_can_be_challenged_before_a_disagreement(self):
        from brain.falsification import select
        # A predicts two unmeasured consequences but the second observation Z is unrelated.
        rows = {str(i): {"A": i < 16, "B": i < 16, "C": i >= 16, "Z": i % 2 == 1}
                for i in range(32)}
        for sign in (True, False):
            rows["新"] = {"A": sign, "Z": True}
            data = Observations(*({n: {f for f, v in row.items() if v == s} for n, row in rows.items()}
                                  for s in (True, False)))
            issue = select(data, focus="新")
            self.assertEqual(issue.feature, "A")
            self.assertEqual(issue.kind, "challenge")
            self.assertIs(issue.basis["claim"], sign)
            self.assertEqual(issue.basis["rules"], [])
            impact = issue.basis["impact"]
            self.assertEqual([e["feature"] for e in impact], ["B", "C"])
            self.assertEqual(impact[0]["counts"], [16, 0, 0, 16])
            self.assertEqual(impact[1]["counts"], [0, 16, 16, 0])
            self.assertTrue(all(e["p"] * e["pairs"] <= .05 for e in impact))
            self.assertAlmostEqual(issue.basis["score"], 2 * (16 / 18) ** 2)
            self.assertNotEqual(select(data, focus="新", reviewed={("新", "A")}).feature, "A")
            self.assertNotEqual(select(data, focus="新", impact=False).feature, "A")
            anchored = Observations({n: fields | {"同行"} for n, fields in data.yes.items()}, data.no)
            self.assertEqual(select(anchored, focus="新").feature, issue.feature)
            self.assertEqual(select(anchored, focus="新").basis["impact"], impact)

    def issue(self, events, **options):
        return find_inquiry(object(), events=events, challenge=True, focus="新", **options)[0]

    def test_reopens_a_settled_answer_without_a_direct_conflict(self):
        events = panel(["我观察到《新》有产卵、游泳"])
        issue = self.issue(events)
        self.assertEqual((issue.target, issue.feature, issue.kind), ("新", "产卵", "challenge"))
        self.assertIs(issue.basis["recorded"], True)
        self.assertIs(issue.basis["refuted_by"], False)
        self.assertEqual(issue.basis["evidence"], ["我观察到《新》有产卵、游泳"])
        rule = issue.basis["rules"][0]
        self.assertEqual((rule["cue"], rule["positive"], rule["predicts"]), ("哺乳", True, False))
        self.assertEqual((rule["support"], rule["exceptions"]), (["参0", "参1", "参2"], []))
        self.assertEqual((rule["contrast"], rule["opposite"]), (1, 1))
        self.assertAlmostEqual(issue.basis["score"], 3 / 5 * (1 + 1 / 3))

    def test_missing_is_a_conjecture_not_a_fact_and_a_single_counterexample_retires_it(self):
        before = panel()
        issue = self.issue(before)
        self.assertEqual((issue.kind, issue.feature), ("counterexample", "产卵"))
        self.assertIsNone(issue.basis["recorded"])
        self.assertIs(issue.basis["claim"], False)
        self.assertIs(issue.basis["refuted_by"], True)
        after = before + [("我观察到《另》有哺乳、产卵", True)]
        self.assertIsNone(self.issue(after, needed=("产卵",)))
        self.assertEqual(before, panel())

    def test_excluding_the_whole_target_and_both_signs_of_a_dispute(self):
        events = panel(["我观察到《新》有产卵"] * 5 + ["我观察到《参2》有产卵",
                       "我观察到《漏》有哺乳", "我观察到《参1》没有产卵"])
        self.assertIsNone(self.issue(events, attempted={("profile", "新", "毛发")}))
        without_cue = [pair for pair in panel(["我观察到《新》有产卵"]) if "《新》有哺乳" not in pair[0]]
        self.assertIsNone(self.issue(without_cue))
        self.assertIsNone(self.issue(panel(["我观察到《新》有产卵", "我观察到《新》没有产卵"]),
                                     needed=("产卵",)))

    def test_two_known_signs_and_two_explicitly_negative_cues(self):
        from brain.falsification import select
        data = Observations({f"对照{x}": {"乙"} for x in range(4)},
                            {**{f"对照{x}": {"甲", "丙"} for x in range(4)}, "目标": {"甲", "乙", "丙"}})
        issue = select(data)
        self.assertEqual((issue.target, issue.feature), ("目标", "乙"))
        self.assertIs(issue.basis["refuted_by"], True)
        self.assertEqual([r["cue"] for r in issue.basis["rules"]], sorted(["甲", "丙"]))
        self.assertTrue(all(r["positive"] is False for r in issue.basis["rules"]))

    def test_a_live_opposing_prediction_is_preferred_to_more_easy_confirmations(self):
        events = panel(["我观察到《新》有羽毛"] + [f"我观察到《鸟{i}》有羽毛、产卵" for i in range(4)]
                       + [f"我观察到《鸟{i}》有眼睛" for i in range(4)])
        issue = self.issue(events)
        self.assertEqual(issue.feature, "产卵")
        self.assertEqual({rule["predicts"] for rule in issue.basis["rules"]}, {True, False})
        from brain.falsification import assess
        for response in (True, False):
            result = assess(issue, response)
            defeated = [r for r in result["rule_checks"] if r["refuted"]]
            self.assertEqual(len(defeated), 1)
            self.assertIs(defeated[0]["predicts"], not response)
        self.assertNotEqual(self.issue(events, attempted={issue.key}).feature, issue.feature)

    def test_only_an_explicit_goal_can_reopen_an_unsupported_claim(self):
        entries = [("我观察到《新》没有产卵", True)]
        self.assertIsNone(self.issue(entries))
        issue = self.issue(entries, needed=("产卵", "游泳"))
        self.assertEqual(issue.feature, "产卵")
        self.assertFalse(issue.basis["rules"])
        self.assertIsNone(self.issue(entries, needed=("游泳",)))
        self.assertIsNone(self.issue(entries + [("我复核了《新》确认没有产卵", True)], needed=("产卵",)))

    def test_a_fallible_opposite_cue_selects_a_harder_case_without_becoming_a_rule(self):
        from brain.falsification import assess, select
        from brain.exploration import _why
        rows = {str(i): {"A": i < 4, "B": i < 4 or i == 7, "C": i >= 4} for i in range(8)}
        rows.update({"候选1": {"A": True, "C": False}, "候选2": {"A": True, "C": True}})
        data = Observations(*({n: {f for f, v in row.items() if v == s} for n, row in rows.items()}
                              for s in (True, False)))
        locked = {(n, f) for n, row in rows.items() for f in row}
        issue = select(data, reviewed=locked)
        self.assertEqual((issue.target, issue.feature), ("候选2", "B"))
        self.assertEqual([r["cue"] for r in issue.basis["rules"]], ["A"])
        cue = issue.basis["opposition"]
        self.assertEqual((cue["cue"], cue["positive"], cue["predicts"]), ("C", True, False))
        self.assertEqual((cue["against"], cue["agree"], cue["other_against"], cue["other_agree"]), (3, 1, 0, 4))
        self.assertAlmostEqual(cue["score"], 2 / 6)
        self.assertIn("C", _why(issue))
        self.assertTrue(assess(issue, False)["rule_checks"][0]["refuted"])
        self.assertEqual(len(assess(issue, True)["rule_checks"]), 1)
        original = select(data, reviewed=locked, seek_exceptions=False)
        self.assertEqual(original.target, "候选1")
        self.assertNotIn("opposition", original.basis)
        # No A on the new object. C alone predicts a direction imperfectly and cannot authorize a test.
        self.assertIsNone(self.issue([(f"我观察到《{i}》有C", True) for i in range(4)] +
                                     [(f"我观察到《{i}》没有B", True) for i in range(3)] +
                                     [("我观察到《3》有B", True), ("我观察到《新》有C", True)], needed=("B",)))
