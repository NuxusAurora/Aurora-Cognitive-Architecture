from collections import defaultdict
from itertools import combinations
import unittest

from brain.domain import parse_claim, training_cues, validation_cue
from experiments.study_metrics import PLASTICITY_SUITES, fixture, load_probes, pooled, score_round


class ContinualStudyTests(unittest.TestCase):
    def test_frozen_oracle_matches_observations_without_using_it_to_train(self):
        people, questions = {}, {}
        for suite in ("dev", "confirm", "replica-a", "replica-b", *PLASTICITY_SUITES):
            material, _ = fixture(suite, "probes")
            events, _ = fixture(suite, "events")
            probes = load_probes(material)
            self.assertEqual((len(events["rounds"]), len(probes)), (4, 50))
            questions[suite] = {p.text for p in probes}
            people[suite] = {p.subject for p in probes}
            slots = defaultdict(dict)
            for n, batch in enumerate(events["rounds"], 1):
                for item in batch:
                    if not isinstance(item, str):
                        self.assertIn(item["origin"], {"external", "simulation"})
                        continue
                    c = parse_claim(item)
                    self.assertIsNotNone(c)
                    slot = slots[c.subject, c.relation]
                    if c.relation != "喜欢":
                        slot.clear()
                    slot[c.value] = c.positive
                for p in probes:
                    with self.subTest(suite=suite, round=n, question=p.text):
                        self.assertEqual(p.expected(n), frozenset(slots[p.subject, p.relation].items()))
                        self.assertNotIn(p.text, training_cues(p.subject, p.relation))
                        self.assertNotEqual(p.text, validation_cue(p.subject, p.relation))
                        self.assertFalse(any(value in p.text for value, _ in p.expected(n)))
        for a, b in combinations(people, 2):
            self.assertTrue(people[a].isdisjoint(people[b]))
            self.assertTrue(questions[a].isdisjoint(questions[b]))

    def test_scoring_includes_polarity_extras_retired_and_wrong_person(self):
        material = {"templates": {"喜欢": ["{s}的喜好？"]},
                    "cases": [["甲", "喜欢", [[1, ["甲棋"]], [2, ["!甲棋", "丙棋"]]]],
                              ["乙", "喜欢", [[1, ["乙棋"]]]]],
                    "unknown": [["丁", "喜欢", "unseen_person"]]}
        probes = load_probes(material)
        scores1, hits = score_round(probes, [[("甲棋", True)], [("乙棋", True)], []], 1)
        scores2, _ = score_round(probes, [[("甲棋", True), ("乙棋", True)], [], [("乙棋", True)]], 2, hits)
        self.assertEqual(scores2["total"]["known"], [0, 2])
        self.assertEqual(scores2["total"]["revised"], [0, 1])
        self.assertEqual(scores2["total"]["retired_answer"], [1, 1])
        self.assertEqual(scores2["total"]["other_person_intrusion"], [1, 2])
        self.assertEqual(scores2["total"]["lost_previously_correct"], [1, 1])
        self.assertEqual(scores2["total"]["permanent_unknown"], [0, 1])
        rounds = [{"score": s, "status": status} for s, status in
                  [(scores1, "promoted"), (scores2, "rejected")]]
        aggregate = pooled(rounds)
        self.assertEqual(aggregate["total"]["known"], [2, 4])
        self.assertEqual(aggregate["by_relation"]["喜欢"]["known"], [2, 4])
        self.assertEqual(aggregate["publications"], {"promoted": 1, "rejected": 1})
