from collections import Counter
import unittest

from brain.domain import parse_claim
from experiments.question_focus import focus_question
from experiments.question_roles import DIGESTS, acceptance, material, score


class QuestionRoleTests(unittest.TestCase):
    def test_question_focus_preserves_ambiguous_refs_and_can_hide_the_reporter(self):
        people = ["青原", "白璧"]
        direct = "青原的代号是什么？"
        conditional = "如果选青原，就由白璧问话。"
        ambiguous = "白璧与青原在现场，请问那个人的驻地？"
        for text in (direct, conditional, ambiguous):
            self.assertEqual(focus_question(text, people), text)
        self.assertEqual(focus_question("白璧问：「青原的驻地在哪？」", people), "青原的驻地在哪？")
        self.assertEqual(focus_question("青原问：「藤亭的代号呢？」", people), "藤亭的代号呢？")

    def test_role_cohorts_have_separate_names_values_and_expected_keys(self):
        subjects, values, questions = set(), set(), set()
        for suite in DIGESTS:
            events = [parse_claim(text) for text in material(suite, "events")["events"]]
            self.assertTrue(all(events))
            learned = {(e.subject, e.relation): e.value for e in events}
            probes = material(suite, "probes")
            names = {s for s, _, _ in probes["keys"]}
            vocab = set(learned.values())
            self.assertTrue(subjects.isdisjoint(names) and values.isdisjoint(vocab))
            subjects.update(names)
            values.update(vocab)
            for person, field, value in probes["keys"]:
                self.assertEqual(learned.get((person, field)), value)
            groups = Counter(group for group, _, _ in probes["questions"])
            counts = dict(direct=6, indirect=6, speaker_target=6, unknown=6)
            if suite in {"dev2", "check2"}:
                counts.update(indirect=10, ambiguous=6, missing=6)
                self.assertEqual((len(learned), len(probes["keys"])), (9, 13))
            self.assertEqual(groups, counts)
            self.assertEqual(len(learned), len(vocab))
            self.assertEqual(learned, {(s, r): v for s, r, v in probes["keys"] if v is not None})
            for group, text, index in probes["questions"]:
                self.assertNotIn(text, questions)
                questions.add(text)
                if group not in {"ambiguous", "missing", "unknown"}:
                    self.assertIsNotNone(probes["keys"][index][2])
                elif index is not None:
                    self.assertIsNone(probes["keys"][index][2])
                self.assertFalse(any(value in text for value in vocab))

    def test_wrong_person_and_field_can_overlap_and_silence_is_not_clarification(self):
        probes = {"keys": [["甲", "驻地", "桥"], ["乙", "代号", "树"]],
                  "questions": [["direct", "", 0], ["missing", "", None], ["missing", "", None]]}
        results = score(probes, [[("树", True)], [], []], [False, False, True])
        self.assertEqual(results["direct"]["other_person"], 1)
        self.assertEqual(results["direct"]["other_field"], 1)
        self.assertEqual(results["missing"]["exact"], 2)
        self.assertEqual(results["missing"]["clarified"], 1)
        with self.assertRaises(ValueError):
            score(probes, [[("树", True)], [], []], [True, False, False])

    def test_acceptance_rejects_guessing_silence_and_regressions(self):
        probes = material("dev2", "probes")
        perfect = []
        requests = []
        for group, _, index in probes["questions"]:
            value = probes["keys"][index][2] if index is not None else None
            perfect.append([(value, True)] if value else [])
            requests.append(group in {"ambiguous", "missing"})
        keys = {"known": {"questions": 9, "exact": 9}, "unknown": {"questions": 4, "exact": 4}}
        previous = score(probes, perfect)
        result = score(probes, perfect, requests)
        self.assertTrue(all(acceptance(result, previous, keys).values()))
        result["indirect"]["exact"] -= 1
        result["unknown"]["answered_unknown"] = 1
        result["missing"]["clarified"] = 4
        result["speaker_target"]["other_person"] = 1
        keys["unknown"]["exact"] -= 1
        failed = {name for name, ok in acceptance(result, previous, keys).items() if not ok}
        self.assertEqual(failed, {"keys", "indirect", "unknown", "missing", "speaker_target"})
