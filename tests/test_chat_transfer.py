import tempfile
import unittest
from pathlib import Path

from brain.runtime import open_brain
from experiments.chat_transfer import DIGESTS, material, run, score_turn
from test_memory import FixtureEncoder


class TransferStudyTests(unittest.TestCase):
    def test_cohorts_have_separate_names_values_and_questions_and_valid_receipts(self):
        seen = set()
        sizes = dict(preference=6, names=4, nested=4, unknown=6, fill=5, switch=5)
        for suite in DIGESTS:
            cases = material(suite)
            events = cases.pop("events")
            self.assertEqual({k: len(v) for k, v in cases.items()}, sizes)
            vocabulary = {x for name, _, value in events for x in (name, value)}
            questions = {case[0] for group in cases.values() for case in group}
            self.assertEqual(len(questions), 30)
            self.assertTrue(seen.isdisjoint(vocabulary | questions))
            seen.update(vocabulary | questions)
            for group, prompts in cases.items():
                for case in prompts:
                    self.assertEqual(len(case), 4 if group in {"fill", "switch"} else 2)
                    self.assertEqual(bool(case[-1]), group != "unknown")
                    self.assertTrue(all(1 <= i <= len(events) for i in case[-1]))

    def test_wrong_source_and_excess_answers_are_failures_even_with_correct_value(self):
        receipts = {1: (("甲", "喜欢", "棋", True), "a"), 2: (("乙", "喜欢", "棋", False), "b")}
        fact = dict(subject="甲", relation="喜欢", value="棋", positive=True, sources=[1])
        evidence = dict(id=1, source="a")
        result = dict(kind="answer", findings=[fact], evidence=[evidence])
        reply = {"event": "query", "result": result}
        self.assertEqual(score_turn(reply, receipts, [1]), (True, set()))
        self.assertEqual(score_turn(reply, receipts, [1, 2]), (False, set()))
        self.assertIn("wrong_fact", score_turn(reply, receipts, [2])[1])
        evidence["source"] = "b"
        self.assertEqual(score_turn(reply, receipts, [1]), (False, {"wrong_source"}))
        fact["sources"] = [2]
        evidence["id"] = 2
        self.assertIn("wrong_source", score_turn(reply, receipts, [1])[1])

    def test_unknown_does_not_count_as_clarification_or_complete_a_missing_slot(self):
        reply = {"event": "query", "result": {"kind": "unknown", "findings": []}}
        self.assertTrue(score_turn(reply, {}, [])[0])
        missing = [None, "代号"]
        self.assertFalse(score_turn(reply, {}, [], clarification=missing)[0])
        request = dict(event="clarify", message="谁？", subject=None, relation="驻地")
        self.assertFalse(score_turn(request, {}, [], clarification=missing)[0])
        request["relation"] = "代号"
        self.assertTrue(score_turn(request, {}, [], clarification=missing)[0])
        self.assertFalse(score_turn(request, {}, [])[0])

    def test_readers_leave_seed_unmodified(self):
        encoder = FixtureEncoder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run(root, encoder, "dev")
            self.assertTrue(all(result["checks"].values()), result["misses"])
            self.assertEqual(sum(g["questions"] for g in result["groups"].values()), 30)
            self.assertEqual(list(root.iterdir()), [root / "seed"])
            with open_brain(root / "seed", encoder) as (fast, _):
                self.assertEqual(fast.ledger.watermark(), len(material("dev")["events"]))
                self.assertFalse(any(row["hits"] for row in fast.ledger.factors(fast.clock())))
