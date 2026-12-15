"""Controls for the acquisition study are deliberately independent of chat I/O."""
from collections import Counter
from dataclasses import replace
import unittest

from experiments.active_inquiry import evaluate, external_folds, summary, synthetic


class AcquisitionDesign(unittest.TestCase):
    def test_same_visible_memory_even_when_hidden_answers_change(self):
        case = synthetic(4101)[0]
        self.assertFalse(case.available.keys() & case.sealed.keys())
        before = evaluate(case)
        after = evaluate(replace(case, sealed={k: not v for k, v in case.sealed.items()}))
        for arm in before:
            self.assertEqual(before[arm]["trace"], after[arm]["trace"])
            self.assertEqual(before[arm]["entropy"], after[arm]["entropy"])
            self.assertEqual(len(before[arm]["loss"]), 4)
        self.assertNotEqual(before["active"]["loss"], after["active"]["loss"])

    def test_adaptive_only_sees_each_chosen_value_once_and_budget_is_matched(self):
        case = synthetic(4101)[1]
        results = evaluate(case)
        self.assertEqual(results["passive"]["queries"], 0)
        self.assertEqual(results["active"]["queries"], 3)
        for arm in ("active", "static", "uncertainty", "random"):
            self.assertEqual(results[arm]["queries"], 3)
            self.assertEqual(len(results[arm]["trace"]), 20 if arm == "random" else 1)
            for path in results[arm]["trace"]:
                self.assertEqual(len(path), len(set(path)))
                self.assertEqual(len(path), 3)
                self.assertTrue(set(path) <= case.available.keys())
        self.assertEqual(evaluate(case, misled=True)["active"]["trace"][0][0], results["active"]["trace"][0][0])
        self.assertEqual(results["active"]["trace"][0][0], results["static"]["trace"][0][0])
        self.assertEqual(results, evaluate(case))

    def test_censored_and_shuffled_references_preserve_sign_and_unknown_margins(self):
        first = synthetic(4103, replication=True)
        null = synthetic(4103, replication=True, shuffle=True)
        self.assertEqual(len(first), 8)
        for before, after in zip(first, null):
            self.assertEqual(before.available, after.available)
            self.assertEqual(before.sealed, after.sealed)
            self.assertNotEqual(before.training, after.training)
        def counts(records):
            return Counter((key, value) for row in records.values() for key, value in row.items())
        self.assertEqual(counts(first[0].training), counts(null[0].training))
        self.assertTrue(any(len(row) < 21 for row in first[0].training.values()))

    def test_neither_duplicate_profiles_nor_repeat_names_cross_folds(self):
        blocks = external_folds([("a", (1, 1)), ("b", (1, 1)), ("b", (1, 0)), ("c", (0, 1)), ("d", (0, 0))])
        self.assertEqual(blocks[0], blocks[1])
        self.assertEqual(blocks[1], blocks[2])
        self.assertEqual(set(blocks), {0, 1})

    def test_no_eligible_questions_is_a_zero_cost_tie(self):
        case = replace(synthetic(4102)[0], available={})
        for result in evaluate(case).values():
            self.assertEqual(result["queries"], 0)
            self.assertEqual(len(set(result["loss"])), 1)

    def test_revised_gate_keeps_original_arm_and_matches_controls_including_abstentions(self):
        case = synthetic(4101, shuffle=True)[0]
        study = evaluate(case, screen=True)
        self.assertEqual(study["unfiltered"], evaluate(case)["active"])
        self.assertEqual(study["unfiltered"]["queries"], 3)
        for arm in ("active", "random", "uncertainty", "static"):
            self.assertEqual(study[arm]["queries"], 0)
            self.assertEqual(study[arm]["loss"], study["passive"]["loss"])
        visible = synthetic(4101)[0]
        observed = evaluate(visible, screen=True)
        flipped = replace(visible, sealed={k: not v for k, v in visible.sealed.items()})
        self.assertEqual(observed["active"]["trace"], evaluate(flipped, screen=True)["active"]["trace"])
        self.assertEqual(observed["active"]["queries"], 3)
        report = summary([observed, study])
        self.assertEqual(report["arms"]["active"]["query_counts"], [1, 0, 0, 1])
        self.assertEqual(report["arms"]["unfiltered"]["queries"], 6)

    def test_pixel_batches_discard_labels_and_do_not_reuse_profiles(self):
        from experiments.active_inquiry import digit_batches
        rows = [[8 if (i >> j) & 1 else 7 for j in range(64)] for i in range(580)]
        groups = digit_batches([row + [0] for row in rows * 2])
        self.assertEqual(groups, digit_batches([row + [1] for row in rows]))
        self.assertEqual(len(groups), 4)
        seen = set()
        for batch in groups.values():
            self.assertEqual(len(batch), 48)
            self.assertEqual(len(batch[0].training), 96)
            keys = list(next(iter(batch[0].training.values())))
            self.assertEqual(len(keys), 64)
            for case in batch:
                self.assertIs(case.training, batch[0].training)
                self.assertEqual(len(case.sealed), 3)
                self.assertEqual(len(case.available), 61)
            records = [*batch[0].training.values(), *(c.available | c.sealed for c in batch)]
            for record in records:
                vector = tuple(record[k] for k in keys)
                self.assertNotIn(vector, seen)
                seen.add(vector)
        self.assertEqual(len(seen), 576)
