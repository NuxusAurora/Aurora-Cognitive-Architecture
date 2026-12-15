import unittest

import torch

from brain.episodic import EpisodeEncoder
from experiments.meaning_massive import Item, Study, bigrams, examples, held_out, parallel, summarize


class PublicControls(unittest.TestCase):
    def setUp(self):
        self.en = [Item(str(i), f"item {i}", str(i % 3)) for i in range(60)]
        self.zh = [Item(str(i), f"条目{i}", str(i % 3)) for i in range(60)]

    def test_nested_shots_do_not_depend_on_input_order_or_duplicate_text(self):
        data = self.zh + [Item("alias", "条目1", "1")]
        full = examples(data, 1212, 12)
        self.assertEqual(full, examples(data[::-1], 1212, 12))
        self.assertTrue(set(examples(data, 1212, 4)) < set(full))
        self.assertEqual(len({r.text for r in full}), 36)
        self.assertNotEqual(full, examples(data, 33, 12))

    def test_pairing_needs_no_labels_and_uses_no_teaching_item_or_duplicate(self):
        demos = examples(self.en, 33, 4)
        pairs = parallel(self.zh, self.en, demos, 33, limit=24)
        hidden = [Item(r.key, r.text, "redacted") for r in self.zh + self.en]
        self.assertEqual(pairs, parallel(hidden[:60], hidden[60:], demos, 33, limit=24))
        self.assertEqual(len(pairs), 24)
        self.assertFalse({e.text for e in demos}.intersection(a for a, b in pairs))
        for a, b in pairs:
            self.assertEqual(a.removeprefix("item "), b.removeprefix("条目"))
        self.assertEqual(len(held_out(self.zh, {b for a, b in pairs})), 36)

    def test_gain_and_regression_are_paired_on_the_same_mask(self):
        self.assertEqual(bigrams("甲、乙 丙"), {("甲", "乙"), ("乙", "丙")})
        predictions = {"nearest": torch.tensor([1, 2, 0, 1]), "learned": torch.tensor([2, 1, 0, 2])}
        truth = torch.tensor([2, 2, 0, 2])
        report = summarize(truth, predictions, torch.tensor([False, True, True, True]))
        self.assertEqual(report, {"n": 3, "nearest": 2, "learned": 2, "gain": 1, "loss": 1})

    def test_training_and_evaluation_have_separate_feature_banks_and_no_untrained_actions(self):
        rows = [*self.zh, Item("never-teach", "仅供测试", "0")]
        study = Study(self.zh, self.en, rows, EpisodeEncoder())
        report = study.closed(33, 4)
        self.assertNotIn("仅供测试", study.bank)
        self.assertEqual(report["all"]["n"], 49)
        self.assertEqual(report["untrained_accepted"], 0)
