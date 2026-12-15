"""No action labels, no utterance overlap, and no credit for lucky ties."""

import unittest

import torch

from experiments.meaning_retrieval import evaluate, ranks, select, split_pairs


class RetrievalTests(unittest.TestCase):
    def test_fixed_unique_holdout_is_disjoint_from_both_training_sides(self):
        train = {"1": ("甲", "a"), "2": ("乙", "b")}
        test = {"9": ("甲", "c"), "10": ("丁", "a"), "11": ("a", "丁"),
                "12": ("同", "同"), "13": ("可", "could"), "14": ("必", "must")}
        held = split_pairs(train, test, 2)
        self.assertCountEqual(held, [("可", "could"), ("必", "must")])
        self.assertEqual(held, split_pairs(train, dict(reversed(list(test.items()))), 2))
        with self.assertRaises(ValueError):
            split_pairs(train, test, 3)
        with self.assertRaises(ValueError):
            split_pairs(train, {**test, **train}, 2)
        with self.assertRaises(ValueError):
            select({"1": ("a", "b"), "2": ("a", "c"), "3": ("e", "b")}, 33, 3)

    def test_pessimistic_ties_and_correspondence_not_the_position_choose_the_result(self):
        self.assertEqual(ranks(torch.zeros(4, 4)).tolist(), [4] * 4)
        self.assertEqual(ranks(torch.eye(4)).tolist(), [1] * 4)
        x = torch.eye(24, dtype=torch.double)
        # Distinct training and test features share no exact vector across the two sets.
        train = torch.stack((x[:6], x[6:12]), dim=1)
        left = x[:6] + x[12:18]
        right = x[6:12] + x[18:24]
        novel = torch.tensor([True, False] * 3)
        result = evaluate(train, left, right, novel)
        self.assertEqual(result["all"]["original"]["top1"], 0)
        self.assertEqual(result["all"]["aligned"]["top1"], 6)
        self.assertEqual(result["all"]["mispaired"]["top1"], 0)
        self.assertEqual(result["all"]["nearest"]["top1"], 6)
        self.assertEqual(result["no_shared_char"]["aligned"]["gain"], 3)
