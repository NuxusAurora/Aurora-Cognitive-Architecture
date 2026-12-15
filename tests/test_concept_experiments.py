"""Controls must test complete paths, unrelated records and matched-frequency alternatives."""
from collections import Counter
import unittest

import torch

from experiments.concept_cases import controlled, nested, regression
from experiments.concept_hierarchy import path_agreement, score
from experiments.latent_hierarchy import metrics, panel


class ConceptProtocolTests(unittest.TestCase):
    def test_pair_generation_and_score_do_not_credit_a_correct_leaf_with_a_missing_parent(self):
        rows, probes = nested(7128, (((4, 6), 8), (6, 4)))
        tests = controlled(rows, probes)
        probe = next(q for q in tests if q.kind == "fine" and len(q.path) == 3)
        self.assertNotIn(probe.name, rows)
        self.assertFalse(any(set(probe.features) <= row for row in rows.values()))
        wrong = {"kind": "answer", "findings": [
            {"category": "", "peers": probe.path[-1], "path": probe.path[1:]}]}
        result = score([probe], [wrong])["fine"]
        self.assertEqual((result["exact"], result["wrong"], result["refused"]), (0, 1, 0))
        correct = {"kind": "answer", "findings": [
            {"category": "", "peers": probe.path[-1], "path": probe.path}]}
        refused = {"kind": "unknown", "findings": []}
        self.assertEqual(path_agreement([wrong, refused, wrong], [correct, refused, wrong]), 2)
        with self.assertRaises(AssertionError):
            path_agreement([wrong], [])

    def test_rotation_has_no_fixed_work_and_preserves_all_feature_frequencies(self):
        rows, cases, mapping = regression(33, 3)
        self.assertTrue(all(k != v for k, v in mapping.items()))
        self.assertEqual(set(rows), set(mapping.values()))
        for q in cases:
            if q.kind == "fine":
                self.assertNotEqual(q.path[-1], q.moved(mapping).path[-1])

    def test_context_ranking_reverses_both_alternatives_and_never_credits_a_tie(self):
        variants, probes = panel(6100)
        counts = [Counter(f for row in data.values() for f in row) for data in variants.values()]
        self.assertTrue(all(row == counts[0] for row in counts))
        self.assertEqual(len(probes), 24)
        for a, b, c, d in probes:
            for data in variants.values():
                self.assertFalse(any(a in row and row & {b, c, d} for row in data.values()))
        scores = torch.tensor([[1.0, 0.6, 0.3], [0.9, 0.1, 0.6], [0.6, 0.6, 0.1]])
        self.assertEqual(metrics(scores)[1].tolist(), [True, False, False])
        self.assertEqual(metrics(scores, swapped=True)[1].tolist(), [False, True, False])
