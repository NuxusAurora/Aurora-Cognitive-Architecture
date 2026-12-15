"""Holdout safeguards for the dual readout."""
import unittest

import torch

from brain.detail_training import fit_details
from brain.experience_training import fit_experiences
from experiments.dual_labels import dual_vectors


class DualReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.train = {f"n{i}": set("ABC" if i < 5 else "DEF") for i in range(10)}
        cls.train["n0"].add("rare")
        general, _ = fit_experiences(cls.train, checks={}, corroborate=True)
        cls.model, _ = fit_details(general, cls.train, {}, 180)

    def test_no_unseen_vocabulary_or_holdout_statistics_in_vectors(self):
        first = dual_vectors(self.model, self.train, {"test": {"A", "rare"}})
        extra = dual_vectors(self.model, self.train, {"test": {"A", "rare", "unseen"}, "extra": {"rare"}})
        for key, matrix in first.items():
            self.assertTrue(torch.equal(matrix, extra[key][:-1]), key)
        self.assertEqual(first["details"].shape[1], 7)
        self.assertEqual(first["attributes"].shape[1], 6)
        self.assertEqual(first["rare"].shape[1], first["membership"].shape[1] + 1)
        self.assertTrue(torch.equal(first["dual"][:, -7:], first["details"]))

    def test_mismatched_or_reused_title_is_rejected(self):
        with self.assertRaises(AssertionError):
            dual_vectors(self.model, self.train, {"n2": {"A"}})
        with self.assertRaises(AssertionError):
            dual_vectors(self.model, {**self.train, "n0": {"A"}}, {"test": {"A"}})

    def test_sparse_controls_preserve_counts_and_only_change_the_six_retained_cues(self):
        from collections import Counter
        from experiments.dual_memory import sparse_controls, variants
        data, checks, _, rare, _ = variants(3201, 8, False)
        controls = sparse_controls(data, checks)
        one, moved = controls["one"], controls["misleading"]
        self.assertEqual(Counter(f for row in one.values() for f in row),
                         Counter(f for row in moved.values() for f in row))
        changed = {n for n in one if one[n] != moved[n]}
        self.assertEqual(len(changed), 6)
        self.assertEqual(changed, {n for n in one if len(one[n]) == 1})
        self.assertTrue(all(not (moved[n] & checks[n]) for n in changed))
        self.assertTrue(all(rare[n] not in one[n] for n in changed))
        self.assertEqual(len(set.intersection(*controls["common"].values())), 1)
