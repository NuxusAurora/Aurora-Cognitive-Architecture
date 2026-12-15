import unittest
from contextlib import closing
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from brain.hippocampus import _address, read_weights, strength
from brain.fast_weights import competitive_activation
from brain.ledger import Ledger
from experiments.fast_capacity import METHODS, T0, corpus, project, ranks


class FastCapacityTests(unittest.TestCase):
    def test_seeded_slots_and_paraphrases_have_unambiguous_targets(self):
        for seed in (13, 37, 71, 97, 127):
            material = corpus(seed, 384)
            self.assertEqual(len({(v.subject, v.relation) for v in material}), len(material))
            self.assertEqual(material[:16], corpus(seed, 16))
        self.assertNotEqual(corpus(13, 16), corpus(71, 16))

    def test_numeric_readouts_and_zero_connection_control(self):
        generator = torch.Generator().manual_seed(24)
        keys = F.normalize(torch.randn(12, 32, generator=generator), dim=-1)
        codes = torch.stack([_address(i + 1) for i in range(12)])
        rows = [dict(id=i+1, key=k.numpy(), importance=0.8, hits=0, last_use=T0, gain=1.)
                for i, k in enumerate(keys)]
        gains = torch.tensor([strength(r, T0) for r in rows])
        scores = project(keys, codes, keys, gains, "hebb")
        self.assertEqual(set(read_weights(rows, keys[0], T0)),
                         {i + 1 for i, s in enumerate(scores[:,0]) if s > 0.035})
        for method in METHODS:
            scores = project(keys, codes, keys, gains, method)
            graded = ranks(scores, torch.arange(12), [str(i) for i in range(12)], gains)
            self.assertEqual(graded["top1"], 12)
            self.assertEqual(torch.count_nonzero(project(keys, codes, keys, gains * 0., method)).item(), 0)

    def test_competition_keeps_all_tied_sources_and_ignores_decayed_distractors(self):
        similarity = torch.ones(12, 2)
        similarity[:, 1] = torch.arange(12) / 12
        gains = torch.ones(12)
        gains[-3:] = 0
        signals = competitive_activation(similarity, gains)
        self.assertTrue((signals[:9, 0] == 1).all())
        self.assertTrue((signals[9:] == 0).all())
        self.assertAlmostEqual(signals[8, 1].item(), 8/12)
        self.assertEqual(signals[0, 1].item(), 0.)

    def test_new_and_preexisting_identities_keep_their_configured_readout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "episodes.sqlite3"
            with closing(Ledger(path, "fixture")) as fresh:
                identity = fresh.identity
                self.assertEqual(fresh.fast_method(), "competitive8")
                # Recreate the v0.1 schema in this isolated fixture.
                fresh.db.execute("DROP TABLE fast_options")
            with closing(Ledger(path, "fixture")) as legacy:
                self.assertEqual((legacy.identity, legacy.fast_method()), (identity, "hebb"))
                legacy.configure_fast("competitive8")
            with closing(Ledger(path, "fixture")) as reopened:
                self.assertEqual(reopened.fast_method(), "competitive8")
