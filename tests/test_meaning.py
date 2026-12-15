"""Feedback and equivalence must have a measurable effect independent of the encoder."""

import unittest

import torch

from brain.meaning import fit_associations, fit_metric
from brain.neural_trace import linear_margin, mask_columns


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.eye(7)
        self.actions = torch.tensor([0, 1])
        self.links = self.x[torch.tensor([[0, 2], [2, 3], [4, 5]])]

    def test_unlabelled_links_cannot_invent_actions(self):
        head = fit_associations(self.x[:0], self.actions[:0], 3, self.links)
        self.assertTrue(torch.equal(head.scores(self.x), torch.zeros(7, 3, dtype=head.output.dtype)))

    def test_pairs_connect_unseen_variants_before_any_action_and_without_a_lexical_match(self):
        query = self.x[[0]] + .1 * self.x[[6]]
        variant = self.x[[3]] + .1 * self.x[[5]]
        for pairs in (self.links[:0], self.links[1:], self.links[[0, 2]]):
            self.assertEqual(float(fit_metric(pairs).similarity(query, variant)), 0)
        metric = fit_metric(self.links)
        self.assertGreater(float(metric.similarity(query, variant)), .9)
        self.assertEqual(float(metric.similarity(self.x[[0]], self.x[[1]])), 0)
        self.assertTrue(torch.allclose(metric.similarity(self.x, self.x),
                                       fit_metric(self.links.flip(1)).similarity(self.x, self.x)))

    def test_pair_geometry_matches_the_action_objective_and_independent_deletions(self):
        g = torch.Generator().manual_seed(1212)
        x, q = torch.randn(7, 13, generator=g).double(), torch.randn(2, 13, generator=g).double()
        links = torch.randn(6, 2, 13, generator=g).double()
        metric = fit_metric(links)
        d = links[:, 0] - links[:, 1]
        m = (torch.eye(13) + 45 * d.T @ d).inverse()
        normal = (q @ m * q).sum(1).sqrt()
        expected = (q @ m @ q.T) / normal[:, None] / normal[None, :]
        self.assertTrue(torch.allclose(metric.similarity(q, q), expected, atol=1e-10))
        y = torch.arange(len(x)) % 3
        # With no feature-width inverse, the readout still uses this exact inner product.
        dual = torch.linalg.solve(x @ m @ x.T + .2 * torch.eye(7, dtype=x.dtype),
                                  torch.nn.functional.one_hot(y, 3).double())
        head = fit_associations(x, y, 3, links)
        self.assertTrue(torch.allclose(head.scores(q), q @ m @ x.T @ dual, atol=1e-10))
        for i, value in enumerate(metric.without_each(q)):
            subset = fit_metric(links[torch.arange(len(links)) != i])
            self.assertAlmostEqual(float(value), float(subset.similarity(q, q)[0, 1]), places=10)

    def test_metric_rejects_nonfinite_or_directionless_inputs(self):
        for bad in (self.x, self.links[:, :1], self.links * float("nan")):
            with self.assertRaises(ValueError):
                fit_metric(bad)
        with self.assertRaises(ValueError):
            fit_metric(self.links).similarity(self.x, self.x * 0)

    def test_transfer_across_two_links_to_a_new_input_needs_both_sources(self):
        probe = (self.x[3] + self.x[6] * .4).unsqueeze(0)
        for links in (None, self.links[1:], self.links[[0, 2]]):
            model = fit_associations(self.x[:2], self.actions, 3, links)
            self.assertEqual(model.scores(probe).abs().max(), 0)
        learned = fit_associations(self.x[:2], self.actions, 3, self.links)
        self.assertGreater(float(learned.scores(probe)[0, 0]), .45)
        self.assertEqual(learned.scores(self.x[4:]).abs().max(), 0)
        reversed_head = fit_associations(self.x[:2], self.actions.flip(0), 3, self.links.flip(1))
        self.assertTrue(torch.allclose(learned.scores(probe)[:, [1, 0, 2]], reversed_head.scores(probe)))
        # Same examples, different personal feedback. Fitting a second head cannot mutate the first.
        self.assertEqual(int(learned.scores(probe).argmax()), 0)

    def test_dual_matches_independent_feature_space_solution_and_margin_trace(self):
        head = fit_associations(self.x[:2], self.actions, 3, self.links)
        d = self.links[:, 0] - self.links[:, 1]
        A = self.x[:2]
        weights = torch.linalg.solve(A.T @ A + 9 * d.T @ d + .2 * torch.eye(7), A.T @ torch.eye(3)[:2])
        self.assertTrue(torch.allclose(head.scores(self.x).float(), weights, atol=1e-5))
        scores = head.scores(self.x[3:4])[0]
        focus = linear_margin(scores, head.activity(self.x[3:4])[0], head.output, head.bias)
        self.assertAlmostEqual(focus["margin"], focus["reconstructed"], places=6)
        original, masked, restored = mask_columns(
            head.output, [3], lambda: head.scores(self.x[[3, 1]]).tolist())
        self.assertNotEqual(masked[0], original[0])
        self.assertEqual(masked[1], original[1])
        self.assertEqual(restored, original)

    def test_analytic_effect_matches_refitting_after_deleting_each_demonstration_or_pair(self):
        g = torch.Generator().manual_seed(82391)
        x = torch.randn(8, 13, generator=g)
        y = torch.arange(8) % 3
        pairs = torch.randn(5, 2, 13, generator=g)
        q = torch.randn(1, 13, generator=g)
        def margin(head):
            scores = head.scores(q)[0]
            return scores[2] - scores[0]

        full = fit_associations(x, y, 3, pairs)
        held = full.held_out_scores(y)
        for label in range(3):
            keep = y != label
            smaller = fit_associations(x[keep], y[keep], 3, pairs)
            self.assertTrue(torch.allclose(held[~keep], smaller.scores(x[~keep]), atol=1e-10))
        effects = full.deletion_effects(q, 2, 0)
        for i, effect in enumerate(effects):
            keep, use = torch.arange(len(x)) != i, torch.arange(len(pairs)) != i - len(x)
            smaller = fit_associations(x[keep], y[keep], 3, pairs[use])
            self.assertAlmostEqual(float(effect), float(margin(full) - margin(smaller)), places=10)

    def test_invalid_shapes_labels_and_nonfinite_inputs_stop(self):
        for bad in (torch.tensor([-1, 0]), torch.tensor([0, 3]), torch.tensor([1]), torch.tensor([1., 2.])):
            with self.assertRaises(ValueError):
                fit_associations(self.x[:2], bad, 3)
        for inputs, links in ((self.x[:2] * float("inf"), None), (self.x[:2], self.links[:, 0]),
                              (self.x[:2], self.links * float("nan")), (self.x[:2], self.links[:, :, :6])):
            with self.assertRaises(ValueError):
                fit_associations(inputs, self.actions, 3, links)
        head = fit_associations(self.x[:2], self.actions, 3)
        for probe in (torch.ones(3, 4), torch.zeros(1, 7) + float("nan")):
            with self.assertRaises(ValueError):
                head.scores(probe)
