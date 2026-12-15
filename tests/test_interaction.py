"""User outcomes cannot travel backwards in time or vote with themselves."""
from dataclasses import replace
import unittest

import torch

from brain.episodic import EpisodeEncoder
from brain.interaction import Trial, agree, assess, anticipate, anticipate_batch, predict_controls


def sample():
    return (Trial(1, 4, "补漏指南", "next"),
            Trial(2, 5, "翻翻补漏指南", "next", 1),
            Trial(3, 6, "看看补漏指南", "next", 2))


class DiscoveryTests(unittest.TestCase):
    def test_distinct_successful_requests_validate_their_action_without_lending_attempt_evidence(self):
        a = Trial(1, 1, "甲", "read")
        b = Trial(2, 1, "乙", "read")
        history = (a, b, Trial(3, 2, "丙", "read", 1), Trial(4, 3, "丁", "read", 2))
        tested = assess(history, 3)
        self.assertFalse(tested.groups)
        self.assertEqual(tested.controls(), {"read": (3, 2, 0)})
        self.assertFalse(assess(history[1:], 3).controls())
        challenge = Trial(5, 4, "戊", "write", 2)
        self.assertFalse(assess((*history, challenge), 4).controls())
        self.assertFalse(assess(history[:2] * 2, 2).controls())

    def test_predict_controls_learns_a_joint_direction_before_seeing_any_new_outcome(self):
        history = (Trial(1, 1, "甲", "one"), Trial(2, 1, "乙", "one"), Trial(3, 1, "丙", "two"))
        keys = torch.eye(4)[:3]
        query = torch.tensor([[.4, .4, .5, .65], [0., 0., 0., 1.], [0., 0., 1., 0.]])
        near = anticipate_batch(history, keys, query)
        self.assertEqual(near[0].outcome, "two")
        predicted = predict_controls(history, keys, query)
        self.assertEqual(predicted[0].outcome, "one")
        self.assertIsNone(predicted[1])
        self.assertEqual(predicted[2], history[2])
        self.assertEqual(predict_controls([], keys[:0], query), [None] * len(query))

    def test_both_prediction_paths_can_veto_but_cannot_create_a_permission(self):
        self.assertIsNone(agree(None, None, "x", "x"))
        self.assertEqual(agree(None, "x", "x", None), "x")
        self.assertEqual(agree("x", None, None, None), "x")
        self.assertIsNone(agree("x", "y", "x", "x"))
        self.assertIsNone(agree("x", None, "x", "z"))
        self.assertIsNone(agree(None, "x", "z", "x"))
        encoder = EpisodeEncoder()
        keys = encoder.encode([row.text for row in sample()])
        probes = encoder.encode(["补漏指南", "早上好", "看看补漏指南吧"])
        self.assertEqual(anticipate_batch(sample(), keys, probes),
                         [anticipate(sample(), keys, q) for q in probes])

    def test_prediction_is_made_without_the_next_choice_and_requires_separation(self):
        first, second, _ = sample()
        encoder = EpisodeEncoder()
        history = (first, replace(second, outcome="status"))
        queries = encoder.encode(["看补漏指南", "晒太阳"])
        keys = encoder.encode([first.text])
        self.assertEqual(anticipate(history[:1], keys, queries[0]), first)
        self.assertIsNone(anticipate(history[:1], keys, queries[1]))
        self.assertIsNone(anticipate(history, keys.repeat(2, 1), queries[0]))
        # Different dates of the same action must not compete with each other.
        self.assertIn(anticipate(sample()[:2], keys.repeat(2, 1), queries[0]), sample()[:2])
        self.assertIsNone(anticipate((), keys[:0], queries[0]))
        with self.assertRaises(ValueError):
            anticipate(history, keys, queries[0])
        with self.assertRaises(ValueError):
            anticipate(history[:1], keys, queries[0] * torch.nan)

    def test_three_days_need_two_independently_verified_links(self):
        a, b, c = sample()
        for history in ((a, b), (a, replace(b, day=4), c), (a, b, replace(c, parent=None)),
                        (a, b, replace(c, outcome="status")), (a, c), (b, c)):
            self.assertFalse(assess(history, 6).groups, history)
        checked = assess((a, b, c), 6)
        self.assertEqual(checked.groups, ((a, b, c),))
        self.assertEqual(checked.hits, (2, 3))
        self.assertFalse(checked.misses)
        self.assertEqual(assess((a, b, replace(c, outcome="status")), 6).misses, (3,))
        self.assertEqual(checked.examples(), [(1, a.text, a.outcome)])
        self.assertEqual(checked.pairs(), [(2, b.text, a.text), (3, c.text, b.text)])

    def test_duplicates_do_not_inflate_support_or_make_fake_pairs(self):
        a, b, c = sample()
        history = (a, replace(b, text=a.text), replace(c, text=a.text))
        checked = assess(history, 6)
        self.assertEqual(checked.examples(), [(1, a.text, "next")])
        self.assertFalse(checked.pairs())
        star = (a, b, replace(c, parent=1, day=b.day))
        self.assertFalse(assess(star, 6).groups)
        self.assertFalse(assess((a, replace(b, day=a.day), replace(c, day=a.day)), 6).groups)

    def test_independent_groups_do_not_lend_each_other_days(self):
        a, b, c = sample()
        separate = Trial(4, 7, "风筝", "next")
        result = assess((a, b, replace(c, parent=None), separate), 7)
        self.assertFalse(result.groups)
        result = assess((a, b, c, separate), 7)
        self.assertEqual(result.groups, (sample(),))
        self.assertNotIn("风筝", str(result.pairs()))

    def test_two_independently_tested_names_can_share_one_effect_without_shared_letters(self):
        left = [Trial(n, n, "晚潮", "code-7", n - 1 or None) for n in (1, 2, 3)]
        right = [Trial(n, n, "晴空", "code-7", n - 1 if n > 4 else None) for n in (4, 5, 6)]
        self.assertFalse(assess(left + right[:2], 6).pairs())
        self.assertFalse(assess(left[1:] + right, 6).pairs())
        linked = assess(left + right, 6)
        self.assertEqual(linked.examples(), [(1, "晚潮", "code-7")])
        self.assertEqual(linked.pairs(), [(4, "晴空", "晚潮")])
        other = [replace(t, outcome="code-8") for t in right]
        self.assertFalse(assess(left + other, 6).pairs())

    def test_counterexamples_offset_only_the_hypothesis_they_actually_tested(self):
        events = list(sample())
        against = Trial(4, 7, "方向盘", "status", 1)
        neutral = replace(against, parent=None)
        self.assertEqual(assess(events + [neutral], 8).groups, (sample(),))
        challenged = assess(events + [against], 8)
        self.assertFalse(challenged.groups)
        self.assertEqual(challenged.suspended, (sample(),))
        events.extend([against, Trial(5, 7, "拐弯", "status", 2),
                       Trial(6, 8, "补漏指南呀", "next", 3)])
        restored = assess(events, 8)
        self.assertEqual(restored.groups[0][-1].number, 6)
        self.assertEqual(restored.balance(restored.groups[0]), (3, 1))
        # The same date cannot count both as a corroboration and a new challenge.
        self.assertFalse(assess(events + [Trial(7, 8, "路牌", "detail", 1)], 8).groups)

    def test_historical_misses_expiry_forget_and_explicit_disputes_fail_closed(self):
        a, b, c = sample()
        self.assertFalse(assess(sample(), 5).groups)
        self.assertTrue(assess(sample(), 33).groups)
        self.assertFalse(assess(sample(), 34).groups)
        self.assertFalse(assess(sample(), 6, excluded={b.text}).groups)
        conflict = Trial(4, 6, b.text, "status", 1)
        result = assess((*sample(), conflict), 6)
        self.assertIn(b.text, result.conflicts)
        self.assertFalse(result.groups)
        self.assertNotIn(b, result.history)
        self.assertFalse(assess((a, replace(b, parent=3), c), 6).groups)
        self.assertFalse(assess((a, replace(b, parent=99), c), 6).groups)

    def test_one_failed_prediction_does_not_confirm_a_different_action(self):
        a, b, c = sample()
        wrong = replace(b, outcome="status")
        checked = assess((a, wrong, replace(c, outcome="status")), 7)
        self.assertEqual((checked.hits, checked.misses), ((3,), (2,)))
        self.assertFalse(checked.groups)
        recovery = Trial(4, 7, "补漏指南速览", "status", 3)
        result = assess((a, wrong, replace(c, outcome="status"), recovery), 7)
        self.assertEqual(result.examples(), [(2, b.text, "status")])
        self.assertNotIn(a.text, {text for _, _, text in result.pairs()})
