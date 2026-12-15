"""Supervision belongs to one learner and is re-derived from that learner's live records."""

from dataclasses import replace
import unittest

import torch

from brain.episodic import EpisodeEncoder
from brain.meaning import fit_associations
from brain.meaning_feedback import (MIN_SCORE, LearnedMeanings, active_signals, feedback,
                                    forget_expression, novelty_cutoff)
from brain.meaning_signal import Signal, expression
from brain.service_records import Profile


class MeaningFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile("4" * 32)

    def teach(self, *signals, at=None):
        stamp = at if at is not None else self.profile.sequence + 1
        changes = [s.change(self.profile.identity) for s in signals]
        self.profile = self.profile.apply(changes, stamp, self.profile.sequence + 1, "test")

    def model(self):
        return LearnedMeanings(EpisodeEncoder(), *active_signals(self.profile))

    def test_pair_before_feedback_correction_negative_and_forgetting_are_distinct(self):
        pair = Signal("开工指针", partner="补漏指南")
        query = "再看补漏指南吧"
        self.assertIsNone(self.model().predict(query).action)
        self.teach(pair)
        self.assertEqual(self.model().predict(query).reason, "no_feedback")
        self.teach(Signal("开工指针", "next"))
        model = self.model()
        p = model.predict(query)
        self.assertEqual((p.action, p.direct, p.evidence), ("next", False, (2, 1)))
        self.assertTrue(model.predict("开工指针。").direct)
        self.assertFalse(model.predict("补漏指南").direct)
        self.assertIsNone(model.predict("橘子汽水").action)
        self.teach(Signal("开工指针", "status"))
        self.assertEqual(self.model().predict(query).action, "status")
        self.assertEqual(self.model().events, (3, 1))
        self.assertEqual(self.profile.records[-1].replaces, (2,))
        self.teach(Signal("开工指针", "other"))
        self.assertEqual(self.model().predict(query).reason, "other")
        self.assertEqual(model.predict(query).action, "next")
        changes = forget_expression(self.profile, "开工指针！")
        self.assertEqual(len(changes), 2)
        self.profile = self.profile.apply(changes, 10, 10, "test")
        self.assertNotIn("开工指针", str(self.profile.fields()))
        self.assertNotIn("补漏指南", str(self.profile.fields()))
        self.assertEqual(self.model().predict(query).reason, "no_feedback")

    def test_disputed_components_are_isolated_until_a_consistent_revision(self):
        self.teach(Signal("甲乙", partner="丙丁"), Signal("丙丁", partner="戊己"),
                   Signal("甲乙", "brief"), Signal("戊己", "detail"), Signal("行程", "next"))
        model = self.model()
        for term in ("甲乙", "丙丁", "戊己"):
            self.assertEqual(model.predict(term).reason, "conflict")
            self.assertEqual(model.predict(term).evidence, (1, 2, 3, 4))
        self.assertEqual(model.predict("行程").action, "next")
        self.teach(Signal("戊己", "brief"))
        self.assertEqual(self.model().predict("丙丁").action, "brief")
        self.teach(Signal("甲乙", "detail"), Signal("甲乙", "brief"), at=50)
        self.assertEqual(self.model().predict("甲乙").reason, "conflict")
        self.teach(Signal("甲乙", "brief"), at=51)
        self.assertEqual(self.model().predict("甲乙").action, "brief")
        self.teach(Signal("甲乙", "next"), at=11)
        self.assertEqual(self.model().predict("甲乙").action, "brief")

    def test_invalid_payloads_and_foreign_commitments_fail_closed(self):
        for text in ("", "?", "／GPT 什么", "a" * 121, "新的\n内容", "x\x00"):
            with self.assertRaises(ValueError):
                expression(text)
        self.assertEqual(expression(" ＡbＣ！"), "abc")
        for invalid in (Signal("甲", "forget"), Signal("乙", "next", "甲"), Signal("a", partner="Ａ")):
            with self.assertRaises(ValueError):
                invalid.change(self.profile.identity)
        self.teach(Signal("甲", "next"))
        current = self.profile.records[0]
        for value in ("{}", "0", '"a"', '["next", "甲", "乙"]', '[1, 2]', "bad"):
            with self.assertRaises(ValueError):
                Signal.read(self.profile.identity, replace(current, value=value))
        with self.assertRaises(ValueError):
            active_signals(replace(self.profile, identity="8" * 32))
        with self.assertRaises(ValueError):
            feedback(self.profile, "/反馈", "对", None)
        self.assertEqual(feedback(self.profile, "/反馈", "下一步 甲", None), ())

    def test_undirected_pairs_are_not_double_counted(self):
        self.teach(Signal("紫", partner="蓝"), Signal("蓝", partner="紫"))
        self.assertEqual(self.model().events, (2,))
        self.assertEqual(len(forget_expression(self.profile, "蓝")), 1)
        self.assertFalse(forget_expression(self.profile, "绿"))

    def test_novelty_floor_rises_from_confusable_teaching_only(self):
        y = torch.tensor([0, 1] * 4)
        x = torch.eye(8)
        self.assertEqual(novelty_cutoff(fit_associations(x, y, 3), y), MIN_SCORE)
        close = torch.eye(4).repeat_interleave(2, 0)
        nearly_same = fit_associations(close, y, 3)
        self.assertGreater(novelty_cutoff(nearly_same, y), .8)
        self.assertEqual(novelty_cutoff(fit_associations(close[:4], y[:4], 3), y[:4]), MIN_SCORE)

    def test_near_miss_negatives_do_not_suppress_an_unrelated_action(self):
        basis = torch.eye(16)
        features = {f"回顾{i}": basis[i] for i in range(7)}
        features.update({f"否定{i}": .9 * basis[i] + .43589 * basis[i + 8] for i in range(6)})
        features.update({"短文": basis[7], "短文变体": .6 * basis[7] + .8 * basis[15]})

        class Encoder:
            dim = 16

            def encode(self, texts):
                return torch.stack([features[t] for t in texts])

        positive = [Signal(f"回顾{i}", "status") for i in range(7)] + [Signal("短文", "brief")]
        negative = [Signal(f"否定{i}", "other") for i in range(6)]
        before = LearnedMeanings(Encoder(), list(enumerate(positive)), {})
        after = LearnedMeanings(Encoder(), list(enumerate(positive + negative)), {})
        self.assertEqual(before.predict("短文变体").action, "brief")
        self.assertEqual(after.predict("短文变体").action, "brief")
        self.assertIsNone(after.predict("否定0").action)
        self.assertEqual(after.predict("回顾0").action, "status")
