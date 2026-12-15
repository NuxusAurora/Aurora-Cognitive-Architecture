import hashlib
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing
from pathlib import Path

import torch
from torch.nn import functional as F

from brain.checkpoints import Checkpoints
from brain.consolidation import consolidate, replay_groups
from brain.cortex import Readout
from brain.domain import parse_claim
from brain.hippocampus import strength
from brain.ledger import Ledger, audit_history
from brain.persistence import ConcurrentUpdate, writing
from brain.runtime import ask, open_brain, parameter_answer


class FixtureEncoder:
    """Deterministic, deliberately small test double for persistence and lifecycle tests."""
    dim = 384
    signature = "fixture-space-v1"

    def encode(self, texts):
        vectors = torch.zeros(len(texts), self.dim)
        for i, text in enumerate(texts):
            for j in range(len(text)):
                for token in (text[j], text[j:j+2]):
                    address = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                    vectors[i, address % self.dim] += 1
        return F.normalize(vectors, dim=-1)

    def language_loss(self):
        return 2.0


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name)
        self.now = 1_800_000_000.0
        self.enc = FixtureEncoder()
        self.ctx = open_brain(self.state, self.enc, clock=lambda: self.now)
        self.fast, self.versions = self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)

    def put(self, text, **options):
        return self.fast.remember(text, source="test/interview", **options)

    def test_unknown_before_write_and_fast_weight_ablation(self):
        q = "我喜欢什么游戏？"
        self.assertEqual(self.fast.ask(q)["kind"], "unknown")
        i = self.put("我喜欢银潮。")
        self.assertEqual(self.fast.ask(q)["findings"][0]["sources"], [i])
        self.fast.weaken(i, 0)
        self.assertEqual(self.fast.ask(q)["kind"], "unknown")
        self.assertEqual(self.fast.ledger.get(i).text, "我喜欢银潮。")
        self.assertEqual(self.fast.recall(q), [])

    def test_conflict_uses_event_time_including_late_arrival(self):
        recent = self.put("我不喜欢游戏甲。", occurred=self.now-20)
        earlier = self.put("我喜欢游戏甲。", occurred=self.now-40)
        other = self.put("我喜欢游戏乙。")
        response = self.fast.ask("我还喜欢游戏甲吗？")
        answer, = response["findings"]
        self.assertFalse(answer["positive"])
        self.assertEqual(answer["sources"], [recent])
        self.assertEqual(answer["supersedes"], [earlier])
        self.assertEqual([e.id for e in audit_history(self.state/"episodes.sqlite3")], [earlier, recent, other])

    def test_same_time_updates_attributes_without_losing_history(self):
        a = self.put("风塔的颜色是灰色。")
        b = self.put("风塔的颜色是黄色。")
        answer, = self.fast.ask("风塔的颜色是什么？")["findings"]
        self.assertEqual((answer["value"], answer["sources"], answer["supersedes"]), ("黄色", [b], [a]))

    def test_external_uncertain_and_internal_events_remain_observations(self):
        self.put("我喜欢雪原。", origin="external")
        self.put("我喜欢河谷。", origin="simulation")
        self.put("我喜欢木星。", origin="inference")
        self.put("我喜欢云海。", confidence=0.5)
        self.put("我可能喜欢纸牌。")
        self.assertEqual(len(self.fast.ledger.history()), 5)
        self.assertFalse(self.fast.ask("我喜欢什么游戏？")["findings"])
        self.assertEqual(replay_groups(self.fast.ledger.history(), set()), [])
        self.assertIsNone(parse_claim("我喜欢银潮吗？"))
        self.assertEqual(consolidate(self.enc, self.fast.ledger, self.versions)["status"], "unchanged")

    def test_association_requires_two_distinct_premises_and_honors_negative(self):
        a = self.put("我喜欢银潮。")
        b = self.put("银潮属于回合策略。")
        result = self.fast.ask("我可能喜欢什么类型的游戏？")["findings"]
        self.assertEqual([(x["kind"], x["value"], x["sources"]) for x in result],
                         [("inference", "回合策略", [a, b])])
        self.put("我不喜欢回合策略。")
        self.assertFalse(self.fast.ask("我可能喜欢什么类型的游戏？")["findings"])

    def test_decay_and_use_are_local_and_measurable(self):
        a = self.put("我喜欢甲。", importance=0.3)
        b = self.put("我喜欢乙。", importance=1)
        rows = self.fast.ledger.factors(self.now)
        initial = strength(rows[0], self.now)
        self.fast.ask("我喜欢甲吗？")
        rows = self.fast.ledger.factors(self.now)
        self.assertEqual([(r["id"], r["hits"]) for r in rows], [(a, 1), (b, 0)])
        self.assertGreater(strength(rows[0], self.now), initial)
        later = self.now + 86400 * 20
        self.assertLess(strength(rows[0], later) / strength(rows[0], self.now),
                        strength(rows[1], later) / strength(rows[1], self.now))
        self.fast.weaken(a, 0.25)
        self.assertAlmostEqual(strength(self.fast.ledger.factors(self.now)[0], later),
                               0.25 * strength(rows[0], later))

    def test_replay_eligibility_updates_learned_low_importance_correction(self):
        old = self.put("风塔的代号是白鸟。")
        new = self.put("风塔的代号是灰羽。", importance=0.1)
        self.put("石桥的代号是朱雀。", importance=0.3)
        self.assertFalse(replay_groups(self.fast.ledger.history(), set()))
        groups = replay_groups(self.fast.ledger.history(), {old})
        self.assertEqual(groups[0].answers, {("灰羽", True): [new]})

    def test_corroboration_and_unreviewed_conflict_have_separate_provenance(self):
        first = self.put("我喜欢星港。")
        self.now += 1
        second = self.put("我喜欢星港。", importance=0.1)
        pending = self.put("我不喜欢星港。", origin="external")
        fact, = self.fast.ask("我喜欢星港吗？")["findings"]
        self.assertEqual(fact["sources"], [first, second])
        self.assertEqual(fact["unverified_conflicts"], [pending])
        group, = replay_groups(self.fast.ledger.history(), set())
        self.assertEqual(group.answers, {("星港", True): [first, second]})
        correction = self.put("我不喜欢星港。")
        group, = replay_groups(self.fast.ledger.history(), group.ids)
        self.assertEqual(group.answers, {("星港", False): [correction]})

    def test_combined_query_uses_weights_after_decay_and_suppresses_stale_prediction(self):
        i = self.put("我喜欢星港。")
        other = self.put("白璧喜欢星港。")
        # A predictable one-label checkpoint isolates routing and freshness from training.
        head = Readout([("星港", True)], self.enc.dim)
        with torch.no_grad():
            head.bias.fill_(6)
        metrics = {"checks": {k: True for k in
                              ("known_answers", "retention", "abstention", "base_language", "learned")}}
        lineage = {json.dumps(("星港", True), ensure_ascii=False): [i, other]}
        self.versions.publish(self.versions.load(), head, lineage, metrics)
        self.fast.weaken(i, 0)
        restored = ask(self.enc, self.fast, self.versions, "我喜欢什么游戏？")
        self.assertEqual((restored["route"], restored["findings"][0]["value"]), ("cortex", "星港"))
        self.assertEqual(restored["findings"][0]["training_sources"], [i, other])
        self.assertEqual(restored["findings"][0]["support_sources"], [i])
        j = self.put("我不喜欢星港。")
        self.fast.weaken(j, 0)
        self.assertEqual(ask(self.enc, self.fast, self.versions, "我喜欢什么游戏？")["kind"], "unknown")
        self.assertEqual(ask(self.enc, self.fast, self.versions, "说说我的游戏偏好")["kind"], "experience_search")

    def test_invalid_write_and_atomic_write_failure(self):
        for options in ({"confidence": float("nan")}, {"importance": 2}, {"occurred": self.now+1}):
            with self.assertRaises(ValueError):
                self.put("我喜欢银潮。", **options)
        self.fast.ledger.db.execute("CREATE TRIGGER fail BEFORE INSERT ON synapses BEGIN SELECT RAISE(FAIL,'fault'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.put("我喜欢银潮。")
        self.assertEqual(self.fast.ledger.watermark(), 0)

    def test_independent_space_guards_and_raw_audit(self):
        i = self.put("雨停了，地上有积水。")
        with self.assertRaisesRegex(ValueError, "different backbone"):
            Ledger(self.state/"episodes.sqlite3", "other-space")
        with self.assertRaisesRegex(ValueError, "identity"):
            Checkpoints(self.state/"cortex.sqlite3", self.enc, "other-identity")
        self.assertEqual(audit_history(self.state/"episodes.sqlite3", event_id=i)[0].text, "雨停了，地上有积水。")
        self.assertIsNone(self.fast.ledger.get(i).claim)
        with open_brain(self.state/"another", self.enc) as (other, _):
            self.assertNotEqual(other.ledger.identity, self.fast.ledger.identity)
            self.assertEqual(other.recall("下雨"), [])

    def test_checkpoint_transaction_checksum_and_rejection(self):
        snapshot = self.versions.load()
        head = Readout([("纸鸢", True)], self.enc.dim)
        metrics = {"checks": {k: True for k in
                              ("known_answers", "retention", "abstention", "base_language", "learned")}}
        lineage = {json.dumps(("纸鸢", True), ensure_ascii=False): [1]}
        saved = self.versions.publish(snapshot, head, lineage, metrics)
        with self.assertRaises(ConcurrentUpdate):
            self.versions.publish(snapshot, head, lineage, metrics)
        previous = self.versions.load()
        metrics["checks"]["retention"] = False
        rejected = self.versions.publish(previous, head, lineage, metrics)
        self.assertEqual(self.versions.load().version, saved)
        with self.assertRaisesRegex(ValueError, "rejected"):
            self.versions.rollback(rejected)
        self.versions.rollback(saved)
        with self.assertRaises(ConcurrentUpdate):
            self.versions.publish(previous, head, lineage, metrics)
        with writing(self.versions.db):
            self.versions.db.execute("UPDATE versions SET weight=zeroblob(1) WHERE id=?", (saved,))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.versions.load()

    def test_new_observation_during_training_discards_stale_candidate(self):
        self.put("风塔的代号是白鸟。")
        with open_brain(self.state, self.enc, clock=lambda: self.now) as (other, _):
            def new_observation():
                if other.ledger.watermark() == 1:
                    other.remember("风塔的代号是青雀。", source="concurrent/2")
                return 2.0

            with patch.object(self.enc, "language_loss", side_effect=new_observation):
                with self.assertRaisesRegex(ConcurrentUpdate, "Observations changed"):
                    consolidate(self.enc, self.fast.ledger, self.versions, steps=1)
        self.assertEqual(self.versions.versions(), [])
        self.assertEqual(self.fast.ask("风塔的代号是什么？")["findings"][0]["value"], "青雀")

    def test_parameter_only_read_does_not_open_episodes(self):
        with tempfile.TemporaryDirectory() as dst:
            path = Path(dst)/"cortex.sqlite3"
            with closing(sqlite3.connect(path)) as replica:
                self.versions.db.backup(replica)
            with closing(Checkpoints(path, self.enc, readonly=True)) as versions:
                self.assertEqual(parameter_answer(self.enc, versions, "我喜欢什么？")["kind"], "unknown")
            with self.assertRaisesRegex(ValueError, "ledger missing"):
                with open_brain(Path(dst), self.enc):
                    self.fail("A weight-only directory was opened as a complete brain")
            self.assertFalse((Path(dst)/"episodes.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
