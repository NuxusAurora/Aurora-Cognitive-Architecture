import json
from pathlib import Path
import tempfile
import unittest

import torch

from brain.consolidation import consolidate
from brain.migration import migrate
from brain.persistence import ConcurrentUpdate
from brain.runtime import open_brain, parameter_answer
from test_memory import FixtureEncoder


class TargetEncoder(FixtureEncoder):
    # An isometry gives the storage/lifecycle test a known answer-preserving target.
    dim = FixtureEncoder.dim + 64
    signature = "second-fixture-space"

    def encode(self, texts):
        vectors = FixtureEncoder().encode(texts)
        return torch.nn.functional.pad(vectors.flip([1]), (0, 64))


def usage(fast):
    return [tuple(r) for r in fast.ledger.db.execute("SELECT id,hits,last_use,gain FROM synapses ORDER BY id")]


class MigrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source, self.target = [Path(self.tmp.name) / n for n in ("original", "new")]
        self.first, self.second = FixtureEncoder(), TargetEncoder()
        self.ctx = open_brain(self.source, self.first)
        self.fast, self.versions = self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)

    def test_reencodes_factors_preserves_rollback_and_pending_observations(self):
        self.fast.ledger.configure_fast("competitive8")
        one = self.fast.remember("青崖的代号是夜莺。", source="访谈/1")
        initial = consolidate(self.first, self.fast.ledger, self.versions, recipe="binding")
        self.fast.remember("青崖的代号是流沙。", source="访谈/2")
        second = consolidate(self.first, self.fast.ledger, self.versions)
        self.assertEqual(second["status"], "promoted")
        self.versions.rollback(initial["active"])
        self.fast.remember("青崖的代号是雨林。", source="外部模型", origin="external")
        self.fast.ask("青崖的代号是什么？")
        self.fast.weaken(one, 0.23)
        prior_history, prior_usage = self.fast.ledger.history(), usage(self.fast)
        prior_version = self.versions.revision()
        report = migrate(self.source, self.target, self.second)
        self.assertEqual(self.versions.revision(), prior_version)
        self.assertEqual(usage(self.fast), prior_usage)
        self.assertEqual(report["source_checkpoint_sha256"], self.versions.versions()[0]["sha256"])
        self.assertEqual(report["replay_recipe"], "binding")
        self.assertEqual(report, json.loads((self.target / "migration.json").read_text("utf-8")))
        with open_brain(self.target, self.second) as (target, versions):
            self.assertEqual(target.ledger.identity, self.fast.ledger.identity)
            self.assertEqual(target.ledger.fast_method(), "competitive8")
            self.assertEqual(target.ledger.history(), prior_history)
            self.assertEqual(usage(target), prior_usage)
            self.assertEqual(len(target.ledger.factors(float("inf"))[0]["key"]), self.second.dim)
            self.assertEqual(len(self.fast.ledger.factors(float("inf"))[0]["key"]), self.first.dim)
            self.assertEqual(target.ask("青崖的代号是什么？")["findings"][0]["value"], "流沙")
            self.assertEqual(parameter_answer(self.second, versions, "青崖的代号是什么？")["findings"][0]["value"], "夜莺")
            self.assertEqual(versions.load().source_ids, {one})

    def test_no_active_checkpoint_keeps_episodes_without_premature_training(self):
        self.fast.remember("青崖喜欢纸牌。", source="访谈")
        report = migrate(self.source, self.target, self.second)
        self.assertIsNone(report["target_active"])
        with open_brain(self.target, self.second) as (fast, store):
            self.assertEqual(len(fast.ledger.history()), 1)
            self.assertIsNone(store.load().version)

    def test_legacy_identity_keeps_its_readout_after_an_interrupted_schema_upgrade(self):
        self.fast.remember("青崖喜欢纸牌。", source="早期客户端")
        self.fast.ledger.db.execute("DELETE FROM fast_options")
        self.fast.ledger.db.execute("DROP TABLE write_receipts")
        report = migrate(self.source, self.target, self.second)
        self.assertEqual(report["fast_readout"], "hebb")
        with open_brain(self.target, self.second) as (fast, _):
            self.assertEqual(fast.ledger.fast_method(), "hebb")
            self.assertEqual(fast.ledger.history()[0].source, "早期客户端")
            self.assertEqual(fast.remember("另一条记录。", source="client", request_id="r1"), 2)

    def test_migration_rejects_collisions_changed_source_and_failed_gate(self):
        event = self.fast.remember("青崖喜欢纸牌。", source="访谈")
        consolidate(self.first, self.fast.ledger, self.versions)
        with self.assertRaisesRegex(ValueError, "same frozen"):
            migrate(self.source, self.target, self.first)
        with self.assertRaisesRegex(ValueError, "new destination"):
            migrate(self.source, self.source / "nested", self.second)
        self.target.mkdir()
        sentinel = self.target / "keep"
        sentinel.write_text("untouched")
        with self.assertRaisesRegex(ValueError, "new destination"):
            migrate(self.source, self.target, self.second)
        self.assertEqual(sentinel.read_text(), "untouched")
        other = self.target.with_name("alternative")
        with self.assertRaisesRegex(ValueError, "promotion"):
            migrate(self.source, other, self.second, steps=1)
        self.assertFalse(other.exists())
        # A representation which collapses all identities must fail even after a full training budget.
        collapsed = TargetEncoder()
        collapsed.encode = lambda texts: torch.zeros(len(texts), collapsed.dim)
        with self.assertRaisesRegex(ValueError, "promotion"):
            migrate(self.source, other, collapsed)
        self.assertFalse(other.exists())
        original = self.second.encode
        def simultaneous_use(texts):
            self.second.encode = original
            self.fast.weaken(event, 0.5)
            return original(texts)
        self.second.encode = simultaneous_use
        with self.assertRaises(ConcurrentUpdate):
            migrate(self.source, other, self.second)
        self.assertFalse(other.exists())
        self.assertEqual([r[-1] for r in usage(self.fast)], [0.5])
        self.assertFalse(list(self.source.parent.glob(".aca-migration-*")))
