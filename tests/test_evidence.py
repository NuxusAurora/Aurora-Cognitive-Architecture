from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from brain.checkpoints import Checkpoints
from brain.consolidation import consolidate
from brain.domain import Question
from brain.migration import migrate
from brain.runtime import ask, open_brain, parameter_answer
from brain.session import display
from test_memory import FixtureEncoder
from test_migration import TargetEncoder


class EvidenceTests(unittest.TestCase):
    def test_repeated_support_reuses_one_numeric_checkpoint_and_preserves_training_lineage(self):
        torch.set_num_threads(1)
        enc, other = FixtureEncoder(), TargetEncoder()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "source"
            with open_brain(state, enc) as (fast, store):
                first = fast.remember("青崖的代号是流沙。", source="initial")
                initial = consolidate(enc, fast.ledger, store, recipe="typed_binding", update_mode="local")
                self.assertEqual(initial["status"], "promoted")
                with patch("brain.consolidation.fit", side_effect=AssertionError("unexpected gradient training")):
                    for i in range(12):
                        fast.remember("青崖的代号是流沙。", source=f"witness/{i}")
                        new = consolidate(enc, fast.ledger, store)
                        self.assertEqual((new["status"], new["material_version"]), ("evidence_updated", 1))
                self.assertEqual(store.db.execute("SELECT count(*) FROM versions WHERE length(weight)>0").fetchone()[0], 1)
                key = Question("青崖", "代号")
                fact = parameter_answer(enc, store, "", key=key)["findings"][0]
                self.assertEqual(fact["training_sources"], [first])
                self.assertEqual(fact["support_sources"], list(range(1, 14)))
                store.rollback(1)
                self.assertNotIn("support_sources", parameter_answer(enc, store, "", key=key)["findings"][0])
                store.rollback(new["active"])
            report = migrate(state, root / "target", other)
            self.assertTrue(report["evidence_edition"])
            self.assertEqual((report["source_material_version"], report["target_material_version"]), (1, 1))
            self.assertNotEqual(report["source_material_sha256"], report["source_checkpoint_sha256"])
            self.assertEqual(report["training_sources"], 1)
            with open_brain(root / "target", other) as (_, store):
                self.assertEqual(store.load().update_mode, "local")
                restored = parameter_answer(other, store, "", key=key)["findings"][0]
                self.assertEqual((restored["training_sources"], restored["support_sources"]), ([1], list(range(1, 14))))
            with closing(Checkpoints(state / "cortex.sqlite3", enc, readonly=False)) as store:
                store.db.execute("UPDATE versions SET weight=? WHERE id=1", (b"damaged",))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    store.load()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    store.rollback(new["active"])

    def test_reaffirmation_after_a_conflict_separates_training_from_current_support(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(folder, enc) as (fast, store):
            first = fast.remember("青崖喜欢纸牌。", source="then")
            consolidate(enc, fast.ledger, store, recipe="typed_binding")
            fast.remember("青崖不喜欢纸牌。", source="intermediate")
            fresh = fast.remember("青崖喜欢纸牌。", source="now")
            fast.weaken(fresh, 0)
            before = ask(enc, fast, store, "读出这个字段。", Question("青崖", "喜欢"))
            self.assertEqual(before["kind"], "unknown")
            self.assertEqual(consolidate(enc, fast.ledger, store)["status"], "evidence_updated")
            result = ask(enc, fast, store, "读出这个字段。", Question("青崖", "喜欢"))
            self.assertEqual(result["route"], "cortex")
            self.assertEqual(result["findings"][0]["training_sources"], [first])
            self.assertEqual(result["findings"][0]["support_sources"], [fresh])
            self.assertIn(f"当前依据 #{fresh}，训练来源 #{first}", display({"event": "query", "result": result}))

    def test_ordinary_answer_respects_event_time_after_clock_moves_back(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        now = [100.]
        with tempfile.TemporaryDirectory() as folder, open_brain(folder, enc, clock=lambda: now[0]) as (fast, store):
            fast.remember("青崖喜欢纸牌。", source="interview")
            consolidate(enc, fast.ledger, store, recipe="typed_binding")
            now[0] = 90.
            self.assertEqual(ask(enc, fast, store, "青崖喜欢什么？")["kind"], "unknown")
            now[0] = 100.
            self.assertEqual(ask(enc, fast, store, "青崖喜欢什么？")["findings"][0]["sources"], [1])
