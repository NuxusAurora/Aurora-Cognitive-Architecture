from pathlib import Path
import tempfile
import unittest

import torch

from brain.consolidation import consolidate
from brain.domain import Question
from brain.runtime import open_brain, parameter_answer
from test_memory import FixtureEncoder


class LocalUpdateTests(unittest.TestCase):
    def test_only_changed_value_row_is_optimized_and_other_weights_survive_bitwise(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(Path(folder), enc) as (fast, store):
            for s, value in (("青崖", "墨棉"), ("桦池", "流沙")):
                fast.remember(f"{s}的代号是{value}。", source="初次")
            first = consolidate(enc, fast.ledger, store, recipe="typed_binding", update_mode="local")
            self.assertEqual((first["status"], first["metrics"]["effective_update"]), ("promoted", "full"))
            old = store.load()
            new_id = fast.remember("青崖的代号是赤舟。", source="修订", importance=0.1)
            insufficient = consolidate(enc, fast.ledger, store, steps=1)
            self.assertEqual(insufficient["status"], "rejected")
            self.assertEqual(store.load().version, first["active"])
            result = consolidate(enc, fast.ledger, store)
            self.assertEqual(result["status"], "promoted", result)
            metrics = result["metrics"]
            self.assertEqual((metrics["effective_update"], metrics["training_cues"], metrics["groups_updated"]),
                             ("local", 0, 1))
            current = store.load()
            self.assertEqual((current.update_mode, metrics["optimized_parameters"]), ("local", len(current.head.labels)))
            aligned = old.head.extend(current.head.subjects, current.head.relations, current.head.labels)
            for k, v in current.head.state_dict().items():
                if k != "bindings":
                    self.assertTrue(torch.equal(v, aligned.state_dict()[k]), k)
            s = current.head.subjects.index("桦池")
            self.assertTrue(torch.equal(current.head.bindings[s], aligned.bindings[s]))
            self.assertEqual(parameter_answer(enc, store, "", key=Question("青崖", "代号"))["findings"][0]["training_sources"], [new_id])
            support = fast.remember("青崖的代号是赤舟。", source="复核")
            strengthened = consolidate(enc, fast.ledger, store)
            self.assertEqual(strengthened["status"], "evidence_updated")
            self.assertIn(support, store.load().source_ids)
            fast.remember("南溪的代号是雾文。", source="新人物")
            expanded = consolidate(enc, fast.ledger, store)
            self.assertEqual((expanded["status"], expanded["metrics"]["effective_update"]), ("promoted", "full"))
            store.rollback(first["active"])
            self.assertEqual(parameter_answer(enc, store, "", key=Question("青崖", "代号"))["findings"][0]["value"], "墨棉")
