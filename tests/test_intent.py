import tempfile
from pathlib import Path
import unittest

import torch

from brain.consolidation import consolidate
from brain.cortex import without_values
from brain.domain import Question
from brain.intent import relation_keys, subject_key
from brain.runtime import ask, open_brain, parameter_answer
from test_memory import FixtureEncoder


class TypedRoutingTests(unittest.TestCase):
    def test_explicit_keys_ambiguous_names_and_unseen_extensions(self):
        people = ["青崖", "绯泽", "用户"]
        self.assertEqual(subject_key("请问青崖使用的代号是什么？", people), "青崖")
        self.assertIsNone(subject_key("青崖枫的代号是什么？", people))
        self.assertIsNone(subject_key("乔青崖的代号是什么？", people))
        self.assertIsNone(subject_key("比较青崖和绯泽的代号。", people))
        self.assertEqual(subject_key("我喜欢什么游戏？", people), "用户")
        self.assertEqual(relation_keys("她的呼号叫什么？", ["代号", "驻地"]), {"代号"})
        self.assertEqual(relation_keys("她的代号和工作地点？", ["代号", "驻地"]), {"代号", "驻地"})

    def test_typed_lexicon_cannot_supply_a_value_after_ablation(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(Path(folder), enc) as (fast, versions):
            fast.remember("青崖的代号是墨棉。", source="口述")
            result = consolidate(enc, fast.ledger, versions, recipe="typed_binding")
            self.assertEqual(result["status"], "promoted", result)
            q = "请问青崖的呼号。"
            self.assertEqual(parameter_answer(enc, versions, q)["findings"][0]["value"], "墨棉")
            head = versions.load().head
            self.assertTrue(head.typed)
            self.assertEqual(without_values(head).classify(enc.encode([q]), texts=[q]), [[]])
            self.assertEqual(parameter_answer(enc, versions, "青崖枫的代号是什么？")["kind"], "unknown")

    def test_explicit_key_survives_fast_decay_and_cold_parameter_only_read(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(Path(folder), enc) as (fast, versions):
            original = fast.remember("青崖的代号是墨棉。", source="访谈")
            fast.remember("青崖喜欢纸牌。", source="访谈/喜好")
            fast.remember("桦池的代号是流沙。", source="值班表")
            self.assertEqual(consolidate(enc, fast.ledger, versions, recipe="binding")["status"], "promoted")
            fast.weaken(original, 0.)
            key = Question("青崖", "代号")
            answer = ask(enc, fast, versions, "按我选的字段回答。", key)
            self.assertEqual((answer["route"], answer["findings"][0]["value"]), ("cortex", "墨棉"))
            direct = parameter_answer(enc, versions, "", key=key)
            self.assertEqual(direct["findings"][0]["training_sources"], [original])
            self.assertEqual(parameter_answer(enc, versions, "", key=Question("紫棠", "代号"))["kind"], "unknown")
            self.assertEqual(parameter_answer(enc, versions, "", key=Question("青崖", "代号", "别的值"))["kind"], "unknown")
