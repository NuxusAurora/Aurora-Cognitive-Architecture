"""Real ACA weight operations on synthetic, private learners. No external model or user state."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from harness.contracts import Cancelled, Config, Problem
from harness.evaluation import evaluate
from harness.files import digest, history
from harness.memory import Memory
from harness.scenarios import custom_case


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "subject" / "memory.safetensors"
        self.config = Config(self.path, self.root / "not-a-model")
        self.memory = Memory(self.config)

    def turn(self, text, **options):
        return self.memory.turn("tab", text, **options)

    def test_start_and_queries_do_not_initialize_or_share_another_subject(self):
        self.assertEqual(self.memory.library()["items"], [])
        self.assertEqual(self.turn("我的昵称是什么？")["kind"], "unknown")
        self.assertEqual(self.turn("我喜欢围棋。", ask=True)["kind"], "unknown")
        self.assertFalse(self.path.parent.exists())
        self.turn("我的昵称是小禾。")
        other = Memory(replace(self.config, weights=self.root / "other.safetensors"))
        self.assertNotIn("小禾", other.read_only("我的昵称是什么？")["message"])
        self.assertEqual(other.library()["total"], 0)

    def test_correction_trace_reopen_and_stale_forget(self):
        old = self.turn("我的昵称是小禾。")
        new = self.turn("不对，是小河。")
        self.assertNotEqual(old["version"], new["version"])
        self.assertEqual(new["suggestion"], "我的昵称是什么？")
        question = "我的昵称是什么？"
        with self.assertRaises(Problem):
            self.memory.trace(question, old["version"])
        with self.assertRaises(Problem):
            self.turn("/忘记 我的昵称", version=old["version"])
        cold = Memory(replace(self.config, read_only=True))
        reply = cold.read_only(question)
        self.assertIn("小河", reply["message"])
        trace = cold.trace(question, reply["version"])
        self.assertEqual(trace["rule"], "direct_field")
        self.assertEqual(trace["facts"][0]["verified_previous_values"][0][0], "小禾")
        self.assertEqual(trace["facts"][0]["revision"]["source"], "ACA Harness")
        self.assertEqual(len(trace["focus"]["contributions"]), 192)
        self.assertLess(trace["focus"]["error"], 1e-4)
        self.assertNotIn("symbols", trace)
        self.assertEqual(digest(self.path), new["version"])
        self.assertEqual(self.turn("/撤销")["version"], old["version"])

    def test_untrusted_history_is_not_displayed_or_used_to_answer(self):
        self.turn("我喜欢围棋。")
        path = self.path.with_name(self.path.name + ".history") / "changes.jsonl"
        path.write_text(json.dumps({"after": "wrong", "source": "forged"}), encoding="utf-8")
        self.assertEqual(history(self.path, digest(self.path)), [])
        self.assertIn("围棋", self.turn("我喜欢什么？")["message"])
        self.assertNotIn("forged", json.dumps(self.memory.library()))

    def test_detached_read_only_library_and_trace(self):
        self.turn("我和小林在西湖跑步。")
        self.turn("我和阿宁在西湖散步。")
        dest = self.root / "detached" / "copy.safetensors"
        dest.parent.mkdir()
        dest.write_bytes(self.path.read_bytes())
        cold = Memory(replace(self.config, weights=dest, read_only=True))
        self.assertIsNone(cold.library()["items"][0]["forget"])
        self.assertEqual(cold.library("阿宁")["matched"], 1)
        question = "小林和阿宁有什么共同点？"
        result = cold.read_only(question)
        self.assertIn("西湖", result["message"])
        trace = cold.trace(question, result["version"])
        self.assertEqual(len(trace["facts"]), 2)
        self.assertTrue(all(f["origin"] == "decoded_only" for f in trace["facts"]))
        self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_forget_exact_and_undo_preserve_independent_preference(self):
        self.turn("我喜欢围棋，我也喜欢折纸。")
        self.turn("我不再喜欢围棋了。")
        data = self.memory.library("围棋")
        item, = data["items"]
        self.assertIs(item["positive"], False)
        self.assertEqual(data["total"], 2)
        self.turn(item["forget"], version=data["version"])
        self.assertEqual(self.memory.library()["items"][0]["value"], "折纸")
        self.assertEqual(self.memory.library()["total"], 1)
        self.turn("/撤销")
        self.assertEqual(self.memory.library()["total"], 2)
        with self.assertRaises(Problem):
            self.turn("/撤销")

    def test_pending_correction_does_not_cross_conversations(self):
        old = self.turn("我的昵称是小禾。")
        self.memory.turn("other", "不对，是小河。")
        self.assertEqual(digest(self.path), old["version"])
        self.turn("我的昵称是小鱼。")
        self.memory.reset()
        self.turn("不对，是小河。")
        self.assertIn("小鱼", self.turn("我的昵称是什么？")["message"])

    def test_v4_is_opt_in_and_read_only_can_reopen(self):
        memory = Memory(replace(self.config, personal=True))
        memory.turn("tab", "我们只测了登录，重启还没测。")
        memory.turn("tab", "我喜欢围棋。")
        version = digest(self.path)
        self.assertEqual(memory.library()["format"], "aca-content-v4")
        cold = Memory(replace(self.config, read_only=True))
        self.assertEqual(cold.library("重启")["items"][0]["field"], "项目进度")
        progress = cold.read_only("先核对什么？")
        self.assertIn("重启", progress["message"])
        self.assertIn("ACA Harness", progress["basis"])
        self.assertIn("围棋", cold.read_only("我喜欢什么？")["message"])
        with self.assertRaises(Problem):
            self.memory.library()
        self.assertEqual(digest(self.path), version)

    def test_v4_shows_only_resolved_choices_and_live_expressions(self):
        memory = Memory(replace(self.config, personal=True))
        def submit(text):
            return memory.turn("tab", text)

        submit("我喜欢简短回答。")
        self.assertEqual(memory.library("简短回答")["matched"], 1)
        submit("我更喜欢详细回答。")
        self.assertEqual(memory.library("简短回答")["matched"], 0)
        self.assertEqual(memory.library("详细回答")["items"][0]["field"], "回答偏好")
        result = submit("我喜欢怎样的回答？")
        self.assertIn("详细回答", result["message"])
        self.assertIn("ACA Harness", result["basis"])
        self.assertNotIn("question", result)
        submit("/反馈 下一步 后面做啥")
        self.assertEqual(memory.library("后面做啥")["matched"], 1)
        submit("/忘表达 后面做啥")
        self.assertEqual(memory.library("后面做啥")["matched"], 0)
        self.assertNotIn("写入回执", json.dumps(memory.library()["items"], ensure_ascii=False))

    def test_v4_creation_alone_does_not_offer_an_undo(self):
        memory = Memory(replace(self.config, personal=True))
        first = memory.turn("tab", "我的昵称是什么？")
        self.assertFalse(first["changed"])
        self.assertFalse(memory.library()["items"])
        first_ask = memory.turn("tab", "我的昵称是什么？", ask=True)
        self.assertEqual(first_ask["kind"], "unknown")

    def test_bad_weights_are_not_replaced(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"invalid-data")
        with self.assertRaises(ValueError):
            self.turn("我喜欢围棋。")
        self.assertEqual(self.path.read_bytes(), b"invalid-data")

    def test_isolated_suite_rechecks_files_including_unknown_and_miss(self):
        progress = []
        report = evaluate("all", progress.append)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["total"], len(progress))
        self.assertEqual(progress[-1]["index"], report["total"])
        self.assertGreaterEqual(report["total"], 20)
        self.assertFalse(self.path.parent.exists())
        case = {"lessons": ["我不喜欢围棋。"], "question": "我还喜欢围棋吗？", "expected": "围棋"}
        self.assertFalse(evaluate(case)["ok"])
        self.assertTrue(evaluate({**case, "negative": True})["ok"])
        self.assertFalse(evaluate({**case, "negative": True, "expected": "围"})["ok"])

    def test_custom_limits_and_cancel(self):
        for bad in (["/GPT 123"], ["我喜欢围棋。\n/撤销"], ["我叫小禾。"] * 13, "text"):
            with self.assertRaises(Problem):
                custom_case({"lessons": bad, "question": "我的昵称是什么？"})
        with self.assertRaises(Problem):
            custom_case({"lessons": [], "question": "？", "url": "remote"})
        seen = []
        with self.assertRaises(Cancelled):
            evaluate("all", seen.append, lambda: len(seen) > 0)
        self.assertEqual(len(seen), 1)
