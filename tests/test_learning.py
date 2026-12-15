"""End-to-end checks for zero-ledger learning and portable recovery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import secrets
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save

from brain.content import ContentNetwork, MAX_SYMBOLS
from brain.learning import learn
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.observations import observations
from brain.personal import PERSONAL_KEYS
from brain.weights import load_weights
from main import parser, run
from test_content import cold_chat


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.path = self.directory / "memory.safetensors"
        self.store = LiveWeights(self.path, "local-test")
        self.chat = LearningSession(self.store)

    def values(self, text):
        return [(f["value"], f["positive"]) for f in self.chat.handle(text)["result"]["findings"]]

    def test_learning_and_correction_after_weight_only_transfer_between_processes(self):
        nonce = "Q" + secrets.token_hex(8) + "🌙"
        with tempfile.TemporaryDirectory() as original:
            first = Path(original) / self.path.name
            rows = cold_chat(first, ["我叫小林，喜欢星际争霸。", f"我的代号是{nonce}。", "我叫什么？"], learn=True)
            self.assertTrue(rows[0]["learning"])
            self.assertFalse(rows[1]["continued"])
            self.assertTrue(rows[2]["continued"])
            self.assertEqual(rows[3]["result"]["findings"][0]["value"], "小林")
            self.path.write_bytes(first.read_bytes())
        self.assertFalse(Path(original).exists())
        self.assertEqual(list(self.directory.iterdir()), [self.path])
        rows = cold_chat(self.path, ["我也喜欢围棋。", "我不再喜欢星际争霸了。", "我改名叫小海。",
                                     "我的代号是什么？", "我们一起调试了记忆系统。"], learn=True)
        self.assertEqual(rows[1]["checked"], len(PERSONAL_KEYS))
        self.assertEqual(rows[1]["replayed"], 3)
        self.assertEqual(rows[4]["result"]["findings"][0]["value"], nonce)
        with safe_open(self.path, framework="pt") as file:
            self.assertIsNone(file.metadata())
            self.assertEqual(set(file.keys()), {"hidden", "output", "offset", "bias"})
        raw = self.path.read_bytes()
        rows = cold_chat(self.path, ["我叫什么名字？", "我还喜欢星际争霸吗？", "我喜欢什么？",
                                     "我的代号是什么？", "我们上次做了什么？", "我叫小星。"])
        self.assertTrue(rows[0]["read_only"])
        self.assertEqual(rows[1]["result"]["findings"][0]["value"], "小海")
        self.assertFalse(rows[2]["result"]["findings"][0]["positive"])
        self.assertEqual({f["value"] for f in rows[3]["result"]["findings"]}, {"围棋", "星际争霸"})
        self.assertEqual(rows[4]["result"]["findings"][0]["value"], nonce)
        self.assertEqual(rows[5]["result"]["findings"][0]["value"], "我们一起调试了记忆系统")
        self.assertEqual(rows[6]["event"], "help")
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertFalse(list(self.directory.rglob("*.sqlite*")))
        for file in self.directory.rglob("*"):
            if file.is_file():
                self.assertNotIn(nonce.encode(), file.read_bytes())

    def test_turn_admission_odd_cases_and_no_op_updates(self):
        for text in ["我是路人。", "我的昵称可能是小陈。", "如果我喜欢篮球呢？", "听说我喜欢围棋。",
                     "我喜欢围棋吗？", "不要记住我喜欢棉花糖。", "我喜欢象棋，别记住。",
                     "比如，我叫小王。", "我叫你帮我订一张票。", "我可能住在重庆。",
                     "我叫小张。意大利的首都是罗马。", "我喜欢它。", "/记住 地球是一种行星。",
                     "/记住 我的密码是123。", "/问 我喜欢小提琴。", "/GPT 我喜欢画画。"]:
            with self.subTest(text=text):
                self.assertNotEqual(self.chat.handle(text)["event"], "learned")
        self.assertFalse(self.path.exists())
        self.assertEqual(self.chat.handle("我最近住在上海。")["event"], "learned")
        self.assertEqual(self.chat.handle("我现在住在成都，我老家在苏州。")["event"], "learned")
        self.assertEqual(self.values("我住在哪里？"), [("成都", True)])
        self.assertEqual(self.values("我老家在哪儿？"), [("苏州", True)])
        self.chat.handle("我喜欢玩具，也喜欢围棋。")
        self.assertEqual(self.values("我喜欢什么？"), [("玩具", True), ("围棋", True)])
        before = self.path.read_bytes(), self.store.journal.read_bytes()
        self.assertEqual(self.chat.handle("我喜欢围棋。")["event"], "unchanged")
        self.assertEqual(before, (self.path.read_bytes(), self.store.journal.read_bytes()))

    def test_one_turn_correction_cannot_jump_across_users_or_changed_versions(self):
        self.chat.handle("以后叫我阿蓝。")
        self.assertEqual(self.chat.handle("不对，是阿岚。")["event"], "learned")
        self.assertEqual(self.values("我的昵称是什么？"), [("阿岚", True)])
        self.assertNotEqual(self.chat.handle("不对，是别人。")["event"], "learned")
        self.chat.handle("我的昵称改成云舟。")
        other = LearningSession(LiveWeights(self.path, "other"))
        other.handle("我的昵称是阿雪。")
        self.assertEqual(self.chat.handle("说错了，应该是小青。")["event"], "memory_error")
        self.assertEqual(self.values("我的昵称是什么？"), [("阿雪", True)])
        self.chat.handle("我喜欢画画。")
        self.assertNotEqual(self.chat.handle("不对，是唱歌。")["event"], "learned")

    def test_no_external_knowledge_or_gpt_output_trains_the_network(self):
        gpt = Mock(return_value="我喜欢蓝色。")
        session = LearningSession(self.store, gpt)
        session.handle("我的朋友是青原。")
        raw = self.path.read_bytes()
        for text in ["青原最近怎么样？", "我之前提过什么？", "我的目标是什么？", "/问 6×7等于几？"]:
            session.handle(text)
        gpt.assert_not_called()
        self.assertEqual(session.handle("6×7等于几？")["event"], "gpt")
        gpt.assert_called_once_with("6×7等于几？")
        self.assertEqual(self.values("我喜欢什么？"), [])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_forget_one_item_whole_field_and_undo_after_restart(self):
        self.chat.handle("我喜欢围棋，也喜欢跳棋。")
        self.chat.handle("我的昵称是小雨。")
        self.assertEqual(self.chat.handle("/忘记 我喜欢围棋")["event"], "forgotten")
        self.assertEqual(self.values("我喜欢什么？"), [("跳棋", True)])
        self.assertEqual(self.chat.handle("/忘记 我的昵称")["event"], "forgotten")
        self.assertEqual(self.values("我的昵称是什么？"), [])
        self.assertEqual(len(list(self.store.history.glob("undo-*"))), 1)
        other = LearningSession(LiveWeights(self.path, "other"))
        self.assertEqual(other.handle("/撤销")["event"], "undone")
        self.assertEqual(self.values("我的昵称是什么？"), [("小雨", True)])
        self.assertEqual(other.handle("/撤销")["event"], "memory_error")
        self.assertEqual(self.values("我喜欢什么？"), [("跳棋", True)])
        log = [json.loads(line) for line in self.store.journal.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["operation"] for e in log], ["learn", "learn", "forget", "forget", "undo"])
        self.assertEqual(log[-1]["source"], "other")
        self.assertTrue(all(x["after"] == y["before"] for x, y in zip(log, log[1:])))
        self.assertFalse(any(value in str(log) for value in ("小雨", "围棋", "跳棋")))

    def test_undo_initial_write_and_forget_last_fact_leave_reusable_empty_network(self):
        self.chat.handle("我叫小明。")
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.values("我叫什么？"), [])
        self.chat.handle("我喜欢蓝色。")
        self.assertEqual(self.chat.handle("/忘记 我的偏好")["event"], "forgotten")
        self.assertEqual(self.values("我喜欢什么？"), [])
        self.assertTrue(all(self.store.read().read(key) == [] for key in PERSONAL_KEYS))
        self.assertEqual(self.chat.handle("我喜欢绿色。")["event"], "learned")

    def test_two_writers_to_one_model_keep_both_updates(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            writers = [pool.submit(cold_chat, self.path, [text], learn=True)
                       for text in ("我的昵称是晨星。", "我喜欢小提琴。")]
            for writer in writers:
                self.assertEqual(writer.result()[1]["event"], "learned")
        self.assertEqual(self.values("我的昵称是什么？"), [("晨星", True)])
        self.assertEqual(self.values("我喜欢什么？"), [("小提琴", True)])

    def test_refuse_invalid_decodes_and_failed_or_oversized_candidate(self):
        self.path.write_bytes(save(ContentNetwork().state_dict()))
        raw = self.path.read_bytes()
        self.assertEqual(self.chat.handle("我叫阿月。")["event"], "memory_error")
        self.assertEqual(self.path.read_bytes(), raw)
        self.path.unlink()
        self.chat.handle("我叫阿月。")
        raw = self.path.read_bytes()
        with self.assertRaises(ValueError):
            learn(self.store.read(), observations("我喜欢山茶花。"), steps=1)
        self.assertEqual(self.chat.handle("我的计划是" + "X" * MAX_SYMBOLS)["event"], "memory_error")
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(self.values("我叫什么？"), [("阿月", True)])

    def test_saturated_prior_rebuilds_from_weight_recall_only(self):
        model, _ = learn(None, observations("我的昵称是小叶。我喜欢围棋。"))
        with torch.no_grad():
            model.output.mul_(100)
            model.bias.mul_(100)
        original = save(model.state_dict())
        candidate, report = learn(model, observations("我的昵称是春天。"))
        self.assertTrue(report["rebuilt"])
        self.assertFalse(report["continued"])
        self.assertLessEqual(report["steps"], 180)
        self.assertEqual(save(model.state_dict()), original)
        self.assertEqual(candidate.read(("用户", "昵称")), [("春天", True)])
        self.assertEqual(candidate.read(("用户", "喜欢")), [("围棋", True)])

    def test_mixed_updates_do_not_erase_prior_events_or_other_subjects(self):
        self.chat.handle("你的代号是北风。")
        expected = []
        for i in range(8):
            text = f"我们一起完成了第{i}轮测试"
            expected.append((text, True))
            self.assertEqual(self.chat.handle(text + "。")["event"], "learned")
            self.chat.handle(f"我的昵称是小雨{i}。")
            self.chat.handle("我喜欢围棋。" if i % 2 == 0 else "我不喜欢围棋。")
            self.assertEqual(self.values("我们做过什么？"), expected)
            self.assertEqual(self.values("我还喜欢围棋吗？"), [("围棋", i % 2 == 0)])
            self.assertEqual(self.values("我的昵称是什么？"), [(f"小雨{i}", True)])
            self.assertEqual(self.values("你的代号是什么？"), [("北风", True)])
        self.assertEqual(self.values("我们上次做了什么？"), expected[-1:])
        self.assertEqual(len(list(self.store.history.glob("undo-*"))), 1)

    def test_publication_failure_does_not_damage_prior_undo_or_history(self):
        self.chat.handle("我叫阿月。")
        self.chat.handle("我喜欢竹子。")
        files = {p: p.read_bytes() for p in self.directory.rglob("*") if p.is_file()}
        real_replace = os.replace

        def fail_last(source, target):
            if target == self.path:
                raise OSError("test failure")
            real_replace(source, target)

        with patch("brain.live_weights.os.replace", side_effect=fail_last):
            self.assertEqual(self.chat.handle("我喜欢樱花。")["event"], "memory_error")
        self.assertEqual(files, {p: p.read_bytes() for p in self.directory.rglob("*") if p.is_file()})
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.values("我喜欢什么？"), [])

    def test_switch_uses_isolated_state_and_cannot_select_two_destinations(self):
        with patch("sys.stdin", StringIO("我叫小秋。\n/退出\n")), redirect_stdout(StringIO()):
            args = parser().parse_args(["--state", str(self.directory), "chat", "--learn", "--offline"])
            self.assertEqual(run(args), 0)
        self.assertEqual(load_weights(self.path).read(("用户", "名字")), [("小秋", True)])
        self.assertFalse(any(self.directory.glob("*.sqlite*")))
        with self.assertRaises(ValueError):
            run(parser().parse_args(["--state", str(self.directory), "--weights", str(self.path), "chat", "--learn"]))
