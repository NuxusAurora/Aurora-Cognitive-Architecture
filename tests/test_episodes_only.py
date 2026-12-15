"""Memory-only identities admit personal evidence and predict episode addresses."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from brain.consolidation import consolidate, replay_groups
from brain.cortex import Readout, ReplayGroup, fit
from brain.domain import Claim, Episode, training_cues
from brain.episodic import EpisodeEncoder
from brain.runtime import ask, open_brain, parameter_answer
from brain.session import ChatSession
from main import parser, run
from test_memory import FixtureEncoder


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.encoder = EpisodeEncoder()
        ctx = open_brain(self.path, self.encoder)
        self.fast, self.store = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.gpt = Mock(return_value="我喜欢蓝色。")
        self.chat = ChatSession(self.encoder, self.fast, self.store, gpt=self.gpt)

    def read(self, text):
        return ask(self.encoder, self.fast, self.store, text)

    def train(self, **kwargs):
        return consolidate(self.encoder, self.fast.ledger, self.store, **kwargs)

    def test_external_knowledge_does_not_enter_either_path(self):
        for line in ("意大利的首都是罗马。", "水的化学式是 H2O。", "星际争霸属于即时战略游戏。",
                     "/记住 意大利的首都是罗马。", "地球是一种行星。", "我知道意大利的首都是罗马。"):
            with self.subTest(line=line):
                self.assertEqual(self.chat.handle(line)["event"], "ignored")
        self.gpt.assert_not_called()
        for line in ("意大利的首都是哪里？", "6 × 7 等于多少？", "/GPT 解释光合作用"):
            self.assertEqual(self.chat.handle(line)["event"], "gpt")
        self.assertEqual(self.gpt.call_count, 3)
        self.assertEqual(self.fast.ledger.watermark(), 0)
        self.assertEqual(self.read("我喜欢什么游戏？")["kind"], "unknown")
        self.assertEqual(self.train()["status"], "unchanged")
        self.assertIsNone(self.store.load().version)

    def test_direct_writes_and_replay_independently_check_provenance(self):
        for text, options in [("意大利的首都是罗马。", {}),
                              ("我喜欢围棋。", {"origin": "external"}),
                              ("我喜欢围棋。", {"origin": "simulation"}),
                              ("我喜欢围棋。", {"claim": Claim("意大利", "首都", "罗马")})]:
            with self.assertRaises(ValueError):
                self.fast.remember(text, source="test", **options)
        with self.assertRaises(ValueError):
            self.train(recipe="typed_binding")
        events = [
            Episode(1, "意大利的首都是罗马。", "a", "user", 1, 1, 1, 1, Claim("意大利", "首都", "罗马")),
            Episode(2, "我喜欢围棋。", "b", "user", 2, 2, 1, 1, Claim("用户", "喜欢", "围棋")),
            Episode(3, "我喜欢蓝色。", "c", "external", 3, 3, 1, 1, Claim("用户", "喜欢", "蓝色")),
            Episode(4, "我喜欢跳棋。", "d", "reviewed", 4, 4, 1, 1, Claim("用户", "喜欢", "蓝色")),
        ]
        groups = replay_groups(events, set(), addresses=True)
        self.assertEqual([g.answers for g in groups], [{(2, True): [2]}])
        with self.assertRaises(ValueError):
            fit(self.encoder, self.store.load().head, [ReplayGroup("意大利", "首都", {("罗马", True): [1]})], set())
        self.assertEqual(self.fast.ledger.watermark(), 0)

    def test_event_owners_sources_and_no_personal_fallback_to_gpt(self):
        observations = ["今天我和你一起调试了记忆系统。", "我们昨天去了巴黎。", "我昨天下午去了书店。",
                        "你上次帮我整理了日程。", "我的朋友是青原。"]
        for line in observations:
            with self.subTest(line=line):
                self.assertEqual(self.chat.handle(line)["event"], "stored")
        for line, expected in [("我们一起做过什么？", [1, 2]), ("我做过什么？", [3]), ("你做过什么？", [4]),
                               ("我的朋友是谁？", [5])]:
            result = self.chat.handle(line)["result"]
            self.assertEqual([e["id"] for e in result["evidence"]], expected)
        for line in ("青原最近怎么样？", "我上次提过什么？", "/问 意大利的首都是什么？"):
            self.assertEqual(self.chat.handle(line)["result"]["kind"], "unknown")
        self.gpt.assert_not_called()
        self.assertEqual(self.fast.ledger.watermark(), 5)

    def test_legacy_addresses_only_and_validate_again_after_reopening(self):
        texts = ["我喜欢星际争霸。", "昨天我们去了巴黎。", "我的昵称是小雨。"]
        for line in texts:
            self.chat.handle(line)
        self.assertEqual(self.read("我喜欢什么游戏？")["findings"][0]["value"], "星际争霸")
        result = self.train(recipe="linear")
        self.assertEqual(result["status"], "promoted", result)
        self.assertTrue(result["metrics"]["checks"]["encoder_unchanged"])
        self.assertNotIn("language_nll_before", result["metrics"])
        self.assertGreater(result["metrics"]["weight_delta_l2"], 0)
        metadata = json.dumps(self.store.versions(), ensure_ascii=False)
        for literal in ("星际争霸", "巴黎", "小雨"):
            self.assertNotIn(literal, metadata)
        self.assertEqual(self.store.load().head.labels, ((1, True), (2, True), (3, True)))
        self.assertEqual(self.train(recipe="linear")["status"], "unchanged")
        with self.assertRaises(ValueError):
            parameter_answer(self.encoder, self.store, "我喜欢什么游戏？")
        for index in range(1, 4):
            self.fast.weaken(index, 0)
        with open_brain(self.path, EpisodeEncoder()) as (fast, store):
            self.assertEqual(fast.ledger.identity, self.fast.ledger.identity)
            for index, q in enumerate(("我喜欢什么游戏？", "我们一起做过什么？", "我的昵称是什么？"), 1):
                result = ask(fast.encoder, fast, store, q)
                self.assertEqual(result["route"], "cortex")
                self.assertEqual(result["findings"][0]["training_sources"], [index])
                self.assertEqual(result["evidence"][0]["text"], texts[index-1])
            self.assertEqual(ask(fast.encoder, fast, store, "意大利的首都是哪里？")["kind"], "unknown")
        with self.assertRaises(ValueError):
            with open_brain(self.path, FixtureEncoder()):
                self.fail("An unrelated model must not open this identity")

    def test_corrections_outlive_rollback(self):
        self.chat.handle("我喜欢星际争霸。")
        self.assertEqual(self.train()["status"], "promoted")
        self.chat.handle("我不喜欢星际争霸。")
        q = "我还喜欢星际争霸吗？"
        self.assertFalse(self.read(q)["findings"][0]["positive"])
        self.fast.weaken(2, 0)
        self.assertEqual(self.read(q)["kind"], "unknown")
        self.assertEqual(self.train()["status"], "promoted")
        self.assertEqual(self.read(q)["findings"][0]["sources"], [2])
        self.store.rollback(1)
        self.assertEqual(self.read(q)["kind"], "unknown")
        self.store.rollback(2)
        self.assertFalse(self.read(q)["findings"][0]["positive"])

    def test_legacy_same_addresses_different_content_and_database_free_control(self):
        models = []
        answers = []
        for game in ("星际争霸", "围棋"):
            with tempfile.TemporaryDirectory() as d, open_brain(d, self.encoder) as (fast, store):
                fast.remember(f"我喜欢{game}。", source="demo")
                fast.remember("我们一起去了书店。", source="demo")
                self.assertEqual(consolidate(self.encoder, fast.ledger, store, recipe="linear")["status"], "promoted")
                fast.weaken(1, 0)
                result = ask(self.encoder, fast, store, "我喜欢什么游戏？")
                self.assertEqual(result["route"], "cortex")
                answers.append(result["findings"][0]["value"])
                head = store.load().head
                models.append((head.labels, head.state_dict()))
        self.assertEqual(answers, ["星际争霸", "围棋"])
        self.assertEqual(models[0][0], models[1][0])
        for name in models[0][1]:
            self.assertTrue(torch.equal(models[0][1][name], models[1][1][name]))
        with patch.object(sqlite3, "connect", side_effect=AssertionError):
            cues = [training_cues("用户", "喜欢")[0], training_cues("我们", "经历")[0]]
            vectors = self.encoder.encode(cues)
            for labels, weights in models:
                head = Readout(labels, self.encoder.dim)
                self.assertEqual(head.classify(vectors), [[], []])
                head.load_state_dict(weights)
                predicted = head.classify(vectors)
                self.assertEqual([[label[0] for label, _ in row] for row in predicted], [[1], [2]])

    def test_old_and_new_experiences_can_be_recalled_together(self):
        self.chat.handle("我们一起去了书店。")
        self.assertEqual(self.train()["status"], "promoted")
        self.fast.weaken(1, 0)
        self.chat.handle("我们一起修复了程序。")
        answer = self.read("我们做过什么？")
        self.assertEqual(answer["route"], "mixed")
        self.assertEqual([r["id"] for r in answer["evidence"]], [1, 2])
        self.assertEqual([r["id"] for r in self.read("我们上次做了什么？")["evidence"]], [2])
        self.assertEqual(self.read("你还记得我们做过什么吗？")["route"], "mixed")
        self.assertEqual(self.read("我们昨天做了什么？")["kind"], "unknown")

    def test_unsupported_commands_and_questions_do_not_create_memories(self):
        for line in ("你帮我查一下意大利的首都。", "我们讨论过地理知识吗？",
                     "我的名字是小明。水的化学式是 H2O。", "我的昵称是什么？"):
            self.assertNotEqual(self.chat.handle(line)["event"], "stored")
        self.assertEqual(self.fast.ledger.watermark(), 0)

    def test_similar_experiences_keep_different_times_and_never_supersede_each_other(self):
        for day in (2, 1):
            self.fast.remember("我们一起去了书店。", source="test", occurred=day)
        answer = self.read("我们做过什么？")
        self.assertEqual(len(answer["findings"]), 2)
        self.assertFalse(any(item["supersedes"] for item in answer["findings"]))
        self.assertEqual(self.read("我们上次做了什么？")["findings"][0]["sources"], [1])

    def test_chat_worker_and_ask_share_one_profile(self):
        def cli(*args, lines=""):
            options = parser().parse_args(["--state", str(self.path), "--memory-only", *args])
            with patch("sys.stdin", StringIO(lines)), redirect_stdout(StringIO()) as output:
                self.assertEqual(run(options), 0)
            return output.getvalue()

        with patch("codex_qa.ask_codex", side_effect=AssertionError):
            lines = "我喜欢折纸。\n/GPT 6*7\n/语言 测试\n/退出\n"
            rows = [json.loads(x) for x in cli("chat", "--jsonl", "--offline", lines=lines).splitlines()]
            self.assertTrue(rows[0]["memory_only"])
            self.assertFalse(rows[0]["gpt_enabled"])
            self.assertEqual([r["event"] for r in rows[1:]], ["stored", "help", "help", "end"])
            self.assertEqual(json.loads(cli("worker", "--once"))["status"], "promoted")
            cli("weaken", "1", "--factor", "0")
            self.assertEqual(json.loads(cli("ask", "我喜欢什么？"))["route"], "cortex")

    def test_no_language_model_import_or_default_identity_reuse(self):
        root = Path(__file__).resolve().parents[1]
        code = """
import sys
sys.modules['transformers'] = None
sys.modules['brain.language'] = None
sys.modules['brain.backbone'] = None
from main import parser, run
raise SystemExit(run(parser().parse_args(['--memory-only', 'chat', '--offline', '--jsonl'])))
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=self.path,
                                input="我喜欢折纸。\n我喜欢什么？\n/退出\n",
                                env={**os.environ, "PYTHONPATH": str(root), "PYTHONIOENCODING": "utf-8"},
                                capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.path / "state/personal/episodes.sqlite3").is_file())
        self.assertFalse((self.path / "state/episodes.sqlite3").exists())
        self.assertEqual(json.loads(result.stdout.splitlines()[2])["result"]["findings"][0]["value"], "折纸")
