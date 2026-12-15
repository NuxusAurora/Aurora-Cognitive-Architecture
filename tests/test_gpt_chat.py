from functools import partial
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import torch

from brain.runtime import open_brain
from brain.session import ChatSession, chat, display
from experiments import chat_transfer
from main import parser, run
from test_memory import FixtureEncoder


class GeneralQuestionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.encoder = FixtureEncoder()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        brain = open_brain(self.directory, self.encoder)
        self.fast, self.store = brain.__enter__()
        self.addCleanup(brain.__exit__, None, None, None)
        self.gpt = Mock(return_value="我喜欢蓝色。")
        self.session = ChatSession(self.encoder, self.fast, self.store, gpt=self.gpt, clarify=True)

    def test_general_questions_only_send_the_current_line_and_do_not_touch_memory(self):
        self.session.handle("青原的代号是纸船。")
        questions = ["6 × 7 等于多少？", "6*7", "六乘七等于几", "意大利的首都是什么？", "中国的首都是哪座城市",
                     "请告诉我中国的首都是哪里", "请解释彩虹的成因。", "帮我翻译 hello",
                     "请给我讲个故事", "为什么吉他能发声？", "水的化学式是什么", "为什么天空是蓝色的？",
                     "What is the opposite of cold?"]
        with patch("brain.session.ask", side_effect=AssertionError), \
             patch.object(self.fast, "remember", side_effect=AssertionError):
            for line in questions:
                with self.subTest(line=line):
                    reply = self.session.handle(line)
                    self.assertEqual(reply["event"], "gpt")
                    self.assertIn("GPT", display(reply))
        self.assertEqual(self.gpt.call_args_list, [call(line) for line in questions])
        self.assertEqual(self.session.writes, 1)
        self.assertEqual(self.fast.ledger.watermark(), 1)
        self.assertEqual([r["hits"] for r in self.fast.ledger.factors(self.fast.clock())], [0])

    def test_private_unknown_known_and_explicit_memory_questions_stay_local(self):
        self.session.handle("青原的宠物是小白。")
        self.session.handle("我喜欢折纸。")
        for line in ("青原的地址在哪里？", "新同事的宠物是什么？", "我上次提过什么？",
                     "小明的生日是哪天？", "她的代号是什么？", "还记得昨天的事吗？",
                     "What is my name?", "Where do I live?", "他的驻地呢？", "小明喜欢什么？",
                     "/问 意大利的首都是什么？", "/记住 6 × 7 是多少？", "/无效 你好？", "普通陈述"):
            with self.subTest(line=line):
                self.session.handle(line)
                self.session.handle("/取消")
                self.gpt.assert_not_called()
        for text, value in (("青原的宠物是什么？", "小白"), ("我喜欢什么？", "折纸")):
            result = self.session.handle(text)["result"]
            self.assertEqual(result["findings"][0]["value"], value)
        self.gpt.assert_not_called()
        self.assertEqual(self.fast.ledger.watermark(), 3)

    def test_incomplete_personal_questions_are_neither_forwarded_nor_saved_as_facts(self):
        session = ChatSession(self.encoder, self.fast, self.store, gpt=self.gpt)
        for text in ("计算机的原理是逻辑运算。", "Alice的项目是春天。"):
            self.assertEqual(session.handle(text)["event"], "stored")
        for line in ("我上次的手机号是多少", "张三的年龄是多少", "帮我查一下张三在哪里上班？",
                     "alice 什么时候出发？", "莉莉的昵称是什么？", "2026-12-12", "谁的邮箱是 a@example.org？"):
            with self.subTest(line=line):
                self.assertNotEqual(session.handle(line)["event"], "stored")
                self.gpt.assert_not_called()
        self.assertEqual(self.fast.ledger.watermark(), 2)

    def test_memory_suites_never_call_the_general_provider(self):
        for suite in chat_transfer.DIGESTS:
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as directory, \
                 patch.object(chat_transfer, "ChatSession", partial(ChatSession, gpt=self.gpt)):
                result = chat_transfer.run(Path(directory), self.encoder, suite)
                self.gpt.assert_not_called()
                self.assertFalse(result["violations"])
                self.assertFalse(result["misses"])

    def test_explicit_question_does_not_read_memory_or_consume_clarification(self):
        self.session.handle("青原的代号是纸船。")
        self.assertEqual(self.session.handle("她的呼号？")["event"], "clarify")
        pending = self.session.pending
        with patch.object(self.fast.ledger, "question_vocabulary", side_effect=AssertionError):
            self.assertEqual(self.session.handle("/GPT")["event"], "help")
            self.assertEqual(self.session.handle("/gpt　我喜欢什么？")["event"], "gpt")
            self.gpt.assert_called_once_with("我喜欢什么？")
            self.gpt.side_effect = RuntimeError("Codex 回答超时")
            self.assertEqual(self.session.handle("/GPT 6*7")["event"], "gpt_error")
        self.assertIs(self.session.pending, pending)
        self.assertEqual(self.session.handle("青原")["result"]["findings"][0]["sources"], [1])
        self.assertEqual(self.fast.ledger.watermark(), 1)

    def test_failure_does_not_retrieve_irrelevant_experiences_or_interrupt_chat(self):
        self.gpt.side_effect = RuntimeError("Codex 回答超时")
        output = StringIO()
        lines = "我喜欢折纸。\n6 × 7 等于多少？\n我喜欢什么？\n/退出\n"
        chat(self.encoder, self.fast, self.store, "local", StringIO(lines), output,
             json_lines=True, gpt=self.gpt)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in rows], ["session", "stored", "gpt_error", "query", "end"])
        self.assertEqual(rows[3]["result"]["findings"][0]["sources"], [1])
        self.gpt.assert_called_once_with("6 × 7 等于多少？")

    def test_cli_automatic_and_offline_modes(self):
        for flags, expected in (([], ["gpt", "gpt"]), (["--offline"], ["query", "help"])):
            args = parser().parse_args(["--state", str(self.directory), "chat", "--jsonl", *flags])
            output = StringIO()
            with patch("brain.backbone.FrozenBackbone", return_value=self.encoder), \
                 patch("codex_qa.ask_codex", return_value="罗马") as codex, \
                 patch("sys.stdin", StringIO("意大利的首都是什么？\n/GPT 意大利的首都？\n/退出\n")), \
                 patch("sys.stdout", output):
                self.assertEqual(run(args), 0)
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(rows[0]["gpt_enabled"], not flags)
            self.assertEqual([row["event"] for row in rows[1:-1]], expected)
            self.assertEqual(codex.call_count, 0 if flags else 2)
