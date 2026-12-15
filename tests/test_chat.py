from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import torch

from brain.runtime import open_brain
from brain.session import ChatSession, chat
from test_memory import FixtureEncoder


class ChatTests(unittest.TestCase):
    def test_new_sessions_share_only_persisted_data_and_distinct_sources(self):
        enc = FixtureEncoder()
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            with open_brain(Path(folder), enc) as (fast, store):
                first = ChatSession(enc, fast, store, "窗口")
                receipt = first.handle("我喜欢星际争霸。")
                self.assertEqual(first.handle("你好")["event"], "help")
                self.assertEqual(first.handle("/无效")["event"], "help")
                self.assertEqual(fast.ledger.watermark(), 1)
            output = StringIO()
            with open_brain(Path(folder), enc) as (fast, store):
                chat(enc, fast, store, "窗口", StringIO("我喜欢什么游戏？\n/记住 今天的风很大。\n/退出\n"),
                     output, json_lines=True)
                rows = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertNotEqual(rows[0]["session"], first.id)
                self.assertEqual(rows[1]["result"]["findings"][0]["value"], "星际争霸")
                self.assertEqual(rows[1]["result"]["evidence"][0]["source"], receipt["source"])
                self.assertEqual(rows[2]["event"], "stored")
                self.assertEqual(fast.ledger.get(rows[2]["id"]).claim, None)
                self.assertEqual(fast.ledger.watermark(), 2)
