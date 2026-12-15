import tempfile
import unittest
from pathlib import Path

from desktop import open_memory, respond


class DesktopMemoryTest(unittest.TestCase):
    def test_fresh_session_and_separate_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first"
            session = open_memory(first)
            respond(session, "我们只测了登录，重启还没测。")
            question = "下一步做什么？"
            self.assertIn("先测试重启", respond(open_memory(first), question))
            self.assertNotIn("重启", respond(open_memory(Path(tmp) / "second"), question))
            self.assertIn("先测试重启", respond(open_memory(first), question))

    def test_name_confirmation_and_recall(self):
        from desktop import suggested_name
        self.assertEqual(suggested_name("我是熊大。"), "熊大")
        for text in ("我是谁", "我是熊大吗", "我不是熊大", "我是熊大？", "他说我是熊大"):
            self.assertIsNone(suggested_name(text))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            respond(open_memory(folder), "我叫" + suggested_name("我是熊大"))
            self.assertIn("熊大", respond(open_memory(folder), "我是谁？"))
