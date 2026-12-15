"""Portable habits, evidence from dated activities and overflow of long timelines."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load, save

from brain.content import MAX_SYMBOLS, ContentNetwork
from brain.learning import learn, recover
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.observations import Edit, observations
from brain.weights import load_weights, weight_bytes
from test_content import cold_chat


class LongMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "personal.safetensors"
        self.store = LiveWeights(self.path, "test")
        self.gpt = Mock(side_effect=AssertionError("unexpected external request"))
        self.chat = LearningSession(self.store, self.gpt)

    def findings(self, text):
        return self.chat.handle(text)["result"]["findings"]

    def values(self, text):
        return [(item["value"], item["positive"]) for item in self.findings(text)]

    def test_explicit_habits_sign_changes_repetition_and_forgetting(self):
        self.chat.handle("我叫小冬。我喜欢游泳。")
        v1 = self.path.read_bytes()
        self.assertEqual(self.store.read().format, "aca-content-v1")
        reply = self.chat.handle("我每天早上都跑步。我习惯睡前读书。")
        self.assertEqual(reply["format"], "aca-content-v2")
        self.assertEqual(reply["pages"], 1)
        self.assertEqual(sum(t.numel() for t in load(self.path.read_bytes()).values()), 99331)
        self.assertEqual(self.chat.handle("我每天早上跑步。")["event"], "unchanged")
        self.assertEqual(self.values("我有哪些习惯？"), [("每天早上跑步", True), ("睡前读书", True)])
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.path.read_bytes(), v1)
        self.chat.handle("我习惯睡前读书。我每天早上跑步。我们每周六一起游泳。")
        self.chat.handle("我不再每天早上跑步了。")
        self.assertEqual(self.values("我还每天早上跑步吗？"), [("每天早上跑步", False)])
        self.assertEqual(self.values("我的习惯是什么？"), [("睡前读书", True)])
        self.assertEqual(self.values("我们经常做什么？"), [("每周六游泳", True)])
        self.assertEqual(self.values("你有什么习惯？"), [])
        self.chat.handle("/忘记 我每天早上跑步")
        self.assertEqual(self.values("我每天早上跑步吗？"), [])
        self.assertEqual(self.values("我习惯睡前读书吗？"), [("睡前读书", True)])
        self.chat.handle("/忘记 我的习惯")
        self.assertEqual(self.values("我的习惯是什么？"), [])
        self.assertEqual(self.values("我叫什么名字？"), [("小冬", True)])
        self.assertEqual(self.values("我喜欢什么？"), [("游泳", True)])
        self.assertEqual(self.values("我们有什么习惯？"), [("每周六游泳", True)])
        self.assertNotIn("跑步", self.store.journal.read_text(encoding="utf-8"))

    def test_evidence_needs_distinct_calendar_days_and_is_never_written_as_fact(self):
        for value in ["2026-05-03我早上跑步。", "我2026年5月3日早上跑步。", "2026-05-01我早上跑步。",
                      "今天我早上跑步。", "2026-05-02我们早上跑步。", "我2026-05-02晚上游泳。"]:
            self.assertEqual(self.chat.handle(value)["event"], "learned")
        self.assertEqual(self.findings("我有哪些习惯？"), [])
        self.chat.handle("我2026-05-02早上跑步。")
        raw = self.path.read_bytes(), self.store.journal.read_bytes()
        answer = self.chat.handle("我经常做什么？")
        self.assertIn("尚未确认为习惯", display(answer))
        item, = answer["result"]["findings"]
        self.assertEqual((item["kind"], item["value"]), ("repeated_activity", "早上跑步"))
        self.assertEqual(item["days"], ["2026-05-01", "2026-05-02", "2026-05-03"])
        self.assertEqual(self.values("我每天早上跑步吗？"), [])
        self.assertEqual((self.path.read_bytes(), self.store.journal.read_bytes()), raw)
        self.chat.handle("我每天早上跑步。")
        self.assertEqual(self.values("我经常做什么？"), [("每天早上跑步", True)])
        self.chat.handle("我不再每天早上跑步了。")
        self.assertEqual(self.findings("我有哪些习惯？"), [])
        self.chat.handle("/忘记 我2026-05-02早上跑步")
        self.chat.handle("/忘记 我的习惯")
        self.assertEqual(self.findings("我经常做什么？"), [])

    def test_non_evidence_and_questions_never_trigger_a_write(self):
        for text in ("我每天早上都跑步吗？", "我习惯睡前读书？", "听说我每天散步。",
                     "如果我每天跑步。", "我明天打算去游泳。", "我可能习惯睡前看书。",
                     "2026-02-29我早上跑步。", "2026-13-01我早上跑步。", "昨天他跑步了。",
                     "有人说我每天读书。", "我喜欢游泳这只是个例子。", "我每天跑步，别记。",
                     "我每天跑步。我朋友每天喝茶。", "我每天跑步还是散步？", "/问 我每天跑步。"):
            with self.subTest(text=text):
                self.assertNotEqual(self.chat.handle(text)["event"], "learned")
        self.assertFalse(self.path.exists())
        self.assertFalse(self.store.history.exists())

    def test_disclaimed_examples_reject_the_whole_turn(self):
        for suffix in ("这只是个例子", "只是一个例子", "这仅是一个例子", "只是举个例子"):
            with self.subTest(suffix=suffix):
                self.assertEqual(observations("我叫路路。我喜欢喝茶" + suffix + "。"), [])

    def test_stopping_an_activity_overrides_only_its_matching_routines(self):
        self.chat.handle("我每天早上跑步。我每周六跑步。我习惯读书。我们每天早上跑步。")
        self.chat.handle("我不再跑步了。")
        self.assertEqual(self.values("我有哪些习惯？"), [("读书", True)])
        self.assertEqual(self.values("我还每天早上跑步吗？"), [("每天早上跑步", False)])
        self.assertEqual(self.values("我们经常做什么？"), [("每天早上跑步", True)])
        self.chat.handle("我每周六跑步。")
        self.assertEqual(self.values("我还习惯跑步吗？"), [])
        self.assertEqual(self.values("我现在还每周六跑步吗？"), [("每周六跑步", True)])
        self.assertEqual(self.values("我还每天早上跑步吗？"), [("每天早上跑步", False)])

    def test_natural_phrasing_and_quoted_questions_keep_dates_and_actors_separate(self):
        self.chat.handle("我的习惯是每天早上跑步。我习惯在睡前读书。")
        self.assertEqual(self.values("你还记得我有哪些习惯吗？"), [("每天早上跑步", True), ("睡前读书", True)])
        self.chat.handle("2026年10月5日，我早上跑步。")
        self.chat.handle("我昨天跑了三公里。")
        self.chat.handle("我周六去看了展览。")
        self.assertEqual(self.values("你还记得我第一次做了什么吗？"), [("2026年10月5日我早上跑步", True)])
        self.assertEqual(self.values("我最近两次做了什么？"), [("我昨天跑了三公里", True), ("我周六去看了展览", True)])
        self.assertEqual(self.values("我们最近两次做了什么？"), [])
        self.assertEqual(observations("2026年10月5日，如果我早上跑步。"), [])
        self.assertEqual(observations("2026年10月5日，我的昵称是小吴。"), [])

    def test_event_selection_by_sequence_and_topic_is_local(self):
        self.assertEqual(self.values("我们上上次做了什么？"), [])
        events = ["我们一起去了湖边", "我们完成了桥梁测试", "我们一起去了书店", "我们讨论了桥梁设计"]
        for e in events:
            self.chat.handle(e)
        self.assertEqual(self.values("我们第一次做了什么？"), [(events[0], True)])
        self.assertEqual(self.values("我们上上次做了什么？"), [(events[-2], True)])
        self.assertEqual(self.values("我们最近两次做了什么？"), [(e, True) for e in events[-2:]])
        self.assertEqual(self.values("我们有哪些关于桥梁的经历？"), [(e, True) for e in events[1::2]])
        self.assertEqual(self.values("我们有哪些和书店有关的经历？"), [(events[2], True)])
        self.assertEqual(self.values("我们有哪些关于出差的经历？"), [])
        self.assertEqual(self.values("我第一次做了什么？"), [])

    def test_full_size_overflow_survives_file_only_transfer_and_reuses_untouched_page(self):
        # Retain the overflow case even with a lossless encoding of repeated prefixes.
        rng = random.Random(44)
        texts = [f"我们完成了第{i}轮校验和记录{rng.randbytes(38).hex()}" for i in range(115)]
        self.assertGreater(sum(1 + len(s.encode()) for s in texts), MAX_SYMBOLS)
        with tempfile.TemporaryDirectory() as other:
            origin = LiveWeights(Path(other) / "memory.safetensors", "run")
            report = origin.update(observations("。".join(texts)))
            self.assertEqual(report["pages"], 2)
            self.path.write_bytes(origin.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        before = load(self.path.read_bytes())
        self.assertEqual(len(before), 8)
        rows = cold_chat(self.path, ["我们第一次做了什么？", "我们上次做了什么？",
                                     "我习惯早起。", "我们做过什么？"], learn=True)
        self.assertEqual(rows[1]["result"]["findings"][0]["value"], texts[0])
        self.assertEqual(rows[2]["result"]["findings"][0]["value"], texts[-1])
        self.assertEqual(rows[3]["reused"], 1)
        self.assertEqual([i["value"] for i in rows[4]["result"]["findings"]], texts)
        after = load(self.path.read_bytes())
        first = [k for k in before if ".pages.0." in k]
        self.assertEqual(len(first), 4)
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in first))
        self.assertEqual(self.chat.handle("/忘记 我们的经历")["pages"], 1)
        self.assertEqual(self.values("我们做过什么？"), [])
        self.assertEqual(self.values("我的习惯是什么？"), [("早起", True)])
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.values("我们做过什么？"), [(v, True) for v in texts])
        self.assertFalse(list(self.path.parent.rglob("*.sqlite*")))

    def test_missing_page_rejected_and_failures_leave_previous_version_usable(self):
        with patch("brain.learning.PAGE_PAYLOAD", 40):
            self.chat.handle("我习惯早起。我们一起去了图书馆。我的昵称是小茶。")
            raw = self.path.read_bytes()
            tensors = load(raw)
            self.assertEqual(len(tensors), 8)
            for keep in (4, 7):
                bad = self.path.with_name("bad.safetensors")
                bad.write_bytes(save(dict(sorted(tensors.items())[:keep])))
                with self.assertRaises(ValueError):
                    load_weights(bad)
            with patch("brain.learning.MAX_PAGES", 2):
                result = self.chat.handle("我们一起去了另一家书店。我们完成了购物。")
                self.assertEqual(result["event"], "memory_error")
                self.assertEqual(self.path.read_bytes(), raw)
            with self.assertRaises(ValueError):
                learn(self.store.read(), observations("我每天晨跑。"), steps=1)
            self.assertEqual(self.path.read_bytes(), raw)
            self.assertEqual(self.values("我的昵称是什么？"), [("小茶", True)])
            self.assertEqual(len(self.store.journal.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(json.loads(self.store.journal.read_text(encoding="utf-8"))["format"], "aca-content-v2")

    def test_experimental_shapes_and_a_single_oversize_value_are_never_published(self):
        with self.assertRaises(ValueError):
            weight_bytes(ContentNetwork(hidden_size=384))
        self.chat.handle("我习惯早起。")
        before = recover(self.store.read())
        with self.assertRaises(ValueError):
            self.store.update([Edit(("用户", "经历"), "x" * (MAX_SYMBOLS - 1))])
        self.assertEqual(before, recover(self.store.read()))
