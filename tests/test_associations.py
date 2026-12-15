"""Evidence, learned cues and dense standalone checkpoints in fresh identities."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zlib

from safetensors.torch import load, save
import torch

from brain.content_codec import END, MAX_EXPANDED, decode, encode, payload
from brain.encounters import EVENTS, PERSON, encounter
from brain.learning import learn, recover
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.observations import observations
from brain.weights import load_weights
from test_content import cold_chat


class AssociationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "memory.safetensors"
        self.store = LiveWeights(self.path, "trial")
        self.external = Mock(return_value="我和朋友在星港散步。")
        self.chat = LearningSession(self.store, self.external)

    def findings(self, text):
        return self.chat.handle(text)["result"]["findings"]

    def test_do_not_turn_plans_questions_or_role_words_into_encounters(self):
        for text in ["我和小林约好在西湖跑步。", "我和小林说好在西湖跑步。", "我和小林下个月在西湖跑步。",
                     "我和小林没有在西湖跑步。", "明天我和小林在西湖跑步。", "我和他在西湖跑步。",
                     "我和小林在西湖没有跑步。", "我和小林一起去西湖跑步吗？", "如果我和小林在西湖跑步。",
                     "我和小林在西湖跑步，别记住。", "我和她在这里跑步。", "2026-02-29我和小林在西湖跑步。"]:
            with self.subTest(text=text):
                self.assertEqual(observations(text), [])
        self.assertEqual(encounter("我和小林上周在西湖跑步").person, "小林")

    def test_dense_values_keep_sign_order_unicode_and_positions(self):
        values = [("小舟Ω🌱" + str(i % 10), i % 3 == 2) for i in range(100)]
        data = payload(values)
        compact = encode(data, True)
        self.assertLess(len(compact), len(data))
        self.assertEqual(decode(compact, True), values)
        self.assertEqual(decode(encode(data, False), False), values)
        self.assertIsNone(decode(compact, False))
        for broken in [compact[1:], compact[:-1], compact[:-2] + [END], compact[:-1] + [0, END],
                       [*zlib.compress(bytes([254, 255])), END],
                       [*zlib.compress(bytes([255, 97]) * MAX_EXPANDED), END]]:
            self.assertIsNone(decode(broken, True))

    def test_original_115_event_stream_now_fits_a_single_half_precision_page(self):
        texts = [f"我们完成了第{i}轮校验和记录" for i in range(115)]
        entry = self.store.update(observations("。".join(texts)))
        self.assertEqual((entry["format"], entry["pages"]), ("aca-content-v3", 1))
        self.assertLess(entry["encoded_symbols"], entry["raw_symbols"])
        data = load(self.path.read_bytes())
        self.assertEqual(len(data), 4)
        self.assertTrue(all(t.dtype == torch.float16 for t in data.values()))
        self.assertLess(self.path.stat().st_size, 200_000)
        self.assertEqual(self.store.read().read(("我们", "经历")), [(t, True) for t in texts])
        one = next(iter(data))
        for bad in (data[one].float(), torch.full_like(data[one], float("nan"))):
            self.path.write_bytes(save({**data, one: bad}))
            with self.assertRaises(ValueError):
                self.store.read()

    def test_person_place_and_action_answers_depend_on_trained_cues(self):
        lines = ["我和小林在西湖跑步", "我和阿宁在西湖散步", "我和小林在北山散步"]
        reply = self.chat.handle("。".join(lines))
        self.assertEqual(reply["cues"], 6)
        self.assertEqual([f["value"] for f in self.findings("我和小林去过哪里？")], ["西湖", "北山"])
        self.assertEqual([f["value"] for f in self.findings("我在西湖做过什么？")], ["跑步", "散步"])
        links = self.findings("小林和阿宁有什么关联？")
        self.assertEqual([(f["relation"], f["value"]) for f in links], [("地点", "西湖"), ("活动", "散步")])
        self.assertEqual(links[0]["evidence"], lines[:2])
        self.assertEqual(self.findings("小林和小林有什么关联？"), [])
        self.assertEqual(self.findings("小林和陌生人有什么关联？"), [])
        self.assertEqual(self.findings("小林最近怎么样？"), [])
        self.external.assert_not_called()
        self.assertEqual(self.chat.handle("6*7")["event"], "gpt")
        self.external.assert_called_once_with("6*7")
        model = self.store.read()
        page = model.pages[0]
        self.assertEqual(page.predict((PERSON, "小林"))[0], [0, 0, 2, 0, END])
        predict = page.predict
        for bad in (None, [0, 0, END], [0, 0, 1, 0, END], [0, 0, 2, 0, 2, 0, END]):
            def substitute(key):
                return (bad, 1.0) if key == (PERSON, "小林") else predict(key)
            with patch.object(page, "predict", side_effect=substitute):
                self.assertEqual(model.read(EVENTS), [(t, True) for t in lines])
                self.assertEqual(model.answer("我和小林去过哪里？")["kind"], "unknown")
                self.assertEqual(model.answer("小林和阿宁有什么联系？")["kind"], "unknown")
                with self.assertRaises(ValueError):
                    learn(model, observations("我叫小羊。"))

    def test_new_patterns_are_local_count_distinct_days_and_retract_with_evidence(self):
        for text in ("我和小林在西湖跑步", "2026-01-01我和小林在西湖跑步", "我2026年1月1日和小林在西湖跑步",
                     "2026-01-02我和小林在西湖跑步"):
            self.assertNotIn("insights", self.chat.handle(text))
        self.assertEqual(self.findings("我通常和谁跑步？"), [])
        third = self.chat.handle("2026-01-03我和小林在西湖跑步")
        self.assertEqual(len(third["insights"]), 2)
        self.assertIn("观察到的规律", display(third))
        self.assertEqual(self.store.read().read(("用户", "习惯")), [])
        self.assertNotIn("insights", self.chat.handle("2026-01-04我和阿宁在北山跑步"))
        item, = self.findings("我通常在哪里跑步？")
        self.assertEqual((item["kind"], item["value"], len(item["days"]), item["observed_days"]),
                         ("pattern", "西湖", 3, 4))
        self.chat.handle("2026-01-05我和阿宁在北山跑步")
        self.assertEqual(self.findings("我经常和谁一起跑步？"), [])
        self.chat.handle("/忘记 2026-01-05我和阿宁在北山跑步")
        self.assertEqual(self.findings("我经常和谁一起跑步？")[0]["value"], "小林")
        self.chat.handle("/撤销")
        self.assertEqual(self.findings("我通常在哪里跑步？"), [])
        for word in ["小林", "西湖", "阿宁", "跑步", "insights", "evidence"]:
            self.assertNotIn(word, self.store.journal.read_text(encoding="utf8"))
        self.external.assert_not_called()

    def test_compact_is_explicit_for_small_legacy_files_and_can_be_undone(self):
        self.assertEqual(self.chat.handle("/压缩")["event"], "unchanged")
        self.assertFalse(self.path.exists())
        self.chat.handle("我叫小舟。我不喜欢围棋。")
        old = self.path.read_bytes()
        self.assertEqual(self.chat.handle("/压缩")["event"], "compacted")
        self.assertLess(self.path.stat().st_size, len(old))
        self.assertEqual(self.findings("我还喜欢围棋吗？")[0]["positive"], False)
        self.assertEqual(self.chat.handle("/压缩")["event"], "unchanged")
        self.chat.handle("/撤销")
        self.assertEqual(self.path.read_bytes(), old)

    def test_portable_taught_game_vocabulary_and_independent_cold_update(self):
        name = "苍穹九号"
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "old.safetensors"
            rows = cold_chat(first, [f"2026-06-0{i}我和阿竹在湖心岛玩了《{name}》。" for i in range(1, 4)], learn=True)
            self.assertTrue(all(r["event"] == "learned" for r in rows[1:-1]))
            self.path.write_bytes(first.read_bytes())
        raw = self.path.read_bytes()
        self.assertNotIn(name.encode(), raw)
        rows = cold_chat(self.path, [f"我通常和谁玩{name}？", f"我在哪里玩《{name}》？", "我和阿竹做过什么？"])
        self.assertEqual([r["result"]["findings"][0]["value"] for r in rows[1:-1]], ["阿竹", "湖心岛", "玩" + name])
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertFalse(self.store.history.exists())
        rows = cold_chat(self.path, ["我和阿泉在湖心岛跑步。", "阿竹和阿泉有什么共同点？",
                                    "/忘记 我和阿泉在湖心岛跑步。", "阿竹和阿泉有什么共同点？"], learn=True)
        self.assertEqual(rows[2]["result"]["findings"][0]["value"], "湖心岛")
        self.assertEqual(rows[4]["result"]["kind"], "unknown")
        self.assertFalse(list(self.path.parent.rglob("*.sqlite*")))
