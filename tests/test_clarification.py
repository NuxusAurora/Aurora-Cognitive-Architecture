from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import torch

from brain.consolidation import consolidate
from brain.runtime import open_brain
from brain.session import ChatSession, chat, display
from test_memory import FixtureEncoder


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.encoder = FixtureEncoder()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.now = 1_800_000_000.
        brain = open_brain(Path(temp.name), self.encoder, clock=lambda: self.now)
        self.fast, self.store = brain.__enter__()
        self.addCleanup(brain.__exit__, None, None, None)
        self.session = self.start()
        for text in ("青原的代号是纸船。", "青原的驻地是长林。", "白霁的代号是轻羽。"):
            self.assertEqual(self.session.handle(text)["event"], "stored")

    def start(self):
        return ChatSession(self.encoder, self.fast, self.store, clarify=True)

    def test_vocabulary_excludes_unverified_low_confidence_and_later_observations(self):
        now = self.fast.clock()
        self.fast.remember("滕松的爱好是散步。", source="听闻", origin="external", occurred=now)
        self.fast.remember("春叶的笔名是远岚。", source="传言", confidence=0.64, occurred=now)
        self.now += 1
        self.fast.remember("长夏的颜色是红色。", source="核实", origin="reviewed", confidence=0.65)
        self.assertEqual(self.fast.ledger.question_vocabulary(now), ({"白霁", "青原"}, {"驻地", "代号"}))
        self.assertEqual(self.fast.ledger.question_vocabulary(self.fast.clock()),
                         ({"白霁", "青原", "长夏"}, {"驻地", "代号", "颜色"}))

    def test_person_then_field_and_no_writes_or_reinforcement_during_clarification(self):
        def hits():
            return [row["hits"] for row in self.fast.ledger.factors(self.fast.clock())]

        request = self.session.handle("青原和白霁的呼号是什么？")
        self.assertEqual(request["event"], "clarify")
        self.assertIn("谁", display(request))
        self.assertEqual(hits(), [0, 0, 0])
        answer = self.session.handle("白霁")["result"]
        self.assertEqual(answer["findings"][0]["sources"], [3])
        self.assertEqual(hits(), [0, 0, 1])
        self.assertEqual(self.session.handle("白霁")["event"], "help")
        request = self.session.handle("青原的代号和驻地是什么？")
        self.assertIn("青原", display(request))
        result = self.session.handle("驻地")["result"]
        self.assertEqual(result["findings"][0]["value"], "长林")
        self.assertEqual(self.fast.ledger.watermark(), 3)

    def test_interrupting_input_replaces_or_cancels_pending_question(self):
        for line in ("/取消", "不知道", "/记住 新经历", "我喜欢青梅。", "/退出", "/无效"):
            with self.subTest(line=line):
                session = self.start()
                session.handle("他的代号是什么？")
                session.handle(line)
                self.assertEqual(session.handle("白霁")["event"], "help")
        self.assertEqual(self.fast.ledger.watermark(), 5)
        self.session.handle("请问她的代号？")
        self.assertEqual(self.start().handle("青原")["event"], "help")
        answer = self.session.handle("青原在哪儿上班？")["result"]
        self.assertEqual(answer["findings"][0]["sources"], [2])
        self.assertEqual(self.session.handle("白霁")["event"], "help")

    def test_resolved_key_uses_existing_weights_and_current_sources(self):
        trained = consolidate(self.encoder, self.fast.ledger, self.store, recipe="typed_binding")
        self.assertEqual(trained["status"], "promoted")
        self.fast.weaken(1, 0)
        self.session.handle("对讲机里该怎么叫她？")
        learned = self.session.handle("青原")["result"]
        self.assertEqual(learned["route"], "cortex")
        self.assertEqual(learned["findings"][0]["training_sources"], [1])
        self.session.handle("他的代号呢？")
        self.fast.remember("青原的代号是新竹。", source="更正")
        corrected = self.session.handle("青原")["result"]
        self.assertEqual(corrected["findings"][0]["sources"], [4])
        self.fast.weaken(4, 0)
        self.assertEqual(self.session.handle("青原的呼号是什么？")["result"]["kind"], "unknown")

    def test_unseen_questions_cannot_fall_back_to_unrelated_experiences(self):
        self.fast.remember("寒秋的代号是未核实。", source="传闻", origin="external")
        for text in ("青原问陌生人的代号是什么？", "白霁的工作地点是什么？", "寒秋的呼号呢？"):
            result = self.session.handle(text)["result"]
            self.assertEqual(result["kind"], "unknown")
            self.assertNotIn("experiences", result)
        default = ChatSession(self.encoder, self.fast, self.store)
        self.assertEqual(default.handle("她的呼号呢？")["result"]["kind"], "experience_search")

    def test_jsonl_query_and_explicit_write(self):
        output = StringIO()
        lines = "/问 她的呼号？\n青原\n/记住 她的呼号？\n/退出\n"
        chat(self.encoder, self.fast, self.store, "实例", StringIO(lines), output,
             json_lines=True, clarify=True)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in rows], ["session", "clarify", "query", "stored", "end"])
        self.assertEqual(rows[2]["result"]["evidence"][0]["id"], 1)
        self.assertEqual(self.fast.ledger.get(rows[3]["id"]).text, "她的呼号？")

    def test_requests_without_question_marks_are_read_only(self):
        for line in ("请念出青原的呼号。", "麻烦核实青原的代号。", "白霁托我查青原的代号。",
                     "我想确认青原的代号。", "青原的代号是啥"):
            with self.subTest(line=line):
                reply = self.session.handle(line)
                self.assertEqual(reply["event"], "query")
                self.assertEqual(reply["result"]["findings"][0]["sources"], [1])
        self.assertEqual(self.session.handle("请列出青原的工作地点和呼号。")["event"], "clarify")
        self.assertEqual(self.fast.ledger.watermark(), 3)
        self.assertEqual(self.session.handle("我喜欢请回答。")["event"], "stored")

    def test_preference_summary_preserves_negative_values_and_specific_targets(self):
        self.session.handle("青原喜欢折纸。")
        self.session.handle("青原不喜欢跳棋。")
        summary = self.session.handle("白霁想知道青原的游戏喜好。")["result"]
        self.assertEqual({(f["value"], f["positive"]) for f in summary["findings"]},
                         {("折纸", True), ("跳棋", False)})
        targeted = self.session.handle("青原还喜欢跳棋吗？")["result"]
        self.assertEqual([f["sources"] for f in targeted["findings"]], [[5]])
        self.assertEqual(self.fast.ledger.watermark(), 5)

    def test_preference_object_survives_clarification_without_reinforcing_other_facts(self):
        self.session.handle("白霁喜欢折纸。")
        self.session.handle("白霁不喜欢跳棋。")
        for text in ("他还喜欢跳棋吗？", "她对跳棋感兴趣吗？", "青原和白霁喜不喜欢跳棋？"):
            with self.subTest(text=text):
                self.assertEqual(self.session.handle(text)["event"], "clarify")
                result = self.session.handle("白霁")["result"]
                self.assertEqual([(f["value"], f["positive"]) for f in result["findings"]], [("跳棋", False)])
        self.assertEqual(self.session.handle("白霁对围棋感兴趣吗？")["result"]["kind"], "unknown")
        self.assertEqual([r["hits"] for r in self.fast.ledger.factors(self.now)], [0, 0, 0, 0, 3])

    def test_reselection_accepts_known_names_and_resets_on_a_new_request(self):
        for line in ("换成白霁", "改成白霁吧"):
            with self.subTest(line=line):
                self.assertEqual(self.session.handle("他的呼号是什么？")["event"], "clarify")
                self.assertEqual(self.session.handle(line)["result"]["findings"][0]["sources"], [3])
        for line in ("改问青原的驻地。", "先说青原的工作地点吧。"):
            with self.subTest(line=line):
                self.session.handle("那白霁呢？")
                self.assertEqual(self.session.handle(line)["result"]["findings"][0]["sources"], [2])
                self.assertEqual(self.session.handle("代号")["event"], "help")
        self.session.handle("她的代号呢？")
        self.assertEqual(self.session.handle("换成白霁川")["event"], "help")
        self.assertEqual(self.session.handle("白霁")["event"], "help")
        self.assertEqual(self.fast.ledger.watermark(), 3)
        self.session.handle("那青原呢？")
        self.assertEqual(self.session.handle("白霁喜欢翻绳。")["event"], "stored")

    def test_new_question_and_cancellation_discard_the_previous_preference_target(self):
        self.session.handle("青原喜欢折纸。")
        self.session.handle("他喜欢跳棋吗？")
        self.assertEqual(self.session.handle("青原喜欢什么？")["result"]["findings"][0]["value"], "折纸")
        self.session.handle("她还喜欢折纸吗？")
        self.session.handle("/取消")
        self.assertEqual(self.session.handle("青原")["event"], "help")
        self.assertEqual(self.fast.ledger.watermark(), 4)

    def test_nested_unknowns_and_pronouns_do_not_reinforce_reporters(self):
        answer = self.session.handle("白霁听青原说，陌生人的代号是什么？")
        self.assertEqual(answer["result"]["kind"], "unknown")
        self.assertEqual(self.session.handle("青原问白霁想知道他的代号？")["event"], "clarify")
        self.assertEqual([r["hits"] for r in self.fast.ledger.factors(self.now)], [0, 0, 0])
        self.assertEqual(self.session.handle("青原")["result"]["findings"][0]["sources"], [1])

    def test_targeted_followup_can_use_weights_but_cannot_reuse_a_superseded_opinion(self):
        self.session.handle("青原喜欢折纸。")
        self.session.handle("青原不喜欢跳棋。")
        trained = consolidate(self.encoder, self.fast.ledger, self.store, recipe="typed_binding")
        self.assertEqual(trained["status"], "promoted")
        self.fast.weaken(5, 0)
        self.session.handle("他对跳棋感兴趣吗？")
        answer = self.session.handle("青原")["result"]
        self.assertEqual(answer["route"], "cortex")
        finding, = answer["findings"]
        self.assertEqual((finding["value"], finding["positive"], finding["training_sources"]), ("跳棋", False, [5]))
        self.session.handle("他对跳棋感兴趣吗？")
        corrected = self.fast.remember("青原喜欢跳棋。", source="核对")
        self.fast.weaken(corrected, 0)
        self.assertEqual(self.session.handle("青原")["result"]["kind"], "unknown")
        self.assertFalse(any(row["hits"] for row in self.fast.ledger.factors(self.now)))

    def test_unpunctuated_preference_questions_do_not_become_observations(self):
        self.session.handle("青原喜欢跳棋。")
        self.session.handle("跳棋属于棋类游戏。")
        for text in ("青原喜不喜欢跳棋", "青原爱不爱玩跳棋", "青原是不是喜欢跳棋", "青原喜欢还是讨厌跳棋"):
            with self.subTest(text=text):
                reply = self.session.handle(text)
                self.assertEqual(reply["event"], "query")
                self.assertEqual(reply["result"]["findings"][0]["sources"], [4])
        self.assertEqual(self.fast.ledger.watermark(), 5)
        self.assertEqual(self.session.handle("/记住 青原喜不喜欢跳棋？")["event"], "stored")
