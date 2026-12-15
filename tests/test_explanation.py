"""Actual readout path, provenance and private weight interventions."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from brain.content_codec import END
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.preferences import QUALIFIERS
from brain.weights import weight_bytes
from test_content import cli


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "memory.safetensors"
        self.store = LiveWeights(self.path, "fixture")
        self.chat = LearningSession(self.store)

    def traced(self, text, **options):
        report = explain(self.path, text, **options)
        self.assertEqual(report["answer"], self.store.read().answer(text))
        slot = report["focus"]
        seq = report["sequences"][slot["sequence"]]
        self.assertEqual(slot["first"], seq["symbols"][slot["position"]])
        self.assertEqual(len(slot["neurons"]), 192)
        margin = math.fsum(n["activation"] * (n["first_weight"] - n["second_weight"])
                           for n in slot["neurons"]) + slot["first_bias"] - slot["second_bias"]
        self.assertAlmostEqual(slot["first_logit"] - slot["second_logit"], margin, delta=slot["tolerance"])
        self.assertAlmostEqual(slot["probability"], seq["probabilities"][slot["position"]])
        return report

    def test_apple_is_not_a_game_and_rule_rejection_has_no_fake_neurons(self):
        self.chat.handle("我喜欢苹果")
        read = self.traced("我喜欢什么")
        self.assertEqual(read["answer"]["findings"][0]["value"], "苹果")
        rejected = self.traced("我喜欢玩什么游戏", verify_input="我喜欢苹果")
        self.assertEqual(rejected["decision"]["stop"], "no_supported_category_match")
        self.assertEqual(rejected["sequences"][0]["decoded"], [("苹果", True)])
        self.assertFalse(rejected["decision"]["qualifier_field_available"])
        self.assertTrue(rejected["sources"]["excluded"][0]["input_matches"])
        self.assertEqual(rejected["answer"]["kind"], "unknown")
        self.assertEqual(self.traced("我可能喜欢什么游戏？")["answer"]["kind"], "unknown")
        self.assertEqual(self.traced("我还喜欢玩苹果吗？")["answer"]["kind"], "unknown")
        empty = self.traced("我的生日是什么？")
        self.assertEqual((empty["decision"]["stop"], empty["focus"]["first"]), ("learned_empty", END))
        stop = explain(self.path, "空气的密度是多少？")
        self.assertEqual(stop["decision"]["stop"], "before_network")
        self.assertNotIn("focus", stop)
        self.assertEqual(stop["sequences"], [])

    def test_explicit_qualifiers_are_preserved_updated_and_forgotten(self):
        for text in ("我喜欢玩星际争霸", "我喜欢的水果是苹果", "我喜欢围棋"):
            self.assertEqual(self.chat.handle(text)["event"], "learned")
        self.assertEqual(self.chat.handle("我喜欢玩星际争霸")["event"], "unchanged")
        for question, value in [("我喜欢玩什么游戏？", "星际争霸"), ("我喜欢哪款游戏", "星际争霸"),
                                ("我喜欢的游戏是什么？", "星际争霸"), ("我喜欢什么水果", "苹果"),
                                ("我喜欢的水果是什么？", "苹果"), ("我喜欢什么游戏呢？", "星际争霸"),
                                ("我还喜欢玩星际争霸吗？", "星际争霸")]:
            report = self.traced(question, sequence=1)
            self.assertEqual(report["focus"]["key"], QUALIFIERS)
            self.assertEqual([f["value"] for f in report["answer"]["findings"]], [value])
            self.assertEqual(report["sources"]["facts"][0]["origin"], "local_record")
            self.assertEqual(report["sources"]["facts"][0]["qualifier_origin"], "local_record")
        self.chat.handle("我不喜欢玩星际争霸")
        self.assertEqual(self.traced("我喜欢玩什么游戏")["answer"]["kind"], "unknown")
        self.assertFalse(self.traced("我还喜欢玩星际争霸吗？")["answer"]["findings"][0]["positive"])
        self.chat.handle("/忘记 我喜欢玩星际争霸")
        self.assertEqual(self.store.read().read(QUALIFIERS), [("水果/苹果", True)])
        self.chat.handle("/忘记 我的偏好")
        self.assertEqual(self.store.read().read(QUALIFIERS), [])

    def test_focus_selects_actual_second_value_and_explains_low_confidence(self):
        self.chat.handle("我喜欢苹果。我喜欢围棋")
        match = self.traced("我还喜欢围棋吗？")
        self.assertEqual(match["focus"]["position"], len("苹果".encode()) + 2)
        self.assertEqual(match["focus"]["first"], "围".encode()[0])
        model = self.store.read()
        with torch.no_grad():
            model.output.zero_()
            model.bias.zero_()
        self.path.write_bytes(weight_bytes(model))
        rejected = self.traced("我喜欢什么？")
        self.assertEqual(rejected["decision"]["stop"], "unreliable_field")
        self.assertEqual(rejected["sequences"][0]["stop"], "low_confidence")
        self.assertLess(rejected["focus"]["probability"], rejected["min_probability"])
        self.assertEqual(rejected["sources"]["history"], "broken_chain")

    def test_explanation_does_not_reinstate_a_reverted_record(self):
        original = self.chat.handle("我的昵称是小树")
        self.chat.handle("我的昵称是小河")
        self.chat.handle("/撤销")
        source, = self.traced("我的昵称是什么？")["sources"]["facts"]
        self.assertEqual(source["revision"]["after"], original["after"])
        self.assertNotIn("verified_previous_values", source)

    def test_correction_bound_to_actual_version_optional_history_and_exact_input(self):
        self.chat.handle("我的昵称是小禾")
        updated = self.chat.handle("不对，是小河。")
        query = "我的昵称是什么？"
        source, = self.traced(query, verify_input="不对，是小河。")["sources"]["facts"]
        self.assertEqual(source["verified_previous_values"], [("小禾", True)])
        self.assertTrue(source["input_matches"])
        self.assertEqual(source["revision"]["after"], updated["after"])
        self.assertFalse(explain(self.path, query, verify_input="我的昵称是小河")["sources"]["facts"][0]["input_matches"])
        log = self.store.journal.read_text(encoding="utf8")
        self.assertNotIn("小河", log)
        broken = [json.loads(row) for row in log.splitlines()]
        broken[0]["after"] = broken[1]["before"] = "缺失"
        self.store.journal.write_text("\n".join(map(json.dumps, broken)), encoding="utf8")
        sources = self.traced(query)["sources"]
        self.assertEqual(sources["history"], "broken_chain")
        self.assertEqual(sources["facts"][0]["origin"], "decoded_only")
        single = self.path.with_name("solo.safetensors")
        single.write_bytes(self.path.read_bytes())
        report = cli("--weights", single, "explain", query, "--position", 3)
        self.assertEqual(report["sources"]["history"], "unavailable")
        self.assertEqual(report["sources"]["facts"][0]["origin"], "decoded_only")
        self.assertEqual(report["answer"]["findings"][0]["value"], "小河")
        self.assertFalse(Path(str(single) + ".history").exists())
        self.assertFalse(list(self.path.parent.rglob("*.sqlite*")))

    def test_intervention_restores_scores_answers_and_preserves_every_file(self):
        self.chat.handle("我的昵称是小河。我喜欢苹果。")
        def snapshot():
            return {p: p.read_bytes() for p in self.path.parent.rglob("*") if p.is_file()}
        original = snapshot()
        query = "我的昵称是什么？"
        for units in (None, [0]):
            result = self.traced(query, intervene=True, control="我喜欢什么？", units=units)["intervention"]
            self.assertEqual(result["before"], result["restored"])
            if units:
                self.assertEqual(result["units"], units)
                for question in ("target", "control"):
                    self.assertEqual(result["before"][question]["answer"], result["changed"][question]["answer"])
            else:
                self.assertLess(result["changed"]["target"]["fixed_margin"], 0)
                self.assertNotEqual(result["before"]["target"]["answer"], result["changed"]["target"]["answer"])
                # A broad lesion can change unrelated answers too. Record either outcome.
                self.assertNotEqual(result["before"]["control"]["fixed_margin"],
                                    result["changed"]["control"]["fixed_margin"])
        for options in ({"sequence": 5}, {"position": -1}, {"intervene": True, "control": "我的昵称是什么"},
                        {"intervene": True, "units": [192], "control": "我喜欢什么？"}):
            with self.assertRaises(ValueError):
                explain(self.path, query, **options)
        self.assertEqual(original, snapshot())

    def test_cross_page_link_cites_both_records_and_decodes_cue_positions(self):
        with patch("brain.learning.PAGE_PAYLOAD", 56):
            for line in ("我和小林在西湖跑步", "我和阿宁在西湖散步"):
                self.assertEqual(self.chat.handle(line)["event"], "learned")
        trace = self.traced("小林和阿宁有什么联系？")
        self.assertEqual(trace["decision"]["rule"], "shared_evidence")
        self.assertEqual(trace["focus"]["encoding"], "cue_positions_le16")
        self.assertEqual({s["page"] for s in trace["sequences"]}, {0, 1})
        records = trace["sources"]["facts"]
        self.assertEqual([r["value"] for r in records], ["我和小林在西湖跑步", "我和阿宁在西湖散步"])
        self.assertEqual(records[0]["revision"]["after"], records[1]["revision"]["before"])
        self.assertEqual(trace["answer"]["findings"][0]["value"], "西湖")
        reply = self.traced("我和阿宁去过哪里？")
        self.assertEqual(reply["focus"]["page"], 1)
        self.assertEqual(reply["sequences"][reply["focus"]["sequence"]]["verified_evidence"],
                         ["我和阿宁在西湖散步"])

    def test_compressed_activity_reports_are_distinct_from_their_encoded_symbols(self):
        for i in range(1, 4):
            self.chat.handle(f"2026-01-{i:02}我和小叶在北山跑步")
        report = self.traced("我通常和谁跑步？", sequence=0)
        self.assertEqual(report["focus"]["encoding"], "zlib")
        self.assertEqual(report["decision"]["rule"], "distinct_days_and_share")
        self.assertEqual(len(report["sequences"][0]["decoded"]), 3)
        self.assertEqual(len(report["sources"]["facts"]), 3)
        self.chat.handle("2026-01-02我和阿云在北山跑步")
        self.assertEqual(self.traced("我通常和谁跑步？")["answer"]["kind"], "unknown")
        self.assertEqual(self.traced("我通常在哪里跑步？")["answer"]["kind"], "answer")
        self.chat.handle("我不再跑步了。")
        self.assertEqual(self.traced("我通常在哪里跑步？")["answer"]["kind"], "unknown")
