"""Transfer from co-occurrence, with named categories kept separate from facts."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from brain.concepts import induce, project
from brain.encounters import EVENTS
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.preferences import QUALIFIERS
from test_content import cold_chat


TRAIN = (
    "我测试了《星岚》的存档、组队、匹配", "我测试了《北辰》的存档、组队、匹配",
    "我测试了《青峰》的存档、组队、联机", "我测试了《云岛》的存档、组队、联机",
    "我测试了《午后》的字幕、配音", "我测试了《晨光》的字幕、配音", "我测试了《日落》的字幕、配音",
)
PROBE = "《海岸》有匹配、联机，可能属于哪一类？"
RECALL = "《海岸》和哪些作品可能是同一类？"
LIKES = "我喜欢的作品里，哪些可能是游戏？"
TAGS = "我喜欢的游戏是星岚。我喜欢的游戏是青峰"
PEERS = sorted(["星岚", "北辰", "青峰", "云岛"])


class ConceptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.safetensors"
        self.store = LiveWeights(self.path, "synthetic")
        self.external = Mock(side_effect=AssertionError("local queries only"))
        self.chat = LearningSession(self.store, self.external)

    def learn(self, *lines):
        result = self.chat.handle("。".join(lines))
        self.assertEqual(result["event"], "learned", result)
        return result

    def ask(self, query):
        reply = self.chat.handle(query)
        self.assertEqual(reply["event"], "query", reply)
        return reply["result"]["findings"]

    def test_discover_groups_before_seeing_a_probe_or_a_category_name(self):
        self.learn(*TRAIN)
        before = self.path.read_bytes()
        query = "我测试过的作品可以怎么分组？"
        groups = self.ask(query)
        self.assertEqual({tuple(item["peers"]) for item in groups},
                         {tuple(PEERS), tuple(sorted(["午后", "晨光", "日落"]))})
        self.assertTrue(all(not item["category"] for item in groups))
        self.assertEqual(before, self.path.read_bytes())
        self.learn(TAGS)
        named = explain(self.path, query)
        self.assertEqual(named["answer"]["findings"], self.ask(query))
        known, = [item for item in self.ask(query) if item["category"]]
        self.assertEqual((known["peers"], known["category"]), (PEERS, "游戏"))
        self.assertEqual(set(known["matched"]), {"组队", "存档"})
        self.assertIn("推测", display(self.chat.handle(query)))

    def test_novel_pair_before_any_labels_then_name_without_changing_groups(self):
        self.learn(*TRAIN)
        before = self.path.read_bytes()
        item, = self.ask(PROBE)
        self.assertEqual((item["peers"], item["category"], item["hypothetical"]), (PEERS, "", True))
        self.assertEqual(self.ask(RECALL), [])
        self.assertEqual(self.ask("我还喜欢海岸吗？"), [])
        self.assertEqual(before, self.path.read_bytes())
        self.learn("我喜欢的游戏是星岚。我喜欢玩北辰")
        self.assertEqual(self.ask(PROBE)[0]["category"], "")
        self.learn("我喜欢的游戏是青峰")
        item, = self.ask(PROBE)
        self.assertEqual((item["peers"], item["category"]), (PEERS, "游戏"))
        self.assertNotIn("北辰", item["anchors"])
        self.learn("我喜欢的电影是云岛")
        item, = self.ask(PROBE)
        self.assertEqual((item["peers"], item["category"]), (PEERS, ""))
        self.assertEqual(self.ask("我喜欢什么游戏？")[0]["value"], "星岚")

    def test_one_cue_conflicts_sparse_or_imagined_evidence_never_suffices(self):
        self.learn(*TRAIN, TAGS)
        for features, stop in [("联机、联机", "single_feature"), ("联机、配音", "conflicting_groups"),
                               ("甲、乙", "no_supported_group"), ("联机、匹配、甲、乙", "low_coverage")]:
            query = f"《海岸》有{features}，可能属于哪一类？"
            report = explain(self.path, query)
            self.assertEqual(report["answer"]["kind"], "unknown")
            self.assertEqual(report["decision"]["induction"]["targets"]["海岸"]["stop"], stop)
            self.assertLessEqual(report["focus"]["error"], report["focus"]["tolerance"])
        self.assertEqual(self.ask(RECALL), [])
        self.assertEqual(self.ask("我喜欢的作品里哪些可能是电影？"), [])

    def test_unfamiliar_or_shared_context_is_not_a_vote_against_the_other_features(self):
        self.learn(*(line + "、启动" for line in TRAIN))
        for extra in ("甲", "启动"):
            question = f"《海岸》有匹配、联机、{extra}，可能属于哪一类？"
            self.assertEqual([f["peers"] for f in self.ask(question)], [PEERS])
        for extra in ("甲、乙", "配音"):
            self.assertEqual(self.ask(f"《海岸》有匹配、联机、{extra}，可能属于哪一类？"), [])

    def test_candidates_do_not_train_their_own_group_or_change_direct_answers(self):
        self.learn(*TRAIN, TAGS, "我喜欢海岸", "我喜欢玩沙子", "我不喜欢遗迹",
                   "我测试了《海岸》的联机", "我完成了《海岸》的匹配", "我测试了《遗迹》的联机、匹配",
                   "我测试了《沙子》的配音、字幕")
        before = self.path.read_bytes()
        reply = self.chat.handle(LIKES)
        self.assertIn("推测", display(reply))
        item, = reply["result"]["findings"]
        self.assertEqual((item["kind"], item["value"], item["category"]), ("concept", "海岸", "游戏"))
        self.assertFalse(item["hypothetical"])
        # A disliked work can be similar without being returned as a preference.
        self.assertEqual(self.ask(RECALL)[0]["peers"], sorted([*PEERS, "遗迹"]))
        self.assertFalse(self.ask("我还喜欢遗迹吗")[0]["positive"])
        self.assertEqual([r["value"] for r in self.ask("我喜欢玩什么游戏")], ["星岚", "青峰", "沙子"])
        self.assertEqual(self.path.read_bytes(), before)
        self.learn("我不喜欢海岸")
        self.assertEqual(self.ask(LIKES), [])
        self.assertFalse(self.ask("我还喜欢海岸吗")[0]["positive"])

    def test_weight_only_restart_and_trace_reconstruct_a_real_held_out_score(self):
        with patch("brain.learning.PAGE_PAYLOAD", 110):
            update = self.learn(*TRAIN, TAGS, "我喜欢海岸", "我测试了《海岸》的联机、匹配")
        self.assertGreater(update["pages"], 1)
        report = explain(self.path, LIKES)
        self.assertEqual(report["answer"], self.store.read().answer(LIKES))
        self.assertEqual(report["decision"]["rule"], "context_prototype")
        info = report["decision"]["induction"]
        self.assertNotIn("海岸", info["training"])
        self.assertFalse(any({"联机", "匹配"} <= set(row) for row in info["training"].values()))
        trial = info["targets"]["海岸"]
        hit, = [row for row in trial["scores"] if row["matched"]]
        group = info["groups"][hit["group"]]
        self.assertEqual(hit["score"], 0.5)
        self.assertEqual(hit["score"], sum(group["counts"][f] for f in trial["features"])
                         / (len(hit["matched"]) * len(group["members"])))
        facts = report["sources"]["facts"]
        self.assertEqual({f["value"] for f in facts if f.get("qualifier_origin") == "local_record"},
                         {"星岚", "青峰"})
        self.assertTrue(all(f["origin"] == "local_record" for f in facts))
        self.assertIn("海岸", [f["value"] for f in facts])
        with tempfile.TemporaryDirectory() as tmp:
            solo = Path(tmp) / "solo.safetensors"
            solo.write_bytes(self.path.read_bytes())
            self.assertEqual(cold_chat(solo, [LIKES])[1]["result"], report["answer"])
            self.assertEqual(explain(solo, LIKES)["sources"]["history"], "unavailable")
            self.assertEqual(list(solo.parent.iterdir()), [solo])

    def test_forget_an_exemplar_and_undo_recompute_without_stale_labels(self):
        self.learn(*TRAIN, TAGS, TRAIN[0], TRAIN[0])
        before = self.path.read_bytes()
        self.assertEqual(self.ask(PROBE)[0]["category"], "游戏")
        self.assertEqual(self.chat.handle("/忘记 " + TRAIN[1])["event"], "forgotten")
        self.assertEqual(self.ask(PROBE), [])
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.ask(PROBE)[0]["category"], "游戏")
        self.chat.handle("/忘记 我喜欢青峰")
        self.assertEqual(self.ask(PROBE)[0]["category"], "")

    def test_failed_decode_is_not_partial_concept_evidence(self):
        self.learn(*TRAIN, TAGS)
        model = self.store.read()
        read = model.read
        for key in (EVENTS, QUALIFIERS):
            with patch.object(model, "read", side_effect=lambda k: None if k == key else read(k)):
                self.assertEqual(model.answer(PROBE)["kind"], "unknown")

    def test_ubiquitous_features_and_single_objects_cannot_create_categories(self):
        self.assertFalse(induce({"a": {"x", "y"}, "b": {"x", "y"}, "c": {"q", "s"}}))
        data = {str(i): {"all", "A", "B"} if i < 3 else {"all", "C", "D"} for i in range(6)}
        groups = induce(data)
        self.assertEqual(len(groups), 2)
        self.assertIsNone(project(groups, {"A", "all"}))
        self.assertIsNone(project(groups, {"A", "B", "C"}))
        self.assertEqual(project(groups, {"C", "D"}).members, ("3", "4", "5"))

    def test_one_shared_feature_cannot_merge_two_otherwise_distinct_families(self):
        profiles = {group + str(j): set(group) for group in ("AB", "CD", "EF") for j in range(3)}
        # Only two of the three families share X, so a global stop-word filter cannot help.
        for name, features in profiles.items():
            if name[0] != "E":
                features.add("X")
        groups = induce(profiles)
        self.assertEqual(len(groups), 3)
        self.assertEqual(project(groups, {"A", "B", "X"}).members, ("AB0", "AB1", "AB2"))
        self.assertIsNone(project(groups, {"C", "A", "X"}))
        self.assertIsNone(project(groups, {"C", "X"}))
