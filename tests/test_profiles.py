"""Direct observations and similarity must survive independently in ordinary chat."""
from pathlib import Path
import tempfile
import unittest

import torch

from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.observations import observations
from brain.weights import load_weights


EXAMPLE = ("我观察到《水獭》有毛发、哺乳、游泳。"
           "我观察到《海狸》有毛发、哺乳、游泳。"
           "我测试了《黑鸭》的羽毛、产卵、游泳。"
           "我完成了《白鸭》的羽毛、产卵、游泳。"
           "我观察到《鸭嘴兽》有毛发、哺乳、游泳。"
           "我观察到《鸭嘴兽》有产卵、感电。"
           "我观察到《鸭嘴兽》没有羽毛。我的昵称是小月")
PROFILE = "鸭嘴兽整体像什么？"
PAIR = "鸭嘴兽既产卵又哺乳吗？"


class PersonalProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.source = cls.root / "original" / "memory"
        cls.session = LearningSession(LiveWeights(cls.source, "观察笔记"))
        entry = cls.session.handle(EXAMPLE)
        if entry["event"] != "learned":
            raise AssertionError(entry)
        cls.model = load_weights(cls.source)

    def test_similar_is_not_identical(self):
        answer = self.model.answer(PROFILE)
        details, summary = answer["findings"]
        self.assertEqual(details["present"], sorted(["毛发", "哺乳", "游泳", "产卵", "感电"]))
        self.assertEqual(details["absent"], ["羽毛"])
        self.assertEqual(set(summary["peers"]), {"水獭", "海狸"})
        self.assertEqual(set(summary["matched"]), {"毛发", "哺乳", "游泳"})
        self.assertEqual(set(summary["distinct"]), {"产卵", "感电"})
        self.assertEqual(summary["score"], .75)
        self.assertNotIn("鸭嘴兽", summary["peers"])
        self.assertEqual(answer, self.model.answer("《鸭嘴兽》有哪些特点？"))
        reply = display({"event": "query", "result": answer})
        for token in ("水獭", "毛发", "产卵", "哺乳", "羽毛", "感电"):
            self.assertIn(token, reply)

    def test_checks_need_local_evidence_and_do_not_leave_the_session(self):
        before = self.source.read_bytes()
        session = LearningSession(self.session.store, gpt=lambda text: self.fail(text))
        for text, reason in [(PAIR, "observed"), ("《鸭嘴兽》有哺乳、产卵吗？", "observed"),
                             ("《鸭嘴兽》有羽毛吗？", "checked_absent"),
                             ("《海狸》有产卵吗？", "unmeasured"), ("《鸭嘴兽》有夜视吗？", "unmeasured"),
                             ("《陌生》有产卵吗？", "unknown_title")]:
            result = session.handle(text)["result"]
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["kind"], "answer" if reason in ("observed", "checked_absent") else "unknown")
        self.assertEqual(before, self.source.read_bytes())

    def test_provenance_uses_only_observations_supporting_the_pair(self):
        report = explain(self.source, PAIR, verify_input=EXAMPLE, intervene=True, control="我的昵称是什么？")
        self.assertEqual(report["answer"], self.model.answer(PAIR))
        facts = report["sources"]["facts"]
        self.assertEqual(len(facts), 2)
        self.assertTrue(all(f["input_matches"] and "鸭嘴兽" in f["value"] for f in facts))
        self.assertTrue(all(f["revision"]["source"] == "观察笔记" for f in facts))
        self.assertEqual(report["decision"]["rule"], "observed_profile")
        trial = report["intervention"]
        self.assertEqual(trial["before"], trial["restored"])
        self.assertLessEqual(report["focus"]["error"], report["focus"]["tolerance"])
        cold = self.root / "detached"
        cold.write_bytes(self.source.read_bytes())
        copy = explain(cold, PAIR)
        self.assertEqual(copy["sources"]["history"], "unavailable")
        self.assertEqual(copy["answer"], report["answer"])

    def test_forget_undo_and_conflict(self):
        source = self.root / "edit" / "memory"
        source.parent.mkdir()
        source.write_bytes(self.source.read_bytes())
        session = LearningSession(LiveWeights(source, "修订"))
        self.assertEqual(session.handle("/忘记 我观察到《鸭嘴兽》有产卵、感电")["event"], "forgotten")
        self.assertEqual(session.handle(PAIR)["result"]["reason"], "unmeasured")
        self.assertEqual(set(session.handle(PROFILE)["result"]["findings"][1]["peers"]), {"海狸", "水獭"})
        self.assertEqual(session.handle("/撤销")["event"], "undone")
        self.assertEqual(session.handle(PAIR)["result"], self.model.answer(PAIR))
        self.assertEqual(session.handle("我测试了《鸭嘴兽》确认不支持产卵")["event"], "learned")
        self.assertEqual(session.handle(PAIR)["result"]["reason"], "conflicting_observations")
        report = explain(source, "《鸭嘴兽》有产卵吗？")
        self.assertEqual({f["value"] for f in report["sources"]["excluded"]},
                         {"我测试了《鸭嘴兽》确认不支持产卵", "我观察到《鸭嘴兽》有产卵、感电"})
        self.assertEqual(session.handle("《鸭嘴兽》有哺乳吗？")["result"]["reason"], "observed")
        self.assertNotIn("产卵", session.handle(PROFILE)["result"]["findings"][0]["present"])

    def test_one_object_needs_no_group_and_questions_are_not_assertions(self):
        source = self.root / "small" / "memory"
        session = LearningSession(LiveWeights(source, "独立记录"))
        self.assertEqual(session.handle("我观察到鸭嘴兽既产卵又哺乳。")["event"], "learned")
        self.assertEqual(len(session.handle(PROFILE)["result"]["findings"]), 1)
        self.assertEqual(session.handle(PAIR)["result"]["reason"], "observed")
        for text in (PAIR, "鸭嘴兽既产卵又哺乳。", "我观察到《甲》可能有羽毛", "我观察到《甲》有羽毛吗？"):
            self.assertFalse(observations(text))
        self.assertEqual(self.model.answer("《甲》有哪些特点？")["kind"], "unknown")

    def test_review_revises_one_measurement_without_erasing_joint_events(self):
        from brain.concept_paths import reports
        from brain.encounters import EVENTS
        memory = self.root / "review" / "memory"
        session = LearningSession(LiveWeights(memory, "现场复核"))
        old = "我观察到《甲》有A、B"
        other = "我观察到《甲》没有A、C"
        review = "我复核了《甲》确认没有A"
        query = "《甲》有A吗？"
        session.handle(f"{old}。{other}。我观察到《乙》有A")
        self.assertEqual(session.handle(query)["result"]["reason"], "conflicting_observations")
        self.assertEqual(session.handle(review)["event"], "learned")
        audit = explain(memory, query, verify_input=review)
        self.assertEqual(audit["answer"]["reason"], "checked_absent")
        current, = audit["sources"]["facts"]
        self.assertTrue(current["input_matches"])
        self.assertEqual(current["value"], review)
        self.assertEqual({f["value"] for f in audit["sources"]["excluded"]}, {old, other})
        self.assertEqual(session.handle("《甲》有B吗？")["result"]["findings"][0]["evidence"], [old])
        self.assertEqual(session.handle("《甲》有C吗？")["result"]["findings"][0]["evidence"], [other])
        events = session.store.read().read(EVENTS)
        self.assertEqual(reports(events)[0], {"甲": {"B"}, "乙": {"A"}})
        self.assertEqual(reports(events, absent=True)[0], {"甲": {"A", "C"}})
        self.assertEqual(len(events), 4)
        session.handle("我观察到《甲》有A")
        self.assertEqual(session.handle(query)["result"]["reason"], "conflicting_observations")
        session.handle("/撤销")
        self.assertEqual(session.handle(query)["result"], audit["answer"])
        self.assertEqual(session.handle("/忘记 " + review)["event"], "forgotten")
        self.assertEqual(session.handle(query)["result"]["reason"], "conflicting_observations")
        self.assertEqual(self.model.answer(PAIR)["reason"], "observed")

    def test_many_one_offs_do_not_dilute_similarity_or_enter_another_profile(self):
        from brain.profiles import ProfileQuestion, profile_answer
        rare = {f"稀有{i}" for i in range(50)}
        profiles = {"甲": {"A", "B"} | rare, "乙": {"A", "B"}, "丙": {"B"}}
        answer = profile_answer(ProfileQuestion("甲"), profiles, {}, route="weights")
        details, summary = answer["findings"]
        self.assertEqual(set(details["present"]), profiles["甲"])
        self.assertEqual(summary["peers"], ["乙"])
        self.assertEqual(set(summary["distinct"]), rare)
        self.assertEqual(summary["score"], 1.)
        check = profile_answer(ProfileQuestion("乙", ("稀有0",)), profiles, {}, route="weights")
        self.assertEqual(check["reason"], "unmeasured")

    def test_plain_observations_and_qualified_checks_route_locally(self):
        session = LearningSession(LiveWeights(self.root / "plain" / "memory", "独立记录"),
                                  gpt=lambda text: self.fail(text))
        statement = "我观察到鸭嘴兽有产卵、哺乳。我观察到鸭嘴兽没有羽毛。"
        self.assertEqual(session.handle(statement)["event"], "learned")
        for query in ("《鸭嘴兽》会产卵吗？", "鸭嘴兽既会产卵又会哺乳吗？", "你还记得鸭嘴兽既产卵又哺乳吗？"):
            self.assertEqual(session.handle(query)["result"]["reason"], "observed", query)
        self.assertEqual(session.handle("《鸭嘴兽》有羽毛吗？")["result"]["reason"], "checked_absent")
        self.assertEqual(session.handle("《鸭嘴兽》有羽毛、夜视吗？")["result"]["reason"], "checked_absent")
        self.assertFalse(observations("我观察到它有哺乳。"))

    def test_disputed_peer_attribute_is_not_described_as_unrecorded(self):
        from brain.profiles import ProfileQuestion, profile_answer
        rows = {"甲": {"A", "B", "例外"}, "乙": {"A", "B", "例外"}}
        answer = profile_answer(ProfileQuestion("甲"), rows, {"乙": {"例外"}}, route="weights")
        self.assertEqual(answer["findings"][1]["matched"], ["A", "B"])
        self.assertEqual(answer["findings"][1]["distinct"], ["例外"])
        reply = display({"event": "query", "result": answer})
        self.assertNotIn("没见到", reply)
        self.assertIn("尚未确认", reply)
