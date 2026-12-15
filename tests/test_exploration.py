"""A pending inquiry is local to one conversation and one exact memory version."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from brain.encounters import EVENTS
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from main import parser, run


SCENE = ("我观察到《甲》有联机、配音。我观察到《甲》没有字幕。"
         "我观察到《乙》有联机、字幕。我观察到《乙》没有配音。"
         "我观察到《海岸》有联机。")
PAIR = "《海岸》有舞蹈、音乐吗？"


class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "initial"
            entry = LearningSession(LiveWeights(path, "initial")).handle(SCENE)
            if "inquiry" in entry or entry["event"] != "learned":
                raise AssertionError(entry)
            cls.initial = path.read_bytes()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "learner"
        self.path.write_bytes(self.initial)
        self.store = LiveWeights(self.path, "现场")
        self.external = Mock(return_value="我观察到《海岸》有字幕")
        self.session = LearningSession(self.store, self.external, active=True)

    def test_without_a_query_boot_learn_explain_and_reopen(self):
        row = self.session.start()
        prompt = row["inquiry"]
        self.assertEqual((prompt["kind"], prompt["target"], prompt["remaining"]), ("distinguish", "海岸", 2))
        self.assertEqual(self.store.read().answer(prompt["question"])["reason"], "unmeasured")
        self.assertIn(prompt["question"], display(row))
        self.assertFalse(self.store.history.exists())
        self.assertEqual(self.session.handle("/为什么")["inquiry"], prompt)
        self.assertIn("比特", display(self.session.handle("/为什么")))
        self.assertEqual(self.path.read_bytes(), self.initial)
        reply = self.session.handle("/答 没有")
        self.assertEqual(reply["event"], "learned")
        self.assertEqual(reply["before"], prompt["version"])
        self.assertEqual(reply["recheck"]["result"]["reason"], "checked_absent")
        self.assertGreater(reply["recheck"]["reduction_bits"], 0.)
        self.assertNotEqual(reply["inquiry"]["feature"], prompt["feature"])
        source, = explain(self.path, prompt["question"], verify_input="/答 没有")["sources"]["facts"]
        self.assertTrue(source["input_matches"])
        self.assertTrue(source["revision"]["elicited"])
        self.assertEqual(source["revision"]["source"], "现场")
        self.assertNotIn("海岸", self.store.journal.read_text(encoding="utf8"))
        cold = LearningSession(self.store, active=True)
        another = cold.start()["inquiry"]
        self.assertNotEqual(another["feature"], prompt["feature"])
        self.assertEqual(self.store.read().answer(another["question"])["reason"], "unmeasured")
        self.assertEqual(cold.handle("有。")["recheck"]["result"]["reason"], "observed")
        self.assertEqual(cold.handle("/探索")["inquiry_stop"], "no_candidate")
        self.external.assert_not_called()

    def test_new_memories_prompt_without_the_user_asking_and_old_mode_stays_quiet(self):
        blank = self.path.with_name("empty")
        auto = LearningSession(LiveWeights(blank, "空"), active=True)
        self.assertEqual(auto.start()["inquiry_stop"], "no_candidate")
        self.assertFalse(blank.exists())
        self.assertEqual(auto.handle(SCENE)["inquiry"]["target"], "海岸")
        plain = LearningSession(self.store)
        self.assertNotIn("inquiry", plain.start())
        self.assertNotIn("inquiry", plain.handle(PAIR))
        self.assertEqual(plain.handle("/探索 《海岸》")["inquiry"]["target"], "海岸")
        self.assertEqual(plain.handle("/探索 《其他》")["inquiry_stop"], "unknown_title")
        self.assertEqual(plain.handle("/探索 《海岸》 其他")["event"], "help")
        self.assertEqual(self.path.read_bytes(), self.initial)

    def test_explicit_question_is_retested_until_first_disproof_or_all_positive(self):
        row = self.session.handle("/问 " + PAIR)
        self.assertEqual(row["result"]["reason"], "unmeasured")
        self.assertEqual(row["inquiry"]["feature"], "舞蹈")
        self.assertEqual(row["inquiry"]["kind"], "gap")
        after_one = self.session.handle("有")
        self.assertEqual(after_one["goal"]["result"]["reason"], "unmeasured")
        self.assertEqual(after_one["inquiry"]["feature"], "音乐")
        after_both = self.session.handle("有")
        self.assertEqual(after_both["goal"]["result"]["reason"], "observed")
        self.assertEqual(after_both["inquiry_stop"], "settled")
        self.assertNotIn("inquiry", after_both)
        self.assertIn("舞蹈和音乐", display(after_both))
        self.session.handle("《海岸》有红色、蓝色吗？")
        disproof = self.session.handle("没有")
        self.assertEqual(disproof["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(disproof["inquiry_stop"], "settled")
        self.assertNotIn("inquiry", disproof)
        self.assertEqual(self.store.read().answer("《海岸》有蓝色吗？")["reason"], "unmeasured")

    def test_full_explicit_answer_completes_the_same_goal(self):
        self.session.handle(PAIR)
        reply = self.session.handle("我观察到《海岸》没有舞蹈。")
        self.assertEqual(reply["event"], "learned")
        self.assertEqual(reply["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(reply["inquiry_stop"], "settled")
        self.assertNotIn("elicited", reply)

    def test_repeating_the_pending_question_keeps_one_prompt_and_rechecks_the_goal(self):
        session = LearningSession(self.store, active=True, budget=1)
        pending = session.start()["inquiry"]
        same = session.handle(pending["question"])
        self.assertEqual(same["result"]["reason"], "unmeasured")
        self.assertEqual(same["inquiry"], pending)
        answer = session.handle("没有")
        self.assertEqual(answer["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(answer["inquiry_stop"], "settled")

    def test_malformed_refocus_and_unrelated_edits_release_the_previous_prompt(self):
        self.session.start()
        self.assertEqual(self.session.handle("/探索 另一个 对象")["event"], "help")
        self.assertNotEqual(self.session.handle("有")["event"], "learned")
        self.session.handle("/探索")
        change = self.session.handle("我的昵称是小麦")
        self.assertEqual(change["event"], "learned")
        self.assertNotIn("inquiry", change)
        self.assertNotEqual(self.session.handle("有")["event"], "learned")

    def test_a_deferred_goal_and_an_unexpected_result_are_visible_without_json(self):
        session = LearningSession(self.store, active=True, budget=1)
        session.handle(PAIR)
        reply = session.handle("有")
        self.assertEqual(reply["goal"]["result"]["reason"], "unmeasured")
        self.assertIn("次数已用完", display(reply))
        self.assertIn("复问", display(reply))
        self.assertIn("更不确定", display({"event": "learned", "message": "已记录。",
                                      "recheck": {"reduction_bits": -.25}}))

    def test_skipping_after_an_external_change_does_not_redirect_a_goal(self):
        self.session.handle(PAIR)
        LearningSession(self.store).handle("我观察到《海岸》没有舞蹈")
        skipped = self.session.handle("/跳过")
        self.assertNotIn("inquiry", skipped)
        self.assertNotEqual(self.session.handle("有")["event"], "learned")
        self.assertEqual(self.store.read().answer("《海岸》有音乐吗？")["reason"], "unmeasured")

    def test_enabling_in_chat_explains_local_routing_and_controls(self):
        plain = LearningSession(self.store, self.external)
        reply = plain.handle("/探索")
        self.assertIn("/GPT", display(reply))
        self.assertIn("/停止", display(reply))
        plain.handle("/停止")
        plain.handle("解释太阳系")
        self.external.assert_not_called()

    def test_skip_budget_and_pause_are_read_only(self):
        session = LearningSession(self.store, active=True, budget=2)
        first = session.start()["inquiry"]
        second = session.handle("不知道")["inquiry"]
        self.assertNotEqual(first["feature"], second["feature"])
        self.assertEqual(second["remaining"], 0)
        self.assertEqual(session.handle("/为什么")["inquiry"], second)
        self.assertEqual(session.handle("/跳过")["inquiry_stop"], "budget")
        self.assertNotIn("inquiry", session.handle(PAIR))
        self.assertEqual(session.handle("/探索")["inquiry"]["feature"], first["feature"])
        self.assertEqual(session.handle("/停止")["inquiry_stop"], "paused")
        self.assertNotIn("inquiry", session.handle(PAIR))
        self.assertNotEqual(session.handle("有")["event"], "learned")
        self.assertFalse(self.store.history.exists())
        self.assertEqual(self.initial, self.path.read_bytes())

    def test_non_answers_and_topic_switches_cannot_train_or_trigger_gpt(self):
        for answer in ("有？", "可能有", "/答 也许没有", "应该有吧", "是的，别保存", "/取消", "我的昵称是什么？",
                       "请帮我确认海岸有配音吗？", "/问 我喜欢什么？", "/退出"):
            with self.subTest(answer=answer):
                self.session.handle("/探索")
                self.assertNotEqual(self.session.handle(answer)["event"], "learned")
                self.assertEqual(self.path.read_bytes(), self.initial)
        self.external.assert_not_called()
        self.session.handle("/探索")
        self.assertEqual(self.session.handle("/GPT 2+2")["event"], "gpt")
        self.external.assert_called_once_with("2+2")
        self.assertNotEqual(self.session.handle("有")["event"], "learned")
        self.assertFalse(self.store.history.exists())

    def test_feedback_cannot_escape_session_or_change_another_clients_version(self):
        self.session.start()
        other = LearningSession(self.store, active=True)
        self.assertNotEqual(other.handle("没有")["event"], "learned")
        other.handle("我的昵称是夜风。")
        data = self.path.read_bytes(), self.store.journal.read_bytes()
        self.assertEqual(self.session.handle("有")["event"], "memory_error")
        self.assertEqual(data, (self.path.read_bytes(), self.store.journal.read_bytes()))
        self.assertNotEqual(self.session.handle("/答 有")["event"], "learned")
        self.session.handle("/探索")
        other.handle("/忘记 我们的经历")
        other.handle("/忘记 我的经历")
        self.assertNotIn("inquiry", self.session.handle("/为什么"))
        self.assertNotEqual(self.session.handle("没有")["event"], "learned")

    def test_conflict_requires_explicit_review_and_keeps_both_accounts(self):
        first = "我观察到《甲》有配音"
        second = "我观察到《甲》没有配音"
        issue = self.session.handle(second)["inquiry"]
        self.assertEqual(issue["kind"], "conflict")
        why = display(self.session.handle("/为什么"))
        self.assertIn(first.replace("有配音", "有联机、配音"), why)
        self.assertIn(second, why)
        before = self.path.read_bytes()
        for ambiguous in ("有", "/答 有", "/复核 不知道"):
            self.assertEqual(self.session.handle(ambiguous)["event"], "help")
            self.assertEqual(self.path.read_bytes(), before)
        result = self.session.handle("/复核 有")
        self.assertTrue(result["recheck"]["positive"])
        self.assertEqual(result["recheck"]["result"]["reason"], "observed")
        self.assertEqual(len(self.store.read().read(EVENTS)), 7)
        self.assertEqual(self.session.handle("/撤销")["event"], "undone")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotEqual(self.session.handle("有")["event"], "learned")
        self.assertEqual(self.store.read().answer(issue["question"])["reason"], "conflicting_observations")

    def test_three_distinct_days_trigger_a_check_not_an_assertion(self):
        path = self.path.with_name("days")
        auto = LearningSession(LiveWeights(path, "日志"), active=True)
        for d in (1, 1, 2):
            self.assertNotIn("inquiry", auto.handle(f"2026-11-0{d}我早上跑步了"))
        item = auto.handle("2026-11-03我早上跑步了")["inquiry"]
        self.assertEqual(item["kind"], "habit")
        self.assertEqual(len(item["basis"]["days"]), 3)
        self.assertEqual(auto.store.read().answer(item["question"])["kind"], "unknown")
        reply = auto.handle("不是")
        self.assertFalse(reply["recheck"]["positive"])
        self.assertFalse(reply["recheck"]["result"]["findings"][0]["positive"])
        self.assertNotIn("inquiry", auto.handle("/探索"))
        self.assertEqual(auto.handle("/撤销")["event"], "undone")
        self.assertEqual(auto.handle("/探索")["inquiry"]["kind"], "habit")
        self.assertTrue(auto.handle("是")["recheck"]["positive"])

    def test_failures_before_and_after_publication_are_distinguishable(self):
        self.session.start()
        with patch("brain.live_weights.learn", side_effect=ValueError("训练失败")):
            self.assertEqual(self.session.handle("没有")["event"], "memory_error")
        self.assertEqual(self.initial, self.path.read_bytes())
        prompt = self.session.handle("/探索")["inquiry"]
        with patch.object(self.store, "snapshot", side_effect=ValueError("重载异常")):
            reply = self.session.handle("有")
        self.assertEqual(reply["event"], "learned")
        self.assertEqual(reply["inquiry_stop"], "unavailable")
        self.assertNotIn("inquiry", reply)
        self.assertEqual(self.store.read().answer(prompt["question"])["reason"], "observed")
        self.assertNotEqual(self.session.handle("没有")["event"], "learned")

    def test_cli_rejects_ambiguous_flags_and_has_one_json_reply_per_line(self):
        for switches in (["--active"], ["--learn", "--budget", "1"], ["--learn", "--active", "--budget", "0"],
                         ["--learn", "--active", "--budget", "33"]):
            with self.assertRaises(ValueError):
                run(parser().parse_args(["--weights", str(self.path), "chat", "--offline", *switches]))
        with patch("sys.stdin", StringIO("/为什么\n不知道\n/退出\n")), redirect_stdout(StringIO()) as output:
            args = parser().parse_args(["--weights", str(self.path), "chat", "--learn", "--active", "--offline",
                                        "--budget", "1", "--jsonl"])
            self.assertEqual(run(args), 0)
        head, why, skip, end = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(head["inquiry"], why["inquiry"])
        self.assertFalse(head["gpt_enabled"])
        self.assertEqual(skip["inquiry_stop"], "budget")
        self.assertEqual(end["event"], "end")
        self.assertFalse(self.store.history.exists())
