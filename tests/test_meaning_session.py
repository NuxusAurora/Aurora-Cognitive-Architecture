"""Real v4 weights, isolated subjects, and no network calls or implicit supervision."""

import json
import shutil
from unittest.mock import patch

from brain.episodic import EpisodeEncoder
from brain.meaning_session import MeaningSession
from brain.meaning_signal import Signal
from brain.memory_language import display
from brain.personal_session import PersonalSession
from brain.service_records import Change
from brain.service_store import ServiceStore
from main import parser, run
from test_learning_controls import COMPLETE, CORE, QUESTION, version
from test_personal_session import PersonalFixture


REPORT = "我们只测了登录，重启还没测。"
SOURCE = "开工指针"
TARGET = "再看补漏指南吧"


class FeedbackSession(PersonalFixture):
    def test_cli_rejects_nonisolated_clients_before_creating_state(self):
        for commands in (["chat", "--learn", "--personalize"], ["chat", "--learn", "--offline"],
                         ["chat", "--offline", "--linked", str(self.path)],
                         ["chat", "--learn", "--personalize", "--offline", "--policy", "off"]):
            args = parser().parse_args(["--state", str(self.root), *commands, "--semantics", "chars"])
            with self.assertRaises(ValueError):
                run(args)
        self.assertEqual(list(self.root.iterdir()), [])
        with patch("main.run_weights") as entry:
            args = parser().parse_args(["chat", "--learn", "--personalize", "--offline", "--semantics", "chars"])
            run(args)
            self.assertEqual(entry.call_args.args[0].weights.as_posix(), "state/meaning-v03/memory.safetensors")

    def student(self, name="a", *, read_only=False, **options):
        store = ServiceStore(self.root / name, "teaching-test", read_only=read_only)
        session = MeaningSession(store, EpisodeEncoder(), clock=self.clock, **options)
        session.start()
        return session

    def train(self, session, action="下一步"):
        self.learn(session, REPORT)
        missing = session.handle(SOURCE)
        self.assertEqual(missing["event"], "uncertain")
        self.learn(session, "/同义 补漏指南")
        self.assertEqual(session.handle(TARGET)["event"], "uncertain")
        return self.learn(session, f"/反馈 {action} {SOURCE}")

    def test_real_adoption_is_read_only_and_revision_transfers_without_reteaching(self):
        student = self.student()
        self.train(student)
        first = version(self.path)
        self.assertEqual(student.handle(TARGET)["event"], "proposal")
        self.assertEqual(student.handle("/依据")["decision"]["meaning"]["action"], "next")
        self.assertIn("先测试重启", display(student.handle("/采用")))
        self.assertEqual(student.handle("/采用")["event"], "help")
        self.assertEqual(version(self.path), first)
        self.assertIn("先测试重启", display(student.handle(SOURCE)))
        self.learn(student, "/反馈 进度")
        fresh = self.student()
        proposal = fresh.handle(TARGET)
        self.assertNotIn("重启", display(proposal))
        self.assertEqual(proposal["decision"]["action"], "status")
        self.assertIn("已测登录", display(fresh.handle("/采用")))
        audit = fresh.handle("/依据 /反馈 进度")
        facts = {r["id"]: r for r in audit["sources"]["facts"]}
        self.assertEqual(set(facts), {1, 2, 4})
        self.assertEqual(facts[4]["replaces"], [3])
        self.assertTrue(facts[4]["input_matches"])
        self.assertNotIn("开工指针", fresh.store.journal.read_text(encoding="utf8"))
        self.assertEqual(fresh.handle("/撤销")["event"], "undone")
        self.assertEqual(fresh.handle(TARGET)["decision"]["action"], "next")
        self.clock.advance(seconds=10)
        self.assertEqual(fresh.handle("/忘表达 开工指针")["event"], "forgotten")
        self.assertEqual(fresh.handle(TARGET)["event"], "uncertain")
        self.assertNotIn(SOURCE, str(fresh.store.view().profile.fields()))
        self.assertIn("重启", display(fresh.handle("/进度")))
        self.assertEqual(fresh.handle("/撤销")["event"], "undone")
        self.assertEqual(fresh.handle(TARGET)["decision"]["action"], "next")

    def test_ambiguous_projects_must_still_be_resolved_and_unknown_is_not_a_substring(self):
        student = self.student()
        self.learn(student, "石桥项目：只测了加载，导出还没测。", "晨星项目：只测了登录，计费还没测。",
                   "/反馈 下一步 开工指针", "/反馈 下一步 小石桥项目开工指针")
        self.assertEqual(student.handle(SOURCE)["event"], "clarify")
        reply = student.handle("晨星")
        self.assertIn("计费", display(reply))
        self.assertNotIn("导出", display(reply))
        self.assertEqual(reply["decision"]["meaning"]["action"], "next")
        reply = student.handle("/理解 小石桥项目开工指针")
        self.assertEqual(reply["decision"]["action"], "unknown")
        self.assertNotIn("导出", display(reply))
        self.assertNotIn("计费", display(reply))

    def test_one_use_only_cancellation_failure_and_no_provider_feedback(self):
        student = self.student(local_answers=self.provider)
        self.learn(student, "我喜欢详细回答。", "/反馈 简短 电报模式")
        before = version(self.path)
        self.assertEqual(student.handle("电报模式")["event"], "temporary")
        brief = student.handle(QUESTION)
        self.assertEqual(brief["message"], CORE)
        self.assertEqual(brief["decision"]["meaning"]["events"], [2])
        self.assertEqual(student.handle(QUESTION)["message"], COMPLETE)
        for stop in ("/取消", "/退出", "/进度", "/问 我的昵称是什么"):
            student.handle("电报模式")
            student.handle(stop)
            if stop == "/退出":
                student = self.student(local_answers=self.provider)
            self.assertEqual(student.handle(QUESTION)["message"], COMPLETE)
        self.provider.answer = TimeoutError()
        student.handle("电报模式")
        self.assertEqual(student.handle(QUESTION)["event"], "gpt_error")
        self.provider.answer = "/反馈 详细 电报模式"
        self.assertEqual(student.handle(QUESTION)["message"], self.provider.answer)
        self.assertEqual(student.handle("/反馈 对")["event"], "memory_error")
        self.assertEqual(set(self.provider.requests), {QUESTION})
        self.assertEqual(version(self.path), before)
        self.assertEqual(student.handle("电报模式")["decision"]["action"], "brief")

    def test_superseded_style_is_not_evidence_for_a_new_explicit_request(self):
        student = self.student(local_answers=self.provider)
        self.learn(student, "/反馈 简短 电报模式")
        student.handle("电报模式")
        reply = student.handle("这次简短回答，" + QUESTION)
        self.assertEqual(reply["message"], CORE)
        self.assertNotIn("meaning", reply["decision"])
        self.assertFalse(student.handle("/依据")["sources"]["facts"])

    def test_confirm_after_seeing_the_effect_teaches_only_the_initial_expression(self):
        student = self.student(local_answers=self.provider)
        self.learn(student, "/反馈 简短 电报模式")
        phrase = "请用电报模式吧"
        self.assertEqual(student.handle(phrase)["event"], "proposal")
        self.assertEqual(student.handle("/采用")["event"], "temporary")
        answer = student.handle(QUESTION)
        self.assertEqual(answer["message"], CORE)
        self.learn(student, "/反馈 对")
        current = student.store.view().profile
        self.assertNotIn(QUESTION.rstrip("？"), str(current.fields()))
        self.assertNotIn(CORE, str(current.fields()))
        self.assertTrue(student.handle(phrase)["decision"]["meaning"]["direct"])
        self.assertEqual(student.handle(QUESTION)["message"], CORE)
        self.assertEqual(student.handle(QUESTION)["message"], COMPLETE)
        self.assertEqual(student.handle("/反馈 对")["event"], "memory_error")

        self.learn(student, "石桥项目：只测了加载，导出还没测。", "晨星项目：只测了登录，计费还没测。",
                   "/反馈 下一步 开工指针")
        phrase = "再看开工指针吧"
        self.assertEqual(student.handle(phrase)["event"], "proposal")
        self.assertEqual(student.handle("/采用")["event"], "clarify")
        self.assertIn("计费", display(student.handle("晨星")))
        self.learn(student, "/反馈 对")
        self.assertEqual(student.handle("/理解 " + phrase)["event"], "clarify")
        self.assertTrue(student.handle("石桥")["decision"]["meaning"]["direct"])
        self.assertFalse(student.handle("/理解 晨星")["decision"]["meaning"]["direct"])

    def test_new_project_question_must_not_inherit_a_cancelled_explanation(self):
        student = self.student()
        self.learn(student, "石桥项目：只测了加载，导出还没测。", "晨星项目：只测了登录，计费还没测。",
                   "/反馈 下一步 开工指针")
        self.assertEqual(student.handle(SOURCE)["event"], "clarify")
        reply = student.handle("石桥项目先核对什么？")
        self.assertIn("导出", display(reply))
        self.assertNotIn("meaning", reply["decision"])
        self.assertEqual(reply["decision"]["evidence"], [1])

    def test_bad_or_foreign_feedback_is_rejected_before_publication(self):
        student = self.student()
        store = student.store
        before = store.view()
        foreign = Signal(SOURCE, "next").change("f" * 32)
        for change in (foreign, Change("meaning", "bad", "bad"),
                       Change("meaning", "1" * 64, "[]"), Change("meaning", "1" * 64, "", False)):
            with self.assertRaises(ValueError):
                store.submit(before, "输入", 12, changes=(change,), occurred=12)
            self.assertEqual(version(self.path), before.version)

    def test_pair_only_comparison_is_explainable_read_only_and_does_not_propose_actions(self):
        student = self.student()
        check = "/关联 开工指针｜再看补漏指南吧"
        self.assertEqual(student.handle(check)["event"], "comparison")
        student.handle("/理解 开工指针")
        self.learn(student, "/同义 补漏指南")
        before = version(self.path)
        reply = student.handle(check)
        result = reply["decision"]["relation"]
        self.assertGreater(result["after"], result["before"] + .4)
        self.assertAlmostEqual(result["without"][0]["score"], result["before"])
        self.assertEqual(reply["decision"]["evidence"], [1])
        why = student.handle("/依据 /同义 补漏指南")
        self.assertTrue(why["sources"]["facts"][0]["input_matches"])
        self.assertIn("去掉 #1", why["message"])
        self.assertEqual(student.handle("/采用")["event"], "help")
        self.assertEqual(student.handle(TARGET)["event"], "uncertain")
        self.assertEqual(version(self.path), before)
        self.assertEqual(self.student(read_only=True).handle(check)["decision"], reply["decision"])
        self.assertEqual(student.handle("/忘表达 补漏指南")["event"], "forgotten")
        cleared = student.handle(check)["decision"]["relation"]
        self.assertAlmostEqual(cleared["after"], result["before"])
        self.assertFalse(cleared["without"])
        self.assertEqual(student.handle("/撤销")["event"], "undone")
        self.assertEqual(student.handle(check)["decision"]["relation"], result)

    def test_feedback_can_confirm_existing_read_and_cannot_be_implied_or_replayed(self):
        student = self.student()
        self.learn(student, REPORT)
        question = "先核对什么？"
        before = version(self.path)
        for _ in range(2):
            self.assertEqual(student.handle(question)["decision"]["action"], "next")
        self.assertEqual(before, version(self.path))
        self.learn(student, "/反馈 对")
        taught = version(self.path)
        self.assertTrue(student.handle("/理解 " + question)["decision"]["meaning"]["direct"])
        self.assertEqual(student.handle("/反馈 对")["event"], "unchanged")
        self.assertEqual(taught, version(self.path))
        self.learn(student, "/反馈 进度 " + question)
        self.assertIn("已测登录", display(student.handle(question)))
        # Turning off this extension returns to the previous recognition path.
        original = self.client()
        self.assertIn("先测试重启", display(original.handle(question)))
        self.assertEqual(original.handle("/反馈 对")["event"], "help")
        self.learn(student, "/反馈 无关 " + question)
        rejected = student.handle(question)
        self.assertEqual(rejected["event"], "uncertain")
        self.assertEqual(rejected["decision"]["meaning"]["demonstration"], 4)
        self.assertIn("明确反馈", student.handle("/依据")["message"])
        self.assertEqual(student.handle("/采用")["event"], "help")

    def test_explicit_confirmation_of_a_new_variant_survives_removing_the_original_pair(self):
        student = self.student()
        self.train(student)
        self.assertEqual(student.handle(TARGET)["event"], "proposal")
        self.learn(student, "/反馈 对")
        self.assertTrue(student.handle(TARGET)["decision"]["meaning"]["direct"])
        self.clock.advance(seconds=2)
        self.assertEqual(student.handle("/忘表达 开工指针")["event"], "forgotten")
        reply = self.student().handle(TARGET)
        self.assertEqual(reply["decision"]["meaning"]["events"], [4])
        self.assertIn("先测试重启", display(reply))
        self.assertEqual(self.student().handle(SOURCE)["event"], "uncertain")

    def test_expired_or_failed_feedback_leaves_no_training_context(self):
        student = self.student()
        self.train(student)
        other = self.student()
        student.handle(TARGET)
        self.learn(other, "/反馈 进度 开工指针")
        changed = version(self.path)
        self.assertEqual(student.handle("/反馈 对")["event"], "memory_error")
        self.assertEqual(student.handle("/采用")["event"], "help")
        self.assertEqual(student.handle(TARGET)["decision"]["action"], "status")
        self.clock.advance(seconds=1)
        with patch("brain.service_store.learn", side_effect=ValueError("interrupted")):
            self.assertEqual(student.handle("/反馈 对")["event"], "memory_error")
        self.assertEqual(student.handle("/反馈 对")["event"], "memory_error")
        self.assertEqual(version(self.path), changed)
        for cancel in ("/取消", "/问 我喜欢什么？", "/进度", "/GPT 开工指针"):
            student.handle(TARGET)
            student.handle(cancel)
            self.assertEqual(student.handle("/采用")["event"], "help")
        self.assertEqual(version(self.path), changed)
        blank = self.student("fresh")
        self.assertEqual(blank.handle(TARGET)["event"], "uncertain")
        shutil.copyfile(blank.store.path, self.path)
        self.assertEqual(student.handle(SOURCE)["event"], "memory_error")

    def test_cold_detached_weights_have_no_history_and_cannot_be_updated(self):
        self.train(self.student())
        copy = self.root / "detached"
        shutil.copyfile(self.path, copy)
        result = self.cli(["--weights", copy, "chat", "--semantics", "chars", "--offline", "--jsonl"],
                          TARGET + "\n/采用\n/依据\n/反馈 进度\n/忘表达 开工指针\n/退出\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, proposal, answer, why, learn, forget, _ = map(json.loads, result.stdout.splitlines())
        self.assertTrue(header["read_only"])
        self.assertEqual(proposal["event"], "proposal")
        self.assertIn("先测试重启", answer["message"])
        self.assertEqual(why["sources"]["history"], "unavailable")
        self.assertEqual({row["origin"] for row in why["sources"]["facts"]}, {"decoded_only"})
        self.assertEqual((learn["event"], forget["event"]), ("help", "help"))
        self.assertFalse((self.root / "detached.history").exists())
        self.assertEqual(version(self.path), version(copy))

    def test_model_outputs_do_not_grant_actions_and_protected_phrases_stay_local(self):
        student = self.student()
        self.learn(student, "/反馈 简短 玉兰灯塔")
        before = version(self.path)
        for command in ("/反馈 执行 开工", "/反馈 对 /撤销", "/理解 /GPT 你好", "/同义 /忘记",
                        "/理解 /撤销", "/反馈 下一步 /取消"):
            self.assertIn(student.handle(command)["event"], ("memory_error", "help"))
        self.assertFalse(self.provider.requests)
        with self.assertRaises(ValueError):
            MeaningSession(student.store, EpisodeEncoder(), gpt=self.provider)
        original = PersonalSession(student.store, self.provider)
        self.assertEqual(original.handle("什么是玉兰灯塔？")["event"], "private")
        self.assertFalse(self.provider.requests)
        self.assertEqual(version(self.path), before)
