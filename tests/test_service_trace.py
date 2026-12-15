"""Trace through normal public presentation and a local refusal, without the network."""
import json
import shutil
from unittest.mock import patch

from brain.personal_session import PersonalSession
from brain.service_store import ServiceStore
from brain.service_trace import read_service, trace_service
from experiments.service_interpretability import run
from test_learning_controls import COMPLETE, QUESTION, version
from test_personal_session import PersonalFixture


class ServiceTrace(PersonalFixture):
    def test_actual_intervention_and_restore(self):
        result = run(self.root)
        self.assertEqual(result["format"], "aca-content-v4")
        self.assertEqual(result["group"]["event"], "unreliable")
        self.assertTrue(result["group"]["restored"])

    def test_probe_and_ask_are_read_only(self):
        session = self.client()
        self.learn(session, "我喜欢详细回答。", "我喜欢简短回答。", "我们只测了同步，退出还没测。")
        before = version(self.path)
        with patch("brain.service_store.ServiceStore.submit", side_effect=AssertionError), \
             patch("brain.service_store.ServiceStore.restore", side_effect=AssertionError):
            self.assertEqual(read_service(self.path, "我喜欢什么？")["findings"][0]["value"], "简短回答")
            self.assertIn("退出", read_service(self.path, "先核对什么？")["message"])
            for text in ("/撤销", "我喜欢详细回答", "/记住 我的昵称是测试", "/GPT x", "/确认偏好 详细"):
                self.assertEqual(read_service(self.path, text)["kind"], "unknown")
            report = trace_service(self.path, QUESTION, COMPLETE)
            self.assertEqual(report["answer"]["decision"]["action"], "brief")
            with self.assertRaises(ValueError):
                trace_service(self.path, QUESTION, COMPLETE, position=8193)
        self.assertEqual(version(self.path), before)

    def test_isolated_offline_answer_provider(self):
        session = self.client(provider=None, local_answers=self.provider)
        self.learn(session, "我喜欢简短回答。")
        result = session.handle(QUESTION)
        self.assertEqual(result["event"], "language")
        self.assertEqual(result["provider"], "local")
        self.assertEqual(session.handle("/GPT question")["event"], "help")
        self.assertNotEqual(session.handle("请结合我的经历解释递归？")["event"], "language")
        self.assertEqual(self.provider.requests, [QUESTION])

    def test_portable_chat_cannot_write_or_invent_a_history_and_uses_the_same_privacy_rules(self):
        session = self.client()
        self.learn(session, "我喜欢简短回答。", "冬青项目：我们只测了同步，退出还没测。")
        detached = self.root / "portable"
        shutil.copyfile(self.path, detached)
        reader = PersonalSession(ServiceStore(detached, "read-only", read_only=True), self.provider)
        self.assertTrue(reader.start()["read_only"])
        before = version(detached)
        self.assertEqual(reader.handle(QUESTION)["decision"]["action"], "brief")
        self.assertEqual(reader.handle("/依据")["sources"]["facts"][0]["origin"], "decoded_only")
        self.assertNotEqual(reader.handle("什么是冬青？")["event"], "gpt")
        self.assertEqual(self.provider.requests, [QUESTION])
        talk = self.cli(["--weights", detached, "chat", "--offline", "--jsonl"],
                        "我喜欢什么？\n先核对什么？\n/依据\n我喜欢详细回答。\n/忘记 我的昵称\n/撤销\n/退出\n")
        self.assertEqual(talk.returncode, 0, talk.stderr)
        header, recall, advice, evidence, *others = map(json.loads, talk.stdout.splitlines())
        self.assertTrue(header["read_only"])
        self.assertFalse(header["learning"])
        self.assertEqual(recall["result"]["findings"][0]["value"], "简短回答")
        self.assertIn("退出", advice["message"])
        self.assertEqual(evidence["sources"]["history"], "unavailable")
        self.assertEqual([r["event"] for r in others], ["help", "help", "help", "end"])
        self.assertEqual(before, version(detached))
        self.assertFalse(detached.with_name("portable.history").exists())
