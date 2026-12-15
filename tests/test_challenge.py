"""Exercise the opt-in falsification loop through the real handoff to portable weights."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from brain.content import ContentReader
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.weights import load_weights
from main import parser, run


QUESTION = "《新》有产卵吗？"
PAIR = "《新》有产卵、游泳吗？"
CUES = "我喜欢苹果。" + "。".join(f"我观察到《{n}》有哺乳。我观察到《{n}》没有产卵" for n in "甲乙丙")
SCENE = CUES + "。我观察到《新》有哺乳、游泳、产卵"


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            store = LiveWeights(Path(root) / "seed", "初学")
            session = LearningSession(store)
            if session.handle(SCENE)["event"] != "learned":
                raise AssertionError("训练场景失败")
            cls.initial = store.path.read_bytes()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.safetensors"
        self.path.write_bytes(self.initial)
        self.store = LiveWeights(self.path, "本人")
        self.gpt = Mock(side_effect=AssertionError("implicit external request"))
        self.session = LearningSession(self.store, gpt=self.gpt)

    def test_voluntary_and_spontaneous_review_have_the_same_live_question(self):
        self.assertNotIn("inquiry", self.session.start())
        prompt = self.session.handle("/证伪")["inquiry"]
        self.assertEqual((prompt["kind"], prompt["question"]), ("challenge", QUESTION))
        self.assertIn("/复核", prompt["prompt"])
        head = LearningSession(self.store, challenge=True).start()
        self.assertEqual(prompt, head["inquiry"])
        self.assertTrue(head["challenge"])
        why = self.session.handle("/为什么")
        for word in ("哺乳", "产卵", "3", "没有", "例外"):
            self.assertIn(word, display(why))
        self.assertEqual(why["inquiry"], prompt)
        for word in ("有", "没有", "/答 没有", "/复核 可能没有"):
            self.assertEqual(self.session.handle(word)["event"], "help")
            self.assertEqual(self.path.read_bytes(), self.initial)
        self.assertFalse(self.store.history.exists())
        self.gpt.assert_not_called()

    def test_a_false_record_can_be_corrected_and_retraced_then_undone(self):
        before = self.session.handle("/证伪 " + PAIR)
        self.assertEqual(before["inquiry"]["question"], QUESTION)
        result = self.session.handle("/复核 没有")
        self.assertEqual(result["event"], "learned")
        self.assertEqual(result["recheck"]["verdict"], "refuted")
        self.assertEqual(result["recheck"]["rule_result"], "consistent")
        self.assertEqual(result["recheck"]["action"], "corrected")
        self.assertEqual(result["goal"]["result"]["reason"], "checked_absent")
        self.assertIn("更正", display(result))
        model = self.store.read()
        self.assertEqual(model.answer("《新》有游泳、哺乳吗？")["reason"], "observed")
        self.assertEqual(model.read(("用户", "喜欢")), [("苹果", True)])
        report = explain(self.path, QUESTION, verify_input="/复核 没有")
        self.assertEqual(report["sources"]["facts"][0]["origin"], "local_record")
        self.assertTrue(report["sources"]["facts"][0]["input_matches"])
        self.assertIn("游泳", report["sources"]["excluded"][0]["value"])
        self.assertNotIn("产卵", self.store.journal.read_text(encoding="utf8"))
        detached = self.path.with_name("detached")
        detached.write_bytes(self.path.read_bytes())
        self.assertEqual(load_weights(detached).answer(QUESTION)["reason"], "checked_absent")
        self.assertEqual(explain(detached, QUESTION)["sources"]["history"], "unavailable")
        self.assertEqual(self.session.handle("/撤销")["event"], "undone")
        self.assertEqual(self.path.read_bytes(), self.initial)
        self.assertEqual(self.store.read().answer(PAIR)["reason"], "observed")
        self.assertEqual(self.session.handle("/证伪 " + PAIR)["inquiry"], before["inquiry"])

    def test_real_exception_refutes_a_rule_and_stays_reviewed_after_restart(self):
        self.session.handle("/证伪")
        reply = self.session.handle("/复核 有")
        self.assertEqual(reply["recheck"]["verdict"], "not_refuted")
        self.assertEqual(reply["recheck"]["rule_result"], "counterexample")
        self.assertEqual(reply["recheck"]["action"], "confirmed")
        self.assertIn("例外", display(reply))
        self.assertEqual(self.store.read().answer(QUESTION)["reason"], "observed")
        new = LearningSession(self.store)
        self.assertNotIn("inquiry", new.handle("/证伪 " + QUESTION))
        self.assertEqual(new.handle("我观察到《新》没有产卵")["event"], "learned")
        self.assertEqual(self.store.read().answer(QUESTION)["reason"], "conflicting_observations")
        self.assertEqual(new.handle("/探索 《新》")["inquiry"]["kind"], "conflict")
        self.assertFalse(new.handle("/复核 没有")["recheck"]["positive"])

    def test_testing_a_rule_never_teaches_the_prediction(self):
        session = LearningSession(LiveWeights(self.path.with_name("blank"), "本人"), challenge=True)
        self.assertNotIn("inquiry", session.start())
        prompt = session.handle(CUES + "。我观察到《新》有哺乳")["inquiry"]
        self.assertEqual(prompt["kind"], "counterexample")
        self.assertIn("假设", prompt["prompt"])
        self.assertEqual(prompt["question"], QUESTION)
        self.assertIn("推翻", display(session.handle("/为什么")))
        self.assertEqual(session.store.read().answer(QUESTION)["reason"], "unmeasured")
        reply = session.handle("/复核 有")
        self.assertEqual(reply["recheck"]["verdict"], "refuted")
        self.assertEqual(reply["recheck"]["action"], "measured")
        self.assertIn("反例", display(reply))
        again = session.handle("我观察到《再来》有哺乳")
        self.assertNotIn("inquiry", again)
        self.assertEqual(session.store.read().answer("《再来》有产卵吗？")["reason"], "unmeasured")

    def test_pause_skip_refocus_replacement_and_exit_release_the_old_binding(self):
        for line in ("/跳过", "不确定", "/停止", "/退出", "/证伪 ???", "/探索", "/问 我喜欢什么？"):
            session = LearningSession(self.store, self.gpt, challenge=True, budget=1)
            self.assertIn("inquiry", session.start())
            session.handle(line)
            self.assertNotEqual(session.handle("/复核 没有")["event"], "learned")
        self.assertEqual(self.path.read_bytes(), self.initial)
        self.assertFalse(self.store.history.exists())
        session = LearningSession(self.store, challenge=True)
        session.start()
        other = session.handle("我观察到《外》有分屏")
        self.assertNotIn("recheck", other)
        self.assertEqual(self.store.read().answer(QUESTION)["reason"], "observed")

    def test_an_unpunctuated_attribute_question_is_not_a_bare_title(self):
        request = "新既产卵又游泳吗"
        self.assertEqual(self.session.handle("/证伪 " + request)["inquiry"]["question"], QUESTION)
        reply = self.session.handle("/复核 没有")
        self.assertEqual(reply["goal"]["question"], request)
        self.assertEqual(reply["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(self.session.handle(f"/证伪 《{request}》")["inquiry_stop"], "unknown_title")

    def test_an_incorrect_combined_readout_prevents_publication_even_if_the_cell_is_correct(self):
        self.session.handle("/证伪 " + PAIR)
        original = ContentReader.answer

        def change(model, text, **kwargs):
            result = original(model, text, **kwargs)
            if text == PAIR:
                result["findings"][0]["value"] = "别的对象"
            return result

        with patch.object(ContentReader, "answer", change):
            self.assertEqual(self.session.handle("/复核 没有")["event"], "memory_error")
        self.assertFalse(self.store.journal.exists())
        self.assertEqual(self.path.read_bytes(), self.initial)

    def test_version_and_reloaded_sign_are_checked_before_publication(self):
        self.session.handle("/证伪")
        with patch("brain.content.ContentReader.answer", return_value={"kind": "unknown", "reason": "unmeasured",
                                                                      "findings": []}):
            self.assertEqual(self.session.handle("/复核 没有")["event"], "memory_error")
        self.assertFalse(self.store.journal.exists())
        self.assertEqual(self.path.read_bytes(), self.initial)
        self.session.handle("/证伪")
        LearningSession(self.store).handle("我的昵称是阿云")
        snapshot = self.path.read_bytes(), self.store.journal.read_bytes()
        self.assertEqual(self.session.handle("/复核 没有")["event"], "memory_error")
        self.assertEqual(snapshot, (self.path.read_bytes(), self.store.journal.read_bytes()))
        self.assertEqual(self.session.handle("/复核 没有")["event"], "help")

    def test_cli_is_opt_in_bounded_and_local(self):
        args = ["--weights", str(self.path), "chat", "--offline", "--challenge"]
        for more in ([], ["--learn", "--budget", "0"], ["--learn", "--budget", "33"]):
            with self.assertRaises(ValueError):
                run(parser().parse_args(args + more))
        with patch("sys.stdin", StringIO("/为什么\n不知道\n/退出\n")), redirect_stdout(StringIO()) as stream:
            self.assertEqual(run(parser().parse_args(args + ["--learn", "--jsonl", "--budget", "1"])), 0)
        head, why, skip, end = map(json.loads, stream.getvalue().splitlines())
        self.assertTrue(head["challenge"])
        self.assertFalse(head["gpt_enabled"])
        self.assertEqual(head["inquiry"], why["inquiry"])
        self.assertEqual(skip["inquiry_stop"], "budget")
        self.assertEqual(end["event"], "end")
        self.assertFalse(self.store.history.exists())
