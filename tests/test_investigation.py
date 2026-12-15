"""A local reviewed source can only answer a question already chosen by the learner."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from brain.content import ContentReader
from brain.encounters import EVENTS
from brain.experience_training import learn_experiences
from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.weights import load_weights
from test_content import cli


def scene():
    rows = {"甲": "SGUP", "乙": "SGU", "丙": "SQ", "丁": "S"}
    lines = []
    for name, observed in rows.items():
        lines.extend([f"我观察到《{name}》有{'、'.join(observed)}",
                      f"我观察到《{name}》没有{'、'.join(sorted(set('SGUPQ') - set(observed)))}"])
    return "。".join(lines + ["我观察到《新》有S"])


def learn(path, text):
    reply = LearningSession(LiveWeights(path, "人工")).handle(text)
    if reply["event"] != "learned":
        raise AssertionError(reply)
    return path


class InvestigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            cls.start = learn(Path(root) / "initial", scene()).read_bytes()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "learner" / "memory.safetensors"
        self.path.parent.mkdir()
        self.path.write_bytes(self.start)
        self.ref = Path(tmp.name) / "reviewed" / "memory"
        self.store = LiveWeights(self.path, "复查")
        self.args = ("--weights", self.path, "explore", "--target", "新", "--budget", 2)
        self.review = ("--reviewed", self.ref, "--source", "观察簿")

    def test_dry_plan_is_the_live_question_and_creates_no_files(self):
        plan = cli("--state", self.path.parent, "explore")
        self.assertEqual(plan["stop"], "preview")
        self.assertEqual(plan["acquired"], 0)
        self.assertEqual(len(plan["steps"]), 1)
        live = LearningSession(self.store, active=True).start()["inquiry"]
        self.assertEqual(plan["steps"][0]["question"], live["question"])
        self.assertEqual(plan["steps"][0]["basis"], live["basis"])
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.start)
        empty = self.path.parent / "missing"
        self.assertEqual(cli("--state", empty, "explore")["stop"], "no_candidate")
        self.assertFalse(empty.exists())

    def test_exact_queries_adapt_across_branches_then_publish_one_reversible_update(self):
        learn(self.ref, "我观察到《新》有G、P、私有字段。我观察到《新》没有Q。我的昵称是蜜蜂")
        raw = self.ref.read_bytes()
        other = learn(self.ref.with_name("other"), "我观察到《新》没有G、Q。我观察到《新》有P、私有字段")
        answers = []
        original = ContentReader.answer
        def record(model, text, **kwargs):
            if model.read(("用户", "昵称")):
                answers.append(text)
            return original(model, text, **kwargs)
        with patch.object(ContentReader, "answer", record):
            result = cli(*self.args, *self.review)
        self.assertEqual(result["acquired"], 2)
        self.assertEqual(result["stop"], "budget")
        self.assertEqual([s["feature"] for s in result["steps"]], ["G", "P"])
        self.assertEqual(answers, ["《新》有G吗？", "《新》有P吗？"])
        self.assertTrue(all(s["outcome"] == s["recheck"] == "observed" for s in result["steps"]))
        self.assertEqual(self.ref.read_bytes(), raw)
        journal = self.store.journal.read_text(encoding="utf8")
        self.assertEqual(len(journal.splitlines()), 1)
        self.assertNotIn("私有字段", journal + str(result))
        self.assertNotIn("蜜蜂", journal + str(result))
        model = self.store.read()
        self.assertFalse(model.read(("用户", "昵称")))
        for f in ("Q", "U", "私有字段"):
            self.assertEqual(model.answer(f"《新》有{f}吗？")["reason"], "unmeasured")
        facts = explain(self.path, "《新》有P、G吗？")["sources"]["facts"]
        self.assertEqual(len(facts), 2)
        for item in facts:
            self.assertEqual(item["revision"]["source"], "观察簿")
            self.assertEqual(item["revision"]["reference_sha256"], sha256(raw).hexdigest())
            self.assertNotIn("input_matches", item)
        self.store.undo()
        self.assertEqual(self.path.read_bytes(), self.start)
        opposite = cli(*self.args, "--reviewed", other, "--source", "乙簿")
        self.assertEqual([s["feature"] for s in opposite["steps"]], ["G", "Q"])
        self.assertTrue(all(s["outcome"] == s["recheck"] == "checked_absent" for s in opposite["steps"]))
        self.assertEqual(result["steps"][0]["basis"], opposite["steps"][0]["basis"])

    def test_unknown_conflicting_or_irrelevant_answers_never_become_negatives(self):
        learn(self.ref, "我观察到《新》有S、G。我观察到《新》没有G。我观察到《其他》有P。")
        result = cli(*self.args, *self.review)
        self.assertEqual(result["acquired"], 0)
        self.assertEqual([s["outcome"] for s in result["steps"]], ["conflicting_observations", "unmeasured"])
        self.assertEqual(len({s["feature"] for s in result["steps"]}), 2)
        self.assertEqual(self.path.read_bytes(), self.start)
        self.assertFalse(self.store.history.exists())

    def test_a_reference_is_not_retold_as_a_personal_observation_even_after_detaching(self):
        learn(self.ref, "我观察到《新》有G。我观察到《新》没有P")
        cli(*self.args, *self.review)
        copy = self.path.with_name("detached")
        copy.write_bytes(self.path.read_bytes())
        text = [line for line, positive in load_weights(copy).read(EVENTS) if positive]
        self.assertEqual(text[-2:], ["参考记录显示《新》有G", "参考记录显示《新》没有P"])
        note = explain(copy, "《新》有G吗？")["sources"]
        self.assertEqual(note["history"], "unavailable")
        self.assertEqual(note["facts"][0]["value"], text[-2])
        session = LearningSession(LiveWeights(copy, "本机"))
        self.assertNotEqual(session.handle("参考记录显示《新》有Z")["event"], "learned")
        self.assertEqual(session.handle("/忘记 " + text[-2])["event"], "forgotten")
        self.assertEqual(session.store.read().answer("《新》有G吗？")["reason"], "unmeasured")
        self.assertEqual(session.store.read().answer("《新》有P吗？")["reason"], "checked_absent")
        self.assertEqual(session.handle("/撤销")["event"], "undone")
        self.assertEqual(copy.read_bytes(), self.path.read_bytes())

    def test_a_goal_checks_only_live_gaps_then_rechecks_the_whole_question(self):
        learn(self.ref, "我观察到《新》有V、W、Z。我观察到《新》没有X")
        goal = ("--weights", self.path, "explore", "--question", "《新》有S、V、W吗？")
        preview = cli(*goal)
        self.assertEqual([s["feature"] for s in preview["steps"]], ["V"])
        self.assertEqual(preview["goal"]["before"], "unmeasured")
        self.assertEqual(self.path.read_bytes(), self.start)
        one = cli(*goal, *self.review, "--budget", 1)
        self.assertEqual(one["stop"], "budget")
        self.assertEqual(one["goal"]["result"]["reason"], "unmeasured")
        two = cli(*goal, *self.review, "--budget", 1)
        self.assertEqual([s["feature"] for s in two["steps"]], ["W"])
        self.assertEqual(two["stop"], "settled")
        self.assertEqual(two["goal"]["result"]["reason"], "observed")
        with patch("brain.investigation._load_reference", side_effect=AssertionError):
            self.assertEqual(cli(*goal, *self.review)["steps"], [])
        no = cli(*goal[:-1], "《新》有X、Z吗？", *self.review)
        self.assertEqual([s["feature"] for s in no["steps"]], ["X"])
        self.assertEqual(no["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(self.store.read().answer("《新》有Z吗？")["reason"], "unmeasured")

    def test_goal_does_not_promote_an_unknown_or_a_local_dispute_to_a_fact(self):
        learn(self.ref, "我观察到《新》有V。我观察到《外》有V")
        args = ("--weights", self.path, "explore", *self.review, "--question")
        for invalid in ("我喜欢什么？", "《新》有哪些特征？", "我观察到《新》有V", ""):
            with self.assertRaises(ValueError):
                cli(*args, invalid)
        self.assertEqual(cli(*args, "《外》有V吗？")["stop"], "unknown_title")
        miss = cli(*args, "《新》有W吗？")
        self.assertEqual(miss["stop"], "deferred")
        self.assertEqual(miss["goal"]["result"]["reason"], "unmeasured")
        self.assertEqual(self.path.read_bytes(), self.start)
        learn(self.path, "我观察到《新》没有S")
        dispute = cli(*args, "《新》有V、S吗？")
        self.assertEqual(dispute["stop"], "requires_person")
        self.assertEqual(dispute["acquired"], 0)
        self.assertNotIn("reference_sha256", dispute)
        self.assertEqual(dispute["steps"][0]["kind"], "conflict")
        self.assertEqual(dispute["goal"]["result"]["reason"], "conflicting_observations")

    def test_accepts_verified_detail_network_but_does_not_auto_review_local_conflicts(self):
        learn(self.ref, "我观察到《新》有G、P")
        dual = self.ref.with_name("details")
        learn_experiences(self.ref, dual, evidence=True, details=True, corroborate=True)
        self.assertEqual(cli(*self.args, "--reviewed", dual, "--source", "读出")["acquired"], 2)
        learn(self.path, "我观察到《新》没有G")
        before = self.path.read_bytes()
        dispute = cli(*self.args, *self.review)
        self.assertEqual(dispute["stop"], "requires_person")
        self.assertEqual(dispute["acquired"], 0)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.store.read().answer("《新》有G吗？")["reason"], "conflicting_observations")

    def test_rejects_self_reference_missing_source_and_invalid_budget(self):
        learn(self.ref, "我观察到《新》有G")
        for options in [("--reviewed", self.path, "--source", "self"), ("--reviewed", self.ref),
                        ("--source", "未给参考"), ("--budget", "0"), ("--budget", "33"),
                        ("--target", ""), ("--target", "《新》有G吗？")]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                cli(*self.args, *options)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_failure_on_second_reference_query_cannot_leave_a_first_edit(self):
        learn(self.ref, "我观察到《新》有G、P。我的昵称是参考")
        original = ContentReader.answer
        def fail(model, text, **kwargs):
            if text == "《新》有P吗？" and model.read(("用户", "昵称")):
                raise ValueError("断开")
            return original(model, text, **kwargs)
        with patch.object(ContentReader, "answer", fail), self.assertRaisesRegex(ValueError, "断开"):
            cli(*self.args, *self.review)
        self.assertEqual(self.path.read_bytes(), self.start)
        self.assertFalse(self.store.history.exists())

    def test_changed_reference_or_learner_does_not_publish_stale_results(self):
        learn(self.ref, "我观察到《新》有G、P。我的昵称是参考")
        approved = self.ref.read_bytes()
        original = ContentReader.answer
        for changed in (self.ref, self.path):
            def mutate(model, text, **kwargs):
                if text == "《新》有P吗？" and model.read(("用户", "昵称")):
                    changed.write_bytes(self.start if changed == self.ref else approved)
                return original(model, text, **kwargs)
            with patch.object(ContentReader, "answer", mutate), self.assertRaises(ValueError):
                cli(*self.args, *self.review)
            self.assertEqual(self.path.read_bytes(), self.start if changed == self.ref else approved)
            self.assertFalse(self.store.journal.exists())
            self.ref.write_bytes(approved)
