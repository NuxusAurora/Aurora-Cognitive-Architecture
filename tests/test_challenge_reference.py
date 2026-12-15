"""A reviewed comparison is read-only until an explicit request to apply its measurements."""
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
from brain.observations import observations
from brain.weights import load_weights
from test_challenge import CUES, PAIR, QUESTION, SCENE
from test_content import cli
from test_investigation import learn


class ReferenceChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            cls.start = learn(Path(root) / "learner", SCENE).read_bytes()
            cls.answers = learn(Path(root) / "ref", "我观察到《新》没有产卵。我观察到《新》有游泳、保密项。我的昵称是甲虫").read_bytes()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "learner" / "memory.safetensors"
        self.path.parent.mkdir()
        self.path.write_bytes(self.start)
        self.ref = self.root / "reviewed"
        self.ref.write_bytes(self.answers)
        self.store = LiveWeights(self.path, "复查")
        self.base = ("--weights", self.path, "explore")
        self.args = (*self.base, "--challenge")
        self.review = ("--reviewed", self.ref, "--source", "复查")

    def test_preview_comparison_and_explicit_revision_are_separate(self):
        plan = cli(*self.args)
        self.assertEqual(plan["stop"], "preview")
        issue, = plan["steps"]
        self.assertEqual(issue["question"], QUESTION)
        self.assertEqual(issue["basis"], LearningSession(self.store, challenge=True).start()["inquiry"]["basis"])
        compared = cli(*self.args, *self.review, "--budget", 1)
        step, = compared["steps"]
        self.assertEqual(step["verdict"], "refuted")
        self.assertEqual(step["would"], "corrected")
        self.assertNotIn("action", step)
        self.assertEqual(compared["acquired"], 0)
        self.assertEqual(self.start, self.path.read_bytes())
        self.assertFalse(self.store.history.exists())
        applied = cli(*self.args, *self.review, "--apply", "--budget", 1)
        step, = applied["steps"]
        self.assertEqual(step["basis"], issue["basis"])
        self.assertEqual((applied["acquired"], applied["corrected"]), (1, 1))
        self.assertEqual(step["outcome"], step["recheck"])
        self.assertEqual(step["action"], "corrected")
        self.assertEqual(self.store.read().answer(PAIR)["reason"], "checked_absent")
        self.assertEqual(self.store.read().answer("《新》有游泳吗？")["reason"], "observed")
        self.assertEqual(self.store.read().answer("《新》有保密项吗？")["reason"], "unmeasured")
        self.assertEqual(self.ref.read_bytes(), self.answers)
        journal = self.store.journal.read_text(encoding="utf8")
        for forbidden in ("保密项", "甲虫", str(self.ref)):
            self.assertNotIn(forbidden, journal + str(applied))
        self.assertNotIn("产卵", journal)
        self.assertEqual(len(journal.splitlines()), 1)
        revision = explain(self.path, QUESTION)["sources"]["facts"][0]["revision"]
        self.assertEqual(revision["source"], "复查")
        self.assertEqual(revision["reference_sha256"], sha256(self.answers).hexdigest())
        detached = self.root / "detached"
        detached.write_bytes(self.path.read_bytes())
        memory = load_weights(detached)
        line = memory.read(EVENTS)[-1][0]
        self.assertEqual(line, "参考复核《新》确认没有产卵")
        self.assertFalse(observations(line))
        self.assertEqual(memory.answer(QUESTION)["reason"], "checked_absent")
        session = LearningSession(LiveWeights(detached, "测试"))
        self.assertEqual(session.handle("/忘记 " + line)["event"], "forgotten")
        self.assertEqual(session.store.read().answer(QUESTION)["reason"], "observed")
        self.store.undo()
        self.assertEqual(self.path.read_bytes(), self.start)

    def test_all_conjuncts_are_rechecked_and_published_in_one_undoable_step(self):
        self.assertEqual(cli(*self.base, "--question", PAIR, *self.review)["stop"], "settled")
        args = (*self.args, *self.review, "--question", PAIR, "--budget", 3)
        comparison = cli(*args)
        self.assertEqual(comparison["goal"]["result"]["reason"], "observed")
        self.assertEqual(comparison["goal"]["proposed"], "checked_absent")
        self.assertFalse(self.store.history.exists())
        result = cli(*args, "--apply")
        self.assertEqual(result["goal"]["before"], "observed")
        self.assertEqual(result["goal"]["result"]["reason"], "checked_absent")
        self.assertEqual(result["stop"], "reviewed")
        self.assertEqual([s["action"] for s in result["steps"]], ["corrected", "confirmed"])
        self.assertEqual((result["acquired"], result["corrected"]), (2, 1))
        self.assertEqual(len(self.store.journal.read_bytes().splitlines()), 1)
        with patch("brain.investigation._load_reference", side_effect=AssertionError):
            self.assertEqual(cli(*args, "--apply")["steps"], [])
        self.store.undo()
        self.assertEqual(self.path.read_bytes(), self.start)

    def test_a_previous_explicit_review_or_a_dispute_is_never_replaced(self):
        learn(self.path, "我复核了《新》确认有产卵")
        args = (*self.args, *self.review, "--apply", "--question", QUESTION)
        for status in ("reviewed", "requires_person"):
            before = self.path.read_bytes()
            with patch("brain.investigation._load_reference", side_effect=AssertionError):
                result = cli(*args)
            self.assertEqual(result["stop"], status)
            self.assertEqual(self.path.read_bytes(), before)
            if status == "reviewed":
                learn(self.path, "我观察到《新》没有产卵")

    def test_cannot_use_the_same_reference_to_confirm_its_own_claim(self):
        person = learn(self.root / "learner-2", CUES + "。我观察到《新》有哺乳")
        source = learn(self.root / "other", "我观察到《新》有产卵")
        base = ("--weights", person, "explore", "--question", QUESTION)
        cli(*base, "--reviewed", source, "--source", "旧簿")
        before = person.read_bytes()
        duplicate = self.root / "renamed"
        duplicate.write_bytes(source.read_bytes())
        detached = self.root / "detached-reference"
        detached.write_bytes(before)
        preview = cli("--weights", detached, "explore", "--question", QUESTION,
                      "--challenge", "--reviewed", duplicate, "--source", "换名")
        self.assertEqual(preview["steps"][0]["origin_check"], "unavailable")
        self.assertEqual(preview["acquired"], 0)
        self.assertEqual(detached.read_bytes(), before)
        result = cli(*base, "--challenge", "--apply", "--reviewed", duplicate, "--source", "换名")
        self.assertEqual(result["steps"][0]["outcome"], "same_reference")
        self.assertEqual(result["steps"][0]["verdict"], "unresolved")
        self.assertEqual(result["acquired"], 0)
        self.assertEqual(person.read_bytes(), before)
        result = cli(*base, "--challenge", "--apply", *self.review)
        self.assertEqual(result["corrected"], 1)
        sources = explain(person, QUESTION)["sources"]
        self.assertEqual(sources["excluded"][0]["revision"]["source"], "旧簿")
        self.assertEqual(sources["facts"][0]["revision"]["source"], "复查")

    def test_a_real_counterexample_retires_the_hypothesis_without_touching_its_witnesses(self):
        person = learn(self.root / "new", CUES + "。我观察到《新》有哺乳")
        source = learn(self.root / "other", "我观察到《新》有产卵")
        dual = self.root / "dual"
        learn_experiences(source, dual, evidence=True, details=True, corroborate=True)
        args = ("--weights", person, "explore", "--challenge", "--reviewed", dual, "--source", "快照", "--apply")
        result = cli(*args)
        row, = result["steps"]
        self.assertEqual((row["verdict"], row["rule_result"], row["action"]),
                         ("refuted", "counterexample", "measured"))
        self.assertEqual(load_weights(person).answer(QUESTION)["reason"], "observed")
        self.assertEqual(load_weights(person).answer("《甲》有产卵吗？")["reason"], "checked_absent")
        learn(person, "我观察到《别的》有哺乳")
        self.assertEqual(cli(*args, "--target", "别的")["steps"], [])

    def test_no_negative_evidence_from_conflict_unknown_or_unrelated_readout(self):
        for text, reason in (("我观察到《新》有飞行", "unmeasured"), ("我观察到《外》有产卵", "unknown_title"),
                             ("我观察到《新》有产卵。我观察到《新》没有产卵", "conflicting_observations")):
            learn(self.root / reason, text)
            result = cli(*self.args, "--question", QUESTION, "--reviewed", self.root / reason,
                         "--apply", "--source", reason)
            self.assertEqual(result["acquired"], 0)
            self.assertEqual(result["steps"][0]["outcome"], reason)
            self.assertEqual(result["steps"][0]["verdict"], "unresolved")
            self.assertFalse(self.store.history.exists())
            self.assertEqual(self.path.read_bytes(), self.start)

    def test_disallow_invalid_authorization_and_a_byte_copy_of_self(self):
        clone = self.root / "copy"
        clone.write_bytes(self.start)
        for args in [(*self.args, "--apply"), (*self.base, "--apply", *self.review),
                     (*self.args, "--reviewed", clone, "--source", "复制"),
                     (*self.args, "--reviewed", self.path, "--source", "本身", "--apply")]:
            with self.assertRaises(ValueError):
                cli(*args)
        self.assertFalse(self.store.history.exists())

    def test_witness_is_optional_but_both_sources_must_agree_when_given(self):
        second = learn(self.root / "witness", "我观察到《新》有产卵、游泳、二号私有")
        args = (*self.args, *self.review, "--witness", second, "--witness-source", "校对",
                "--question", QUESTION, "--apply")
        rejected = cli(*args)
        self.assertEqual(rejected["steps"][0]["outcome"], "source_disagreement")
        self.assertEqual(rejected["steps"][0]["verdict"], "unresolved")
        self.assertEqual(rejected["acquired"], 0)
        self.assertEqual(self.path.read_bytes(), self.start)
        self.assertFalse(self.store.history.exists())
        learn(second, "我复核了《新》确认没有产卵")
        result = cli(*args)
        self.assertNotIn("二号私有", str(result))
        self.assertEqual(result["corrected"], 1)
        self.assertEqual(result["readings"], 2)
        record = explain(self.path, QUESTION)["sources"]["facts"][0]["revision"]
        self.assertEqual(record["reference_sha256"], sha256(self.answers).hexdigest())
        self.assertEqual(record["witness"], {"source": "校对", "sha256": sha256(second.read_bytes()).hexdigest()})
        self.assertNotIn("二号私有", self.store.journal.read_text(encoding="utf8"))
        self.store.undo()
        self.assertEqual(self.path.read_bytes(), self.start)

    def test_a_missing_witness_answer_excludes_only_that_item_from_the_atomic_batch(self):
        other = learn(self.root / "witness", "我观察到《新》没有产卵")
        args = (*self.args, *self.review, "--witness", other, "--witness-source", "乙", "--question", PAIR)
        plan = cli(*args)
        self.assertEqual([s["outcome"] for s in plan["steps"]], ["checked_absent", "witness_unresolved"])
        self.assertFalse(self.store.history.exists())
        result = cli(*args, "--apply")
        self.assertEqual(result["acquired"], 1)
        self.assertEqual(result["readings"], 4)
        self.assertEqual(self.store.read().answer(PAIR)["reason"], "checked_absent")
        self.assertEqual(len(self.store.read().read(EVENTS)), 8)
        self.assertEqual(len(self.store.journal.read_bytes().splitlines()), 1)

    def test_second_file_must_be_independent_and_stay_the_version_consulted(self):
        clone = self.root / "twin"
        clone.write_bytes(self.answers)
        more = ("--witness", clone, "--witness-source", "乙")
        for args in [(*self.base, *self.review, *more), (*self.args, *more),
                     (*self.args, *self.review, *more[:2]), (*self.args, *self.review, *more[2:]),
                     (*self.args, *self.review, *more)]:
            with self.assertRaises(ValueError):
                cli(*args)
        other = learn(self.root / "other", "我观察到《新》没有产卵。我的昵称是第二")
        original = ContentReader.answer
        def replace(model, text, **kw):
            result = original(model, text, **kw)
            if model.read(("用户", "昵称")) == [("第二", True)]:
                other.write_bytes(self.start)
            return result
        with patch.object(ContentReader, "answer", replace), self.assertRaisesRegex(ValueError, "变化"):
            cli(*self.args, *self.review, "--apply", "--witness", other, "--witness-source", "乙")
        self.assertEqual(self.path.read_bytes(), self.start)
        self.assertFalse(self.store.journal.exists())

    def test_bad_second_answer_or_replaced_version_cannot_publish_even_the_first(self):
        original = ContentReader.answer
        for failure in ("mismatch", "misleading", "hypothetical", "source", "learner", "reload", "wrong_goal"):
            def change(model, text, **kw):
                result = original(model, text, **kw)
                if text == "《新》有游泳吗？" and model.read(("用户", "昵称")):
                    if failure == "mismatch":
                        result["findings"][0]["value"] = "其他"
                    elif failure == "misleading":
                        result["findings"][0]["absent"].append("游泳")
                    elif failure == "hypothetical":
                        result["findings"][0]["hypothetical"] = True
                    elif failure == "source":
                        self.ref.write_bytes(self.start)
                    elif failure == "learner":
                        self.path.write_bytes(self.answers)
                if failure == "reload" and text == PAIR and len(model.read(EVENTS)) > 7:
                    return {"kind": "unknown", "reason": "unmeasured", "findings": []}
                if failure == "wrong_goal" and text == PAIR and len(model.read(EVENTS)) > 7:
                    result["findings"][0]["value"] = "其他"
                return result
            with self.subTest(failure=failure), patch.object(ContentReader, "answer", change), self.assertRaises(ValueError):
                cli(*self.args, *self.review, "--question", PAIR, "--apply")
            self.assertEqual(self.path.read_bytes(), self.answers if failure == "learner" else self.start)
            self.assertFalse(self.store.journal.exists())
            self.ref.write_bytes(self.answers)
            self.path.write_bytes(self.start)
