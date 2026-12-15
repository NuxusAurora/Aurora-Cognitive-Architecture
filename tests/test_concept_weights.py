"""Independent inference must work without reports, group induction or a trainer."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load, save

from brain.concept_training import consolidate_concepts
from brain.concept_weights import PREFIX, load_concepts
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from test_hierarchy import BROAD, CONFLICT, FINE, LEFT, LINES, PARENT, RIGHT


class ConceptWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "training" / "memory.safetensors"
        cls.source = LiveWeights(cls.path, "synthetic")
        chat = LearningSession(cls.source)
        cls.assertion = chat.handle("。".join([*LINES, "我的昵称是白虹"]))
        cls.snapshot = cls.root / "eval" / "concepts.safetensors"
        cls.result = consolidate_concepts(cls.path, cls.snapshot)

    def test_weights_only_different_depths_and_conflict(self):
        self.assertEqual(self.result["source_sha256"], self.assertion["after"])
        model = load_concepts(self.snapshot)
        before = self.snapshot.read_bytes()
        self.assertEqual(self.result["format"], "aca-concepts-v1")
        self.assertGreater(self.result["weight_delta_l2"], 0)
        self.assertEqual(set(self.snapshot.parent.iterdir()), {self.snapshot})
        for text in ("登录", "星岚", "白虹", "配音", "联机", "synthetic", "游戏"):
            self.assertNotIn(text.encode(), before)
        with safe_open(self.snapshot, framework="pt") as file:
            self.assertIsNone(file.metadata())
            self.assertTrue(all(file.get_tensor(k).dtype == torch.float16 for k in file.keys()))
        with patch("brain.concept_queries.hierarchy", side_effect=AssertionError("induction")), \
             patch("brain.content.ContentNetwork.read", side_effect=AssertionError("replay")):
            for q, path in [(FINE, [list(PARENT), sorted(LEFT)]), (BROAD, [list(PARENT)]),
                            (FINE.replace("匹配、联机", "配音、字幕"), [list(PARENT), sorted(RIGHT)]),
                            (FINE.replace("匹配、联机", "登录、收藏、联机"), [list(PARENT)]),
                            (FINE.replace("匹配、联机", "联机、随机、匹配"), [list(PARENT), sorted(LEFT)])]:
                answer = model.answer(q)
                self.assertEqual(answer["route"], "concept_weights")
                self.assertEqual(answer["findings"][0]["path"], path)
                self.assertEqual(answer["findings"][0]["evidence"], [])
            for q in [CONFLICT, "我喜欢什么游戏", "我的昵称是什么？", FINE.replace("海岸", LEFT[0]),
                      FINE.replace("匹配、联机", "匹配、匹配"), FINE.replace("匹配、联机", "新甲、新乙"),
                      FINE.replace("匹配、联机", "匹配、联机、新甲、新乙"), "《海岸》可能属于哪一层？"]:
                self.assertEqual(model.answer(q)["kind"], "unknown", q)
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_classifier_lesion_keeps_spelling_and_prevents_all_grouping(self):
        model = load_concepts(self.snapshot)
        names = model.names()
        self.assertTrue(names)
        with torch.no_grad():
            model.members.zero_()
            model.member_bias.zero_()
        self.assertEqual(names, model.names())
        for text in (FINE, BROAD):
            self.assertEqual(model.answer(text)["kind"], "unknown")
        self.assertEqual(load_concepts(self.snapshot).answer(FINE)["kind"], "answer")

    def test_capacity_uses_cue_and_spelling_workload_and_round_trips(self):
        from brain.concept_training import _fit
        self.assertEqual(self.result["hidden"], 32)
        self.assertLess(self.result["bytes"], self.path.stat().st_size)
        for n, count, width in ((12, 144, 64), (12, 288, 192), (60, 30, 64), (120, 60, 192)):
            names = [f"样本编号{i:03d}" for i in range(n)]
            groups = [tuple(names[start:start + 4]) for start in range(0, n, 4)]
            paths = {f"线索{i}": (groups[i % len(groups)],) for i in range(count)}
            model, report = _fit(names, paths, 180)
            self.assertEqual(report["hidden"], width)
            path = self.root / f"width-{n}-{count}"
            path.write_bytes(save({PREFIX + k: v.half() for k, v in model.state_dict().items()}))
            restored = load_concepts(path)
            self.assertEqual(restored.names(), names)
            self.assertEqual(restored.predict(sorted(paths), names), paths)

    def test_retraining_after_forget_and_undo_keeps_old_snapshots_frozen(self):
        from test_content import cli
        memory = self.root / "edited" / "memory.safetensors"
        memory.parent.mkdir()
        original = self.path.read_bytes()
        memory.write_bytes(original)
        chat = LearningSession(LiveWeights(memory, "edit"))
        self.assertEqual(chat.handle("/忘记 " + LINES[0])["event"], "forgotten")
        current = self.root / "current"
        changed = cli("--weights", memory, "consolidate-concepts", current)
        self.assertNotEqual(changed["source_sha256"], self.result["source_sha256"])
        self.assertEqual(load_concepts(current).answer(FINE)["kind"], "unknown")
        self.assertEqual(load_concepts(self.snapshot).answer(FINE)["kind"], "answer")
        self.assertEqual(chat.handle("/撤销")["event"], "undone")
        self.assertEqual(memory.read_bytes(), original)
        restored = self.root / "restored"
        cli("--state", memory.parent, "consolidate-concepts", restored)
        self.assertEqual(load_concepts(restored).answer(FINE), load_concepts(self.snapshot).answer(FINE))
        self.assertEqual(load_concepts(current).answer(FINE)["kind"], "unknown")

    def test_racing_source_cannot_publish_under_an_old_digest(self):
        from brain.concept_training import _fit
        memory = self.root / "changing"
        memory.write_bytes(self.path.read_bytes())
        target = self.snapshot.with_name("stale")

        def change(*args):
            model = _fit(*args)
            memory.write_bytes(b"replacement")
            return model

        with patch("brain.concept_training._fit", side_effect=change), self.assertRaises(ValueError):
            consolidate_concepts(memory, target)
        self.assertEqual(memory.read_bytes(), b"replacement")
        self.assertEqual(list(target.parent.iterdir()), [self.snapshot])

    def test_no_overwrite_failed_fit_or_partial_publication(self):
        old = self.path.read_bytes(), self.snapshot.read_bytes()
        with self.assertRaises(FileExistsError):
            consolidate_concepts(self.path, self.snapshot)
        with self.assertRaises(ValueError):
            consolidate_concepts(self.path, self.snapshot.with_name("failed"), steps=1)
        with patch("brain.concept_training.os.link", side_effect=OSError("failed")), self.assertRaises(OSError):
            consolidate_concepts(self.path, self.snapshot.with_name("unpublished"))
        self.assertEqual(old, (self.path.read_bytes(), self.snapshot.read_bytes()))
        self.assertEqual(list(self.snapshot.parent.iterdir()), [self.snapshot])

    def test_missing_or_unreliable_evidence_cannot_make_a_snapshot(self):
        path = self.root / "sparse"
        chat = LearningSession(LiveWeights(path, "synthetic"))
        self.assertEqual(chat.handle("。".join(LINES[-3:]))["event"], "learned")
        dest = self.snapshot.with_name("unsupported")
        with self.assertRaisesRegex(ValueError, "稳定分组"):
            consolidate_concepts(path, dest)
        with patch("brain.content.ContentNetwork.read", return_value=None), self.assertRaisesRegex(
                ValueError, "可靠读取"):
            consolidate_concepts(self.path, dest)
        self.assertFalse(dest.exists())

    def test_multiple_pages_and_a_background_feature_do_not_change_the_path(self):
        path = self.root / "paged"
        chat = LearningSession(LiveWeights(path, "synthetic"))
        with patch("brain.learning.PAGE_PAYLOAD", 140):
            result = chat.handle("。".join(row + "、启动" for row in LINES))
        self.assertGreater(result["pages"], 1)
        dest = self.root / "paged-snapshot"
        summary = consolidate_concepts(path, dest)
        self.assertEqual(summary["ignored_features"], 1)
        model = load_concepts(dest)
        self.assertEqual(model.answer(FINE), load_concepts(self.snapshot).answer(FINE))
        self.assertEqual(model.answer(FINE.replace("联机", "启动"))["kind"], "unknown")

    def test_reject_metadata_bad_shapes_bad_versions_and_mixed_weights(self):
        state = load(self.snapshot.read_bytes())
        invalid = self.root / "invalid"
        first = next(iter(state))
        for data in (b"broken", self.path.read_bytes(), save(state, metadata={"text": "forbidden"}),
                     save({**state, "extra": torch.zeros(2)}), save({**state, first: torch.ones(1)}),
                     save({**state, first: torch.full_like(state[first], torch.nan)})):
            invalid.write_bytes(data)
            with self.assertRaises(ValueError):
                load_concepts(invalid)

    def test_trace_accept_reject_and_actual_column_intervention(self):
        from brain.concept_explanation import explain_concepts
        before = self.snapshot.read_bytes()
        model = load_concepts(self.snapshot)
        for text in [FINE, CONFLICT, FINE.replace("匹配、联机", "陌生甲、陌生乙")]:
            report = explain_concepts(self.snapshot, text)
            self.assertEqual(report["answer"], model.answer(text))
            self.assertEqual(report["sources"]["history"], "unavailable")
            focus = report["focus"]
            self.assertLessEqual(focus["error"], focus["tolerance"])
            delta = math.fsum(row["activation"] * (row["first_weight"] - row["second_weight"])
                              for row in focus["neurons"]) + focus["first_bias"] - focus["second_bias"]
            self.assertAlmostEqual(delta, focus["margin"], delta=focus["tolerance"])
            self.assertEqual(len(focus["neurons"]), self.result["hidden"])
            self.assertEqual(focus["head"], "members" if "陌生" not in text else "check")
        for units in (None, [0]):
            report = explain_concepts(self.snapshot, FINE, intervene=True, control=BROAD, units=units)
            trial = report["intervention"]
            self.assertEqual(trial["before"], trial["restored"])
            self.assertTrue(trial["names_unchanged"])
            if not units:
                self.assertEqual(trial["changed"]["target"]["answer"]["kind"], "unknown")
                self.assertLess(trial["changed"]["target"]["fixed_margin"], trial["before"]["target"]["fixed_margin"])
        self.assertEqual(self.snapshot.read_bytes(), before)
        for options in ({"position": -1}, {"sequence": 2}, {"intervene": True, "control": FINE},
                        {"intervene": True, "units": [self.result["hidden"]], "control": BROAD}):
            with self.assertRaises(ValueError):
                explain_concepts(self.snapshot, FINE, **options)

    def test_explanation_follows_parent_stop_and_records_name_only_gate(self):
        from brain.concept_explanation import explain_concepts
        text = FINE.replace("匹配、联机", "登录、收藏、联机")
        parent = explain_concepts(self.snapshot, text)
        self.assertEqual(parent["decision"]["stop"], "insufficient_detail")
        self.assertEqual(parent["focus"]["level"], 1)
        self.assertEqual(parent["decision"]["spelling"]["stop"], "end")
        held = explain_concepts(self.snapshot, FINE.replace("海岸", LEFT[0]))
        self.assertEqual(held["decision"]["stop"], "training_title")
        self.assertEqual(held["decision"]["spelling"]["stop"], "end")
        self.assertNotIn("focus", held)
        self.assertNotIn("spelling", explain_concepts(self.snapshot, "我喜欢什么？")["decision"])
        with self.assertRaises(ValueError):
            explain_concepts(self.snapshot, text, sequence=1, position=1024)

    def test_cli_distinguishes_memory_from_read_only_concept_snapshots(self):
        from test_content import cli
        self.assertEqual(cli("--concepts", self.snapshot, "ask", FINE), load_concepts(self.snapshot).answer(FINE))
        for args in (("--concepts", self.snapshot, "chat", "--learn"),
                     ("--concepts", self.snapshot, "--weights", self.path, "ask", FINE),
                     ("--concepts", self.snapshot, "explain", FINE, "--verify-input", LINES[0]),
                     ("--concepts", self.snapshot, "remember", LINES[0], "--source", "X")):
            with self.assertRaises(ValueError):
                cli(*args)

    def test_independent_process_without_memory_or_induction(self):
        from experiments.concept_cold import cold_answers
        questions = [FINE, BROAD, CONFLICT, "我喜欢什么？", "/GPT 1+2"]
        model = load_concepts(self.snapshot)
        self.assertEqual(cold_answers(self.snapshot, questions), [model.answer(q) for q in questions])
