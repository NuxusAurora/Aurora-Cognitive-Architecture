"""No category targets, labels, trees, group counts or teacher at either boundary."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load, save

from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from main import parser
from test_hierarchy import BROAD, CONFLICT, FINE, LEFT, LINES, PARENT


class ExperienceContract(unittest.TestCase):
    def test_opt_in_preserves_the_supervised_default(self):
        cmd = ["consolidate-concepts", "test.safetensors"]
        self.assertTrue(parser().parse_args(cmd + ["--self-supervised"]).self_supervised)
        self.assertFalse(parser().parse_args(cmd).self_supervised)
        self.assertFalse(parser().parse_args(cmd).refine)
        from main import run
        with self.assertRaisesRegex(ValueError, "--self-supervised"):
            run(parser().parse_args(cmd + ["--refine"]))

    def test_refinement_uses_only_observations_and_keeps_original_as_a_candidate(self):
        from brain.experience_objective import fit_dictionary
        from brain.experience_training import _observations
        from experiments.experience_cases import thin, worlds

        torch.set_num_threads(1)
        rows, _ = worlds(3933, ((6, 8), (6, 8)), 4)["original"]
        x = _observations(thin(rows, 33933, 0.20))[-1]
        original = x.clone()
        first = fit_dictionary(x, 180)
        refined = fit_dictionary(x, 180, refine=True)
        self.assertTrue(x.equal(original))
        self.assertGreater(refined.gain, first.gain)
        self.assertEqual(refined.router.shape, (len(x), 1 + len(refined.decoder)))
        self.assertTrue(torch.isfinite(refined.router).all())
        self.assertTrue(torch.isfinite(refined.decoder).all())


class ExperienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from brain.experience_training import learn_experiences
        from brain.experience_weights import load_experiences
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = cls.root / "train" / "memory.safetensors"
        cls.snapshot = cls.root / "eval" / "parameters"
        chat = LearningSession(LiveWeights(cls.source, "synthetic"))
        cls.written = chat.handle("。".join([*LINES, "我的昵称是白虹", "我喜欢的游戏是北辰"]))
        with patch("brain.hierarchy.hierarchy", side_effect=AssertionError("teacher")), \
             patch("brain.concepts.induce", side_effect=AssertionError("teacher")):
            cls.report = learn_experiences(cls.source, cls.snapshot)
        cls.model = load_experiences(cls.snapshot)

    def test_raw_reconstruction_ignores_order_and_unrelated_singletons(self):
        from brain.concept_paths import reports
        from brain.experience_training import fit_experiences
        profiles, _ = reports([(line, True) for line in reversed(LINES)] + [(LINES[0], True),
                               ("我测试了《无关》的登录、语音", False), ("我的昵称是内测", True)])
        profiles["北辰"].add("仅此一次")
        network, _ = fit_experiences(profiles)
        for key, weights in self.model.state_dict().items():
            self.assertTrue(weights.equal(network.state_dict()[key]), key)

    def test_no_structure_is_a_fit_outcome_not_a_refusal(self):
        from brain.experience_objective import NoStructure
        from brain.experience_training import fit_experiences
        for rows in [{n: set("ab") for n in LEFT}, {n: {n} for n in LEFT}]:
            for refine in (False, True):
                with self.assertRaises(NoStructure):
                    fit_experiences(rows, refine=refine)

    def test_forgetting_and_undo_require_new_publication(self):
        from brain.experience_training import learn_experiences
        from brain.experience_weights import load_experiences
        store = self.root / "changes" / "memory"
        chat = LearningSession(LiveWeights(store, "synthetic"))
        chat.handle("。".join(LINES))
        original = store.read_bytes()
        latest = self.root / "revision"
        frozen = self.snapshot.read_bytes()
        self.assertEqual(chat.handle("/忘记 " + LINES[0])["event"], "forgotten")
        learn_experiences(store, latest)
        self.assertNotIn("北辰", load_experiences(latest).names())
        self.assertIn("北辰", self.model.names())
        self.assertEqual(chat.handle("/撤销")["event"], "undone")
        self.assertEqual(original, store.read_bytes())
        restored = self.root / "revision-restored"
        learn_experiences(store, restored)
        self.assertEqual(load_experiences(restored).answer(FINE), self.model.answer(FINE))
        self.assertEqual(self.snapshot.read_bytes(), frozen)

    def test_network_separates_unseen_pairs_and_recognizes_same_parent_conflict(self):
        self.assertEqual(self.written["after"], self.report["source_sha256"])
        self.assertEqual(self.report["format"], "aca-experience-v1")
        self.assertGreater(self.report["gain"], 0)
        self.assertEqual(set(self.snapshot.parent.iterdir()), {self.snapshot})
        for q, path in [(FINE, [list(PARENT), sorted(LEFT)]), (BROAD, [list(PARENT)]),
                        (FINE.replace("匹配、联机", "收藏、登录、联机"), [list(PARENT)])]:
            answer = self.model.answer(q)
            item, = answer["findings"]
            self.assertEqual(item["path"], path)
            self.assertEqual(item["category"], "")
            self.assertEqual(item["evidence"], [])
        trace = {}
        self.assertEqual(self.model.answer(CONFLICT, trace=trace)["kind"], "unknown")
        self.assertEqual(trace["stop"], "incompatible")
        self.assertLess(trace["pairs"][0]["score"], 0)

    def test_vanished_features_still_count_as_missing_answers(self):
        from experiments.concept_cases import Case
        from experiments.concept_hierarchy import score
        case = Case("fine", "海岸", ("消失", "联机"), (PARENT, tuple(sorted(LEFT))))
        trace = {}
        answer = self.model.answer(case.text(), trace=trace)
        self.assertEqual(score([case], [answer])["fine"], {"total": 1, "exact": 0, "refused": 1, "wrong": 0})
        self.assertEqual(trace["stop"], "insufficient_cues")
        self.assertNotIn("pairs", trace)

    def test_explain_traces_the_critic_and_reversible_effect_on_a_control(self):
        from brain.experience_explanation import explain_experiences
        data = self.snapshot.read_bytes()
        other = "《山口》有导航、离线，可能属于哪一层？"
        for q in [FINE, CONFLICT]:
            report = explain_experiences(self.snapshot, q, intervene=True, control=other)
            self.assertEqual(report["answer"], self.model.answer(q))
            self.assertEqual(report["sources"]["history"], "unavailable")
            focus = report["focus"]
            self.assertLessEqual(focus["error"], focus["tolerance"])
            self.assertAlmostEqual(abs(report["decision"]["pairs"][0]["score"]), focus["margin"])
            change = report["intervention"]
            self.assertEqual(change["before"], change["restored"])
            self.assertEqual(change["before"]["control"]["answer"], change["changed"]["control"]["answer"])
            self.assertLess(change["changed"]["target"]["fixed_margin"], focus["margin"])
        self.assertEqual(data, self.snapshot.read_bytes())
        self.assertNotIn("focus", explain_experiences(self.snapshot, "我喜欢什么？"))
        with self.assertRaises(ValueError):
            explain_experiences(self.snapshot, FINE, intervene=True, control=BROAD, units=[-1])
        with self.assertRaises(ValueError):
            explain_experiences(self.snapshot, FINE, intervene=True, control=CONFLICT)

    def test_isolated_training_and_detached_reader(self):
        from experiments.concept_cold import cold_answers, isolated_fit
        folder = self.root / "alone"
        folder.mkdir()
        memory = folder / "memory"
        memory.write_bytes(self.source.read_bytes())
        out = self.root / "alone-eval" / "snapshot"
        self.assertEqual(isolated_fit(memory, out)["source_sha256"], self.written["after"])
        self.assertEqual(memory.read_bytes(), self.source.read_bytes())
        memory.unlink()
        queries = [FINE, BROAD, CONFLICT, "我喜欢什么？", "/GPT 2+3", FINE.replace("联机", "联网")]
        self.assertEqual(cold_answers(out, queries, experience=True), [self.model.answer(q) for q in queries])

    def test_refinement_remains_offline_and_reads_the_same_snapshot_format(self):
        from experiments.concept_cold import cold_answers, isolated_fit
        folder = self.root / "refine-only"
        folder.mkdir()
        memory = folder / "memory"
        memory.write_bytes(self.source.read_bytes())
        out = self.root / "refine-result" / "snapshot"
        report = isolated_fit(memory, out, refine=True)
        self.assertEqual(report["format"], self.model.format)
        self.assertGreaterEqual(report["gain"], self.report["gain"])
        self.assertTrue(report["refine"])
        self.assertEqual(memory.read_bytes(), self.source.read_bytes())
        queries = [FINE, BROAD, CONFLICT]
        self.assertEqual(cold_answers(out, queries, experience=True), [self.model.answer(q) for q in queries])

    def test_grammar_and_confidence_gates_are_distinct_from_learned_rejection(self):
        for q, stop in [("我的昵称是什么？", "explicit_features_required"),
                        (FINE.replace("海岸", "北辰"), "training_title"),
                        (FINE.replace("匹配", "联机"), "insufficient_cues"),
                        (FINE.replace("匹配", "陌生"), "insufficient_cues"),
                        (FINE.replace("联机", "联机、甲、乙"), "insufficient_cues")]:
            trace = {}
            self.assertEqual(self.model.answer(q, trace=trace)["kind"], "unknown")
            self.assertEqual(trace["stop"], stop)
            self.assertNotIn("pairs", trace)
        self.assertEqual(self.model.answer(FINE), self.model.answer(FINE.replace("联机", "联机、甲")))
        self.assertEqual(self.model.answer(FINE), self.model.answer(FINE.replace("匹配、联机", "联机、匹配")))

    def test_evaluator_can_replace_only_the_two_relation_heads(self):
        from experiments.experience_audit import analytic_heads
        old = {k: t.clone() for k, t in self.model.state_dict().items()}
        other = analytic_heads(self.model)
        for name, weights in self.model.state_dict().items():
            self.assertTrue(weights.equal(old[name]))
            self.assertEqual(weights.equal(other.state_dict()[name]), name not in {"critic", "predictor"})
        for question in [FINE, BROAD, CONFLICT]:
            self.assertEqual(other.answer(question), self.model.answer(question))

    def test_external_veto_diagnostic_uses_only_a_copy(self):
        from brain.concept_paths import reports
        from experiments.concept_cases import Case
        from experiments.experience_external import veto_audit
        rows, _ = reports([(s, True) for s in LINES])
        bad = Case("animal", "海岸", ("联机", "配音"))
        before = self.model.critic.clone()
        result = veto_audit(self.model, rows, [bad])
        self.assertEqual(result["bypass_matched"], 1)
        self.assertEqual(result["coobserved_veto"], 0)
        self.assertEqual(result["reliable_veto"], 1)
        rows["混合"] = set(bad.features)
        self.assertEqual(veto_audit(self.model, rows, [bad])["coobserved_veto"], 1)
        self.assertTrue(before.equal(self.model.critic))

    def test_read_only_cli_preserves_existing_ownership(self):
        from test_content import cli
        for q in (FINE, CONFLICT):
            self.assertEqual(cli("--concepts", self.snapshot, "ask", q), self.model.answer(q))
            self.assertEqual(cli("--concepts", self.snapshot, "explain", q)["answer"], self.model.answer(q))
        for args in (("remember", LINES[0], "--source", "no"), ("chat", "--learn"),
                     ("explain", FINE, "--verify-input", LINES[0])):
            with self.assertRaises(ValueError):
                cli("--concepts", self.snapshot, *args)
            with self.assertRaises(ValueError):
                cli("--concepts", self.root / "missing", *args)

    def test_shape_dtype_version_and_metadata(self):
        from brain.experience_weights import PREFIX, load_experiences
        tensors = load(self.snapshot.read_bytes())
        self.assertTrue(all(name.startswith(PREFIX) and t.dtype == torch.float16 for name, t in tensors.items()))
        key = PREFIX + "critic"
        invalid = self.root / "broken"
        for data in (b"bad", self.source.read_bytes(), save(tensors, metadata={"category": "X"}),
                     save({**tensors, "extra": torch.ones(1)}), save({**tensors, key: tensors[key].float()}),
                     save({**tensors, key: torch.full_like(tensors[key], torch.nan)}),
                     save({**tensors, key: torch.ones(1)}), save({**tensors, PREFIX + "decoder": torch.empty(1, 0)})):
            invalid.write_bytes(data)
            with self.assertRaises(ValueError):
                load_experiences(invalid)

    def test_failed_publication_never_replaces_a_file(self):
        from brain.experience_training import learn_experiences
        initial = self.source.read_bytes(), self.snapshot.read_bytes()
        with self.assertRaises(FileExistsError):
            learn_experiences(self.source, self.snapshot)
        other = self.snapshot.with_name("failed")
        with self.assertRaises(ValueError):
            learn_experiences(self.source, other, steps=1)
        with patch("brain.experience_training.os.link", side_effect=OSError("link")), self.assertRaises(OSError):
            learn_experiences(self.source, other)
        self.assertEqual(initial, (self.source.read_bytes(), self.snapshot.read_bytes()))
        self.assertEqual(set(other.parent.iterdir()), {self.snapshot})

    def test_changing_source_during_fit_cancels_publication(self):
        from brain.experience_training import learn_experiences
        path = self.root / "changing"
        path.write_bytes(self.source.read_bytes())

        def change(*args, **kwargs):
            path.write_bytes(b"changed")
            return self.model, {}

        with patch("brain.experience_training.fit_experiences", side_effect=change), self.assertRaisesRegex(
                ValueError, "发生变化"):
            learn_experiences(path, self.snapshot.with_name("stale"))
        self.assertEqual(path.read_bytes(), b"changed")
        self.assertEqual(set(self.snapshot.parent.iterdir()), {self.snapshot})
