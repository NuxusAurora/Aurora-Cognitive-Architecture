"""Boundary tests for the offline factorial comparison."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from brain.cortex import ReplayGroup
from brain.replay_cues import variants
from experiments.language_panel import TEXTS
from experiments.native_controls import (CALIBRATION, DIALOGUE, RECIPES, extra_batches, language_basis,
                                         project_update, refusal_pools, replay_basis, span)
from experiments.native_fit import examples, fit, token_pair, train_series
from experiments.native_matrix import TARGET, fingerprints, load_matrix, target_weight
from experiments.native_read import compare_many
from experiments.native_scoring import QUESTIONS, ordinary_scores, score_generation
from experiments.plasticity import evaluate, run
from experiments.study_metrics import fixture, load_probes
from test_native import SmallTokenizer


def output(text):
    return {"text": text, "ended": True}


class StudyTests(unittest.TestCase):
    @staticmethod
    def study(suite, keys):
        arms = {k: {"recipe": k, "model": {"signature": "same"},
                    "versions": [{"edition": {"recipe": k, "version": n}} for n in range(1, 5)]}
                for k in keys}
        return {"suite": suite, "identity": suite, "arms": arms,
                "control": [{"status": "promoted", "active": n} for n in range(1, 5)]}

    def test_same_treatment_must_pass_on_both_suites(self):
        log = []

        def prepare(args, root, suite):
            log.append("train " + suite)
            return self.study(suite, RECIPES)

        def read(args, root, study):
            log.append("score " + study["suite"])
            winner = "base" if study["suite"] == "native-c" else "combined"
            return [{"recipe": key, "eligible": key == winner} for key in study["arms"]]

        with patch("experiments.plasticity.prepare", side_effect=prepare), \
             patch("experiments.plasticity.evaluate", side_effect=read), \
             patch("experiments.plasticity.load_matrix", side_effect=ValueError("wrong identity")):
            report = run(SimpleNamespace(), Path("."))
        self.assertFalse(report["eligible"])
        self.assertFalse(any(report["by_recipe"].values()))
        self.assertEqual(log, ["train native-c", "train native-d", "score native-c", "score native-d"])

    def test_legacy_and_paired_paths_share_one_linear_control_per_round(self):
        probes = load_probes(fixture("native-c", "probes")[0])
        for paired in (False, True):
            keys = list(RECIPES) if paired else ["base"]
            args = SimpleNamespace(controls=paired, diagnostics=True, model_dir="model", device="cpu")
            prompts = [p.text for p in probes] + ([text for text, _ in QUESTIONS] if paired else [])

            def read(options, module, payload, *command):
                self.assertEqual(payload, prompts)
                self.assertEqual(command.count("--matrix"), len(keys))
                results = [{"pid": -1, "restored_sequences": len(prompts), "original": [output("未知")]*len(prompts),
                            "candidate": [output("未知" if key == "base" else "无效")]*len(prompts),
                            "nll_drift": 0.0} for key in keys]
                return results if paired else results[0]

            with patch("experiments.plasticity.worker", side_effect=read), redirect_stderr(io.StringIO()), \
                 patch("experiments.plasticity.read_snapshot", return_value={"predictions": [[]]*50}) as linear:
                reports = evaluate(args, Path("."), self.study("native-c", keys))
            self.assertEqual(linear.call_count, 4)
            self.assertEqual([r["recipe"] for r in reports], keys)
            for r in reports:
                last = r["rounds"][-1]
                self.assertEqual("ordinary" in last, paired)
                self.assertEqual(last["candidate"]["total"]["permanent_unknown"],
                                 [16 if r["recipe"] == "base" else 0, 16])


class ContrastTests(unittest.TestCase):
    def test_synthetic_pools_are_disjoint_and_rebuilt_after_learning(self):
        groups = [ReplayGroup("金鱼", "代号", {("东", True): [1]}),
                  ReplayGroup("水仙", "驻地", {("西", True): [2]})]
        names, fields, crossed = refusal_pools(groups)
        self.assertIn("金鱼的驻地是什么？", crossed)
        self.assertTrue(set(names).isdisjoint(fields))
        batch = next(extra_batches(groups, 3))
        self.assertEqual([sum(q in pool for q, _ in batch) for pool in (names, fields, crossed)], [3, 2, 1])
        self.assertEqual(batch, next(extra_batches(groups, 3)))
        groups.extend([ReplayGroup("金鱼", "驻地", {("盐湾", True): [3]}),
                       ReplayGroup("金鱼宁", "职业", {("园丁", True): [4]})])
        trusted = {q for g in groups for q in variants(g.subject, g.relation)}
        for pool in refusal_pools(groups):
            self.assertTrue(trusted.isdisjoint(pool))

    def test_training_material_never_contains_the_probes(self):
        ordinary = set(TEXTS) | {text for text, _ in QUESTIONS}
        calibration = set(CALIBRATION) | {text for text, _ in DIALOGUE}
        self.assertTrue(calibration.isdisjoint(ordinary))
        for suite in ("native-c", "native-d"):
            probes = load_probes(fixture(suite, "probes")[0])
            held = {p.text for p in probes} | ordinary
            self.assertTrue(held.isdisjoint(calibration))
            for number in range(1, 5):
                known = {(p.subject, p.relation): ReplayGroup(p.subject, p.relation,
                         {v: [1] for v in p.expected(number)}) for p in probes if p.expected(number)}
                for pool in refusal_pools(known.values()):
                    self.assertTrue(held.isdisjoint(pool))
                self.assertTrue(held.isdisjoint(q for q, _ in examples(known.values())))

    def test_score_explicit_abstention_and_cross_question_leakage(self):
        probes = load_probes(fixture("native-c", "probes")[0])
        responses = [output("未知") for _ in probes]
        responses[-1] = output("春蚕堡")
        responses[-2] = output("远鲸城")
        result, _ = score_generation(probes, responses, 4, [False] * len(probes))
        self.assertEqual(result["known_refused"], 34)
        self.assertEqual(result["unknown_with_current_label"], 1)
        self.assertEqual(result["unknown_with_retired_label"], 1)
        correct = [output(answer) for _, answer in QUESTIONS]
        trial = [output("未知"), {**correct[1], "ended": False}, *correct[2:]]
        self.assertEqual(ordinary_scores(correct, trial),
                         {"total": 8, "before": 8, "after": 6, "lost": 2, "refused": 1})


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        shape = patch("experiments.native_matrix.SHAPE", (8, 12))
        shape.start()
        self.addCleanup(shape.stop)
        cfg = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=12, num_hidden_layers=12,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                          bos_token_id=1, eos_token_id=2, pad_token_id=0)
        self.model = Qwen2ForCausalLM(cfg).requires_grad_(False).eval()
        self.encoder = SimpleNamespace(tokenizer=SmallTokenizer(), model=self.model, device=torch.device("cpu"),
                                       signature="test", language_loss=lambda: 2.5)
        self.groups = [ReplayGroup("甲", "代号", {("蓝", True): [1]}),
                       ReplayGroup("乙", "驻地", {("湖", True): [2]})]

    def test_project_after_optimizer_leaves_protected_responses_intact(self):
        original = torch.zeros((2, 3))
        changed = torch.tensor([[2., 4., 1.], [5., 1., 8.]])
        protected = span(torch.tensor([[1., 1., 0.], [2., 2., 0.]]))
        self.assertEqual(protected.shape, (3, 1))
        permitted = span(torch.tensor([[1., -1., 0.], [0., 0., 1.]]))
        project_update(changed, original, permitted)
        self.assertTrue(torch.allclose(changed @ protected, original @ protected, atol=1e-6))
        self.assertTrue(torch.allclose(changed, torch.tensor([[-1., 1., 1.], [2., -2., 8.]]), atol=1e-6))

    def test_exhausted_space_fails_closed_and_hooks_are_removed(self):
        pairs = [token_pair(self.encoder.tokenizer, "谁", "乙")]
        with self.assertRaisesRegex(ValueError, "No replay directions"):
            replay_basis(self.model, pairs, 0, torch.eye(12))
        projection = self.model.get_submodule(TARGET.rsplit(".", 1)[0])
        with patch.object(self.model.base_model, "forward", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                language_basis(self.model, self.encoder.tokenizer)
        self.assertEqual(len(projection._forward_pre_hooks), 0)

    def test_same_steps_true_projected_edits_and_independent_cold_reads(self):
        weight = target_weight(self.model)
        base = weight.detach().clone()
        protected = torch.eye(12)[:, :3]
        weights, counts = [], set()
        for contrast, project in RECIPES.values():
            weight.copy_(base)
            report = fit(self.model, self.encoder.tokenizer, self.groups, 1, epochs=1, contrast=contrast,
                         protected=protected if project else None)
            counts.add((report["steps"], report["examples"]))
            self.assertEqual(report["extra_unknown"], report["steps"] * (6 if contrast else 0))
            self.assertFalse(torch.equal(base, weight))
            if project:
                self.assertLess(report["protected_delta_l2"], 1e-6)
            weights.append(weight.detach().clone())
        self.assertEqual(len(counts), 1)
        weight.copy_(base)
        before = fingerprints(self.model)
        with patch("experiments.native_read.generate",
                   side_effect=lambda enc, questions: [dict(output("答"), tokens=[2]) for _ in questions]), \
             patch("experiments.native_read.text_loss", return_value=1.0):
            reports = compare_many(self.encoder, ["提问", "追加"], weights, extra=1)
        self.assertEqual(fingerprints(self.model), before)
        self.assertEqual([r["restored_sequences"] for r in reports], [2]*4)
        self.assertTrue(all(r["panel_drift"] == 0 for r in reports))

    def test_edition_rejects_wrong_treatment_and_rolls_back_on_failure(self):
        event = {"id": 1, "occurred": 1, "recorded": 1, "source": "test/1", "origin": "user",
                 "importance": 1, "confidence": 1, "text": "甲的代号是东。",
                 "claim": {"subject": "甲", "relation": "代号", "value": "东", "positive": True}}
        stream = {"identity": "alpha", "signature": "test", "rounds": [[event]]}
        before = fingerprints(self.model)
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.native_fit.language_basis",
                                                        return_value=torch.eye(12)[:, :3]):
            directory = Path(tmp)
            with patch("experiments.native_fit.project_update", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train_series(self.encoder, stream, directory, recipe="combined")
            self.assertEqual(fingerprints(self.model), before)
            self.assertFalse(list(directory.iterdir()))
            row, = train_series(self.encoder, stream, directory, recipe="combined")
            self.assertEqual(row["edition"]["recipe"], "combined")
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_matrix(directory / "1.safetensors", {**row["edition"], "recipe": "contrast"}, "alpha", "test")
        self.assertEqual(fingerprints(self.model), before)
