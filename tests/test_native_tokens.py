"""Native tied-row editing, isolation, replay purity and parent rollback."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from brain.cortex import ReplayGroup
from experiments.native_fit import train_series
from experiments.native_matrix import (BOUNDED, EXPANDED, FIELDS, MATCHED, REDUCED, ROW_RECIPE, TokenRows,
                                       embedding_weight, fingerprints, installed, load_matrix, metadata,
                                       save_matrix, verify_change)
from experiments.native_tokens import CONTEXT_RMS, change_limits, constrain, fit_rows, select_rows, tied_loss
from experiments.plasticity import row_study
from experiments.study_metrics import PLASTICITY_SUITES, fixture, load_probes
from experiments.token_replay import replay_pools
from test_native import SmallTokenizer


class SparseTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        shape = patch("experiments.native_matrix.VOCAB_SHAPE", (32, 8))
        shape.start()
        self.addCleanup(shape.stop)
        cfg = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=12, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                          bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True)
        self.model = Qwen2ForCausalLM(cfg).requires_grad_(False).eval()
        self.w = embedding_weight(self.model)
        self.original = self.w.clone()
        self.t = SmallTokenizer()

    def test_sliced_gradient_matches_direct_full_tied_parameter_gradient(self):
        indices = torch.tensor([2, 4, 8])
        master = (self.w[indices] + .05).requires_grad_()
        mapping = torch.full((32,), -1)
        mapping[indices] = torch.arange(3)
        inputs = torch.tensor([[1, 4, 7], [1, 8, 8]])
        labels = torch.tensor([[-100, 8, 2], [-100, 11, 2]])
        loss = tied_loss(self.model, self.w, indices, master, mapping, inputs, labels)
        loss.backward()
        self.assertTrue(torch.equal(self.w, self.original))
        self.w[indices] = master.detach()
        self.w.requires_grad_(True)
        logits = self.model(input_ids=inputs, use_cache=False).logits
        direct = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        direct.backward()
        torch.testing.assert_close(loss, direct)
        torch.testing.assert_close(master.grad, self.w.grad[indices])

    def test_bounds_and_common_tokens_do_not_disable_name_discrimination(self):
        groups = [ReplayGroup("春雷", "喜欢", {("金鱼", False): [1]})]
        self.assertEqual(select_rows(self.t, groups, set(range(32))), sorted(set(self.t.encode("春雷"))))
        changed = self.original + torch.randn_like(self.w)
        constrain(changed, self.original, torch.eye(8)[:3])
        torch.testing.assert_close(changed[:, :3], self.original[:, :3])
        self.assertLessEqual(float((changed - self.original).square().mean(1).sqrt().max()), .008001)

    def test_same_native_table_changed_only_on_selected_rows(self):
        before = fingerprints(self.model)
        inputs = torch.tensor([[1, 4, 7]])
        targets = torch.tensor([[-100, 8, 2]])
        with patch("experiments.native_tokens.replay_batches", return_value=[(inputs, targets, 0)]), \
             patch("experiments.native_tokens.select_rows", return_value=[2, 4, 8]):
            ids, metrics = fit_rows(self.model, self.t, [], 1, self.original, (set(), torch.eye(8)[:1]))
        self.assertEqual(metrics["answer_tokens"], 2)
        self.assertIs(self.model.lm_head.weight, self.w)
        verify_change(self.model, before, self.original, allowed_rows=ids)
        self.w[12].add_(1)
        with self.assertRaisesRegex(ValueError, "outside"):
            verify_change(self.model, before, self.original, allowed_rows=ids)

    def test_answer_only_bound_is_relative_to_base_and_never_changes_name_rows(self):
        tokenizer = SimpleNamespace(encode=lambda word, **kw: {"甲": [3], "乙": [4]}.get(word, [1]))
        groups = [ReplayGroup("甲", "代号", {("乙", True): [1]})]
        rows = torch.tensor([1, 3, 4])
        limits = change_limits(tokenizer, groups, rows)
        base = self.original[rows]
        candidate = base + 1
        constrain(candidate, base, torch.eye(8)[:1], limits)
        sizes = (candidate - base).square().mean(1).sqrt()
        torch.testing.assert_close(sizes, torch.tensor([.008, .008, .005]))
        candidate.add_(1)
        constrain(candidate, base, torch.eye(8)[:1], limits)
        torch.testing.assert_close((candidate - base).square().mean(1).sqrt(), sizes)

    def test_field_aliases_obey_locks_and_position_limits_use_unprefixed_values(self):
        ids = {"甲": [3], "代号": [4], "呼号": [5], "!乙丙": [6, 7, 8], "乙丙": [7, 8]}
        tokenizer = SimpleNamespace(encode=lambda text, **kw: ids.get(text, [1]))
        group = ReplayGroup("甲", "代号", {("乙丙", False): [1]})
        self.assertNotIn(4, select_rows(tokenizer, [group], set()))
        rows = select_rows(tokenizer, [group], {3, 5, 6}, include_fields=True)
        self.assertEqual(rows, [1, 3, 4, 7, 8])
        limits = change_limits(tokenizer, [group], torch.tensor(rows), by_position=True)
        torch.testing.assert_close(limits.flatten(), torch.tensor([.008, .008, CONTEXT_RMS, .005, CONTEXT_RMS]))
        reduced = change_limits(tokenizer, [group], torch.tensor(rows), by_position=True, reduced=True)
        torch.testing.assert_close(reduced.flatten(), torch.tensor([.008, .008, .0035, .0045, .0035]))

    def test_refusal_weight_covers_its_stop_but_not_a_longer_answer(self):
        rows = torch.tensor([4, 8])
        mapping = torch.full((32,), -1)
        mapping[rows] = torch.arange(2)
        x = torch.tensor([[1, 7, 8], [1, 8, 4]])
        y = torch.tensor([[-100, 8, 2], [8, 4, 2]])
        loss = tied_loss(self.model, self.w, rows, self.w[rows], mapping, x, y, unknown_id=8)
        full = self.model(input_ids=x, use_cache=False).logits
        individual = F.cross_entropy(full[y != -100], y[y != -100], reduction="none")
        expected = (.65 * individual[:2].sum() + individual[2:].sum()) / (2 * .65 + 3)
        torch.testing.assert_close(loss, expected)

    def test_reject_duplicate_out_of_range_nonfinite_or_untied_rows(self):
        for ids in ([1, 1], [-1], [32], [2, 1], []):
            with self.assertRaises(ValueError):
                with installed(self.model, TokenRows(torch.tensor(ids), torch.ones(len(ids), 8))):
                    self.fail()
        with self.assertRaises(ValueError):
            TokenRows(torch.tensor([1]), torch.full((1, 8), float("nan"))).validate()
        self.model.lm_head.weight = torch.nn.Parameter(self.w.clone(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "tied"):
            embedding_weight(self.model)

    def test_standalone_sparse_versions_and_rollback_clear_child_only_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.safetensors"
            info = metadata("a", "model", 1, None, {2}, recipe=ROW_RECIPE)
            self.w[4].add_(.1)
            first = self.w.clone()
            edition = save_matrix(path, self.model, info, original=self.original)
            rows = load_matrix(path, edition, "a", "model")
            self.assertEqual(rows.indices.tolist(), [4])
            with self.assertRaisesRegex(ValueError, "identity"):
                load_matrix(path, edition, "b", "model")
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_matrix(path, {**edition, "source_ids": [5]}, "a", "model")
            self.w[9].add_(.2)
            second = self.w.clone()
            with self.assertRaises(KeyboardInterrupt):
                with installed(self.model, rows, backbone=self.original):
                    self.assertTrue(torch.equal(self.w, first))
                    raise KeyboardInterrupt
            self.assertTrue(torch.equal(self.w, second))
            self.w.copy_(self.original)
            with installed(self.model, rows):
                self.assertTrue(torch.equal(self.w, first))
            self.assertTrue(torch.equal(self.w, self.original))

    def test_series_restores_on_interrupt_after_mutation(self):
        event = {"id": 1, "occurred": 1, "recorded": 1, "source": "test", "origin": "user",
                 "importance": 1, "confidence": 1, "text": "云海的代号是岚。",
                 "claim": {"subject": "云海", "relation": "代号", "value": "岚", "positive": True}}
        stream = {"identity": "a", "signature": "model", "rounds": [[event]]}
        encoder = SimpleNamespace(model=self.model, tokenizer=self.t, signature="model")

        def interrupt(*args, **kwargs):
            self.w[4].add_(.1)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as folder, patch("experiments.native_fit.calibrate"), \
             patch("experiments.native_fit.fit_rows", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                train_series(encoder, stream, Path(folder), recipe=ROW_RECIPE)
            self.assertTrue(torch.equal(self.w, self.original))
            self.assertFalse(list(Path(folder).iterdir()))


class ReplayPurityTests(unittest.TestCase):
    def test_each_recipe_keeps_its_original_confirmation_pair(self):
        for key, recipe, pair in [("tokens", ROW_RECIPE, "ef"), ("bounded", BOUNDED, "gh"),
                                  ("matched", MATCHED, "ij"), ("fields", FIELDS, "kl"),
                                  ("expanded", EXPANDED, "mn"), ("reduced", REDUCED, "op")]:
            self.assertEqual(row_study(SimpleNamespace(**{key: "development"})), (recipe, "cd"))
            self.assertEqual(row_study(SimpleNamespace(**{key: "confirm"})), (recipe, pair))
        self.assertEqual(row_study(SimpleNamespace(fields="ij")), (FIELDS, "ij"))
        self.assertEqual(row_study(SimpleNamespace(expanded="kl")), (EXPANDED, "kl"))
        self.assertEqual(row_study(SimpleNamespace(reduced="mn")), (REDUCED, "mn"))
        self.assertEqual(row_study(SimpleNamespace()), (None, "cd"))

    def test_matched_recipe_changes_only_unfamiliar_field_phrasings(self):
        groups = [ReplayGroup("山岚", "代号", {("梅", True): [1]}),
                  ReplayGroup("远川", "驻地", {("溪谷", True): [2]})]
        original = replay_pools(groups)
        matched = replay_pools(groups, matched=True)
        self.assertEqual(original[:3], matched[:3])
        self.assertEqual(len(original[3]), len(matched[3]))
        self.assertIn(("查询山岚的呼号。", "梅"), matched[0])
        self.assertIn(("关于山岚，请给出代号。", "梅"), matched[0])
        self.assertIn(("查询山岚的生日。", "未知"), matched[3])
        self.assertIn(("关于山岚，请给出生日。", "未知"), matched[3])
        old = ("能告诉我山岚对应的生日吗？", "未知")
        self.assertIn(old, original[3])
        self.assertNotIn(old, matched[3])

    def test_expansion_is_shared_across_subjects_and_does_not_change_labels(self):
        groups = [ReplayGroup("山岚", "代号", {("梅", True): [1]}),
                  ReplayGroup("远川", "驻地", {("溪谷", True): [2]})]
        before = replay_pools(groups, matched=True)
        after = replay_pools(groups, matched=True, expanded=True)
        for small, large in zip(before[:3], after[:3], strict=True):
            self.assertLess(set(small), set(large))
        self.assertEqual(before[3], after[3])
        for subject, target, pool in [("山岚", "梅", after[0]), ("远川", "未知", after[1]),
                                      ("远途访客", "未知", after[2])]:
            self.assertIn((f"能否列出{subject}的联络编号？", target), pool)

    def test_no_holdout_questions_or_conflicting_training_labels(self):
        for suite in PLASTICITY_SUITES:
            if not suite.startswith("native-"):
                continue
            probes = load_probes(fixture(suite, "probes")[0])
            held = {p.text for p in probes}
            unfamiliar = {p.subject for p in probes if p.unknown_type == "unseen_person"}
            for number in range(1, 5):
                groups = {(p.subject, p.relation): ReplayGroup(p.subject, p.relation,
                          {v: [1] for v in p.expected(number)}) for p in probes if p.expected(number)}
                for matched, expanded in ((False, False), (True, False), (True, True)):
                    positives, *negatives = replay_pools(groups.values(), matched=matched, expanded=expanded)
                    known = {q for q, _ in positives}
                    unknown = {q for pool in negatives for q, _ in pool}
                    self.assertTrue(known.isdisjoint(unknown))
                    self.assertFalse((known | unknown) & held, suite)
                    for name in unfamiliar:
                        self.assertFalse(any(name in question for question in known | unknown), (suite, name))
