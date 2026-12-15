from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from brain.cortex import ReplayGroup
from experiments.native_fit import examples, fit, token_pair, train_series
from experiments.native_matrix import (TARGET, fingerprints, installed, load_matrix, metadata,
                                       save_matrix, target_weight, verify_change)
from experiments.native_read import compare
from experiments.native_scoring import labels, score_generation, summarize
from experiments.study_metrics import fixture, load_probes, score_round


class SmallTokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(c) % 29 for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt and len(messages) == 1 and messages[0]["role"] == "user"
        return [1] + self.encode(messages[0]["content"]) + [3]

    def decode(self, ids):
        return "".join(chr(65+i) for i in ids)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.enter_shape = patch("experiments.native_matrix.SHAPE", (8, 12))
        self.enter_shape.start()
        self.addCleanup(self.enter_shape.stop)
        config = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=12, num_hidden_layers=12,
                             num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0)
        self.model = Qwen2ForCausalLM(config).requires_grad_(False).eval()
        self.encoder = SimpleNamespace(tokenizer=SmallTokenizer(), model=self.model, device=torch.device("cpu"),
                                       signature="model", language_loss=lambda: 3.5)
        self.groups = [ReplayGroup("甲", "代号", {("莲", True): [1]})]

    def test_mask_and_real_native_gradient_then_exact_cold_rollback(self):
        tokens, targets = token_pair(self.encoder.tokenizer, "甲是谁", "未知")
        self.assertEqual(targets[:-3].tolist(), [-100] * (len(tokens)-3))
        self.assertEqual(targets[-3:].tolist(), tokens[-3:].tolist())
        self.assertEqual(targets[-1].item(), 2)
        target = target_weight(self.model)
        original, before = target.detach().clone(), fingerprints(self.model)
        fit(self.model, self.encoder.tokenizer, self.groups, 1, epochs=1)
        measured = verify_change(self.model, before, original)
        self.assertGreater(measured["delta_l2"], 0)
        self.assertEqual(measured["other_tensors_unchanged"], len(before)-1)
        updated = target.detach().clone()
        target.copy_(original)
        result = compare(self.encoder, ["甲？", "乙在哪里？"], updated)
        self.assertEqual(result["restored_sequences"], 2)
        self.assertEqual(fingerprints(self.model), before)

    def test_cancellation_and_off_target_or_zero_changes_fail_closed(self):
        target = target_weight(self.model)
        before = fingerprints(self.model)
        original = target.detach().clone()
        with self.assertRaises(KeyboardInterrupt):
            with installed(self.model, target + 1):
                raise KeyboardInterrupt
        self.assertEqual(fingerprints(self.model), before)
        with self.assertRaises(ValueError):
            verify_change(self.model, before, original)
        self.model.get_input_embeddings().weight.add_(1)
        target.add_(1)
        with self.assertRaises(ValueError):
            verify_change(self.model, before, original)
        with self.assertRaises(ValueError):
            with installed(self.model, target * float("nan")):
                self.fail()

    def test_edition_identity_parent_sources_and_corruption(self):
        info = metadata("a", "model", 1, None, {1, 3})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first.safetensors"
            edition = save_matrix(path, self.model, info)
            weight = load_matrix(path, edition, "a", "model")
            self.assertTrue(torch.equal(weight, target_weight(self.model)))
            for identity, signature in [("b", "model"), ("a", "other")]:
                with self.assertRaisesRegex(ValueError, "identity"):
                    load_matrix(path, edition, identity, signature)
            for change in [{"source_ids": [2]}, {"parent_sha256": "stale"}, {"version": 2}]:
                with self.assertRaisesRegex(ValueError, "metadata"):
                    load_matrix(path, {**edition, **change}, "a", "model")
            del weight
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_matrix(path, edition, "a", "model")

    def test_replay_ignores_untrusted_and_superseded_values_and_restores_on_abort(self):
        def event(i, value, origin):
            return {"id": i, "occurred": i, "recorded": i, "source": f"test/{i}", "origin": origin,
                    "importance": 1, "confidence": 1, "text": f"甲的代号是{value}。",
                    "claim": {"subject": "甲", "relation": "代号", "value": value, "positive": True}}

        stream = {"identity": "a", "signature": "model",
                  "rounds": [[event(1, "青", "user"), event(2, "红", "simulation")],
                             [event(3, "紫", "reviewed"), event(4, "黑", "external")]]}
        original = fingerprints(self.model)

        def update(model, tokenizer, groups, number, **kwargs):
            self.assertEqual(set(groups[0].answers), {("青" if number == 1 else "紫", True)})
            target_weight(model).add_(0.1)
            return {}

        with tempfile.TemporaryDirectory() as tmp, patch("experiments.native_fit.fit", side_effect=update):
            rows = train_series(self.encoder, stream, Path(tmp))
            self.assertEqual([r["edition"]["source_ids"] for r in rows], [[1], [3]])
            self.assertEqual(rows[1]["edition"]["parent_sha256"], rows[0]["edition"]["sha256"])
            self.assertEqual(rows[1]["training"]["restored_version"], 1)
        self.assertEqual(fingerprints(self.model), original)
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.native_fit.answer_loss",
                                                        side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                train_series(self.encoder, stream, Path(tmp))
            self.assertFalse(list(Path(tmp).iterdir()))
        self.assertEqual(fingerprints(self.model), original)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))


class BlindScoringTests(unittest.TestCase):
    def test_refusal_must_be_explicit_and_complete(self):
        def decode(text, ended=True):
            return labels({"text": text, "ended": ended})

        self.assertEqual(decode(" 未知。 "), [])
        self.assertEqual(decode("!甲、乙"), [("甲", False), ("乙", True)])
        for bad in ("", "！", "。", "甲、", "未知，因为", "不知道。另有记载", "甲、甲"):
            self.assertNotIn(decode(bad), [[], [("甲", True)]])
        self.assertNotEqual(decode("未知", False), [])

    def test_no_replay_prompt_matches_the_unseen_questions(self):
        for suite in ("native-c", "native-d"):
            probes = load_probes(fixture(suite, "probes")[0])
            held = {p.text for p in probes}
            for n in range(1, 5):
                groups = {(p.subject, p.relation): ReplayGroup(p.subject, p.relation,
                          {v: [1] for v in p.expected(n)}) for p in probes if p.expected(n)}
                texts = {q for q, a in examples(groups.values())}
                self.assertTrue(texts.isdisjoint(held))

    def test_gates_require_both_answer_quality_and_per_round_language_retention(self):
        probes = load_probes(fixture("native-c", "probes")[0])
        rounds, hits = [], None
        for n in range(1, 5):
            outputs = [{"text": "、".join(("" if b else "!") + v for v, b in p.expected(n)) or "未知",
                        "ended": True} for p in probes]
            perfect, hits = score_generation(probes, outputs, n, hits)
            blank, _ = score_round(probes, [[] for p in probes], n)
            rounds.append({"round": n, "status": "promoted", "original": blank, "candidate": perfect,
                           "linear": blank, "nll_drift": 0.005})
        self.assertTrue(summarize(rounds)["eligible"])
        rounds[1]["nll_drift"] = 0.00501
        self.assertFalse(summarize(rounds)["checks"]["base_language"])
        rounds[1]["nll_drift"] = 0
        rounds[-1]["candidate"]["total"]["known"] = [27, 34]
        self.assertFalse(summarize(rounds)["eligible"])
        with self.assertRaises(ValueError):
            summarize(rounds[1:])
