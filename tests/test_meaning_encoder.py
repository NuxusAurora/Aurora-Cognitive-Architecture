"""The optional feature extractor sees only independent utterances and never generates text."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from brain.meaning_encoder import ContextEncoder
from main import _personal, parser


class Tokens(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.prompts = []

        def tokenize(prompts, padding, truncation, return_tensors):
            self.assertEqual((padding, truncation, return_tensors), (True, False, "pt"))
            self.prompts.extend(prompts)
            width = max(map(len, prompts))
            ids = torch.tensor([[ord(c) % 31 + 1 for c in p] + [0] * (width - len(p)) for p in prompts])
            return Tokens(input_ids=ids, attention_mask=(ids != 0).long())

        def hidden(input_ids, attention_mask, use_cache, output_hidden_states):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual((use_cache, output_hidden_states), (False, True))
            # A padding position has a different representation from the last true token.
            summary = input_ids.cumsum(1).float()
            parts = torch.stack([summary, summary.new_ones(summary.shape) * 500, input_ids.float()], dim=2)
            states = [torch.zeros_like(parts) for _ in range(10)]
            states[-9], states[-2] = parts, parts.flip(2)
            return SimpleNamespace(hidden_states=states)

        config = SimpleNamespace(hidden_size=3, max_position_embeddings=512)
        self.model = SimpleNamespace(config=config, base_model=Mock(side_effect=hidden),
                                     generate=Mock(side_effect=AssertionError))
        self.backbone = SimpleNamespace(model=self.model, signature="local-v1", tokenizer=tokenize, device="cpu")

    def test_uneven_batches_use_the_last_real_token_and_no_label_prompt(self):
        encoder = ContextEncoder(self.backbone)
        self.assertEqual(encoder.encode([]).shape, (0, 6))
        batch = encoder.encode(["云", "重启这项已经测了", "云"])
        self.assertEqual(batch.shape, (3, 6))
        self.assertTrue(torch.equal(batch[[0]], encoder.encode(["云"])))
        self.assertTrue(torch.equal(batch[0], batch[2]))
        self.assertFalse(torch.equal(batch[0], batch[1]))
        self.assertTrue(torch.allclose(batch.norm(dim=1), torch.ones(3)))
        self.assertTrue(encoder.signature.endswith("local-v1"))
        self.assertEqual(self.prompts[1], self.prompts[0].replace("“”", "“云”"))
        self.assertNotRegex("".join(self.prompts), "下一步|进度|简短|详细|无关")
        self.model.generate.assert_not_called()
        with self.assertRaises(ValueError):
            encoder.encode(["山" * 512])
        self.assertEqual(self.model.base_model.call_count, 3)

    def test_context_and_local_answers_share_the_frozen_model(self):
        args = parser().parse_args(["chat", "--learn", "--personalize", "--offline", "--local-answers",
                                    "--semantics", "context"])
        with patch("brain.language.FrozenBackbone", return_value=self.backbone) as loaded, \
                patch("brain.backbone.FrozenBackbone", side_effect=AssertionError):
            session = _personal(args, SimpleNamespace(lease=None), None)
            self.assertIs(session.encoder.backbone, session.local_answers.language.backbone)
            self.assertFalse(session.local_answers.language.require_end)
            loaded.assert_called_once()
        args.discover = True
        with patch("brain.language.FrozenBackbone", return_value=self.backbone) as loaded:
            session = _personal(args, SimpleNamespace(lease=None), None)
            self.assertTrue(session.local_answers.language.require_end)
            self.assertIs(session.encoder.backbone, session.local_answers.language.backbone)
            loaded.assert_called_once()
        self.model.generate.assert_not_called()
