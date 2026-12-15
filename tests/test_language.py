"""Language generation has no state handles or access to previous turns."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from brain.language import FrozenLanguage, PublicLanguage
from brain.session import ChatSession, display
from main import parser, run


class LanguageTests(unittest.TestCase):
    def test_complete_local_answer_requires_real_stop_within_context_and_leaves_raw_generation_unchanged(self):
        tokenizer = Mock(pad_token_id=0, bos_token_id=1)
        tokenizer.apply_chat_template.return_value = torch.tensor([[1, 8]])
        tokenizer.decode.return_value = "答完了。"
        model = Mock()
        model.config.max_position_embeddings = 512
        model.generation_config.eos_token_id = [2, 3]
        model.generate.return_value = torch.tensor([[1, 8] + [6] * 147 + [3]])
        encoder = SimpleNamespace(model=model, tokenizer=tokenizer, signature="original", device="cpu")
        with patch("brain.language.FrozenBackbone", return_value=encoder):
            public = PublicLanguage("local", require_end=True)
            self.assertEqual(public("这个问题"), "答完了。")
            self.assertEqual(public.signature, "original")
            self.assertEqual(model.generate.call_args.kwargs["generation_config"].max_new_tokens, 192)
            self.assertEqual(tokenizer.apply_chat_template.call_args.args[0][0]["content"],
                             PublicLanguage.instruction + "这个问题")
            model.generate.return_value = torch.tensor([[1, 8, 6, 4]])
            model.config.max_position_embeddings = 4
            with self.assertRaisesRegex(ValueError, "完整"):
                public("新的问题")
            self.assertEqual(model.generate.call_args.kwargs["generation_config"].max_new_tokens, 2)
            model.config.max_position_embeddings = 512
            self.assertEqual(FrozenLanguage("local")("原入口")["text"], "答完了。")
            self.assertEqual(model.generate.call_args.kwargs["generation_config"].max_new_tokens, 128)
            model.generation_config.eos_token_id = 4
            self.assertEqual(public("有效停止"), "答完了。")

    def test_only_current_prompt_and_own_model_are_used(self):
        tokenizer = Mock(pad_token_id=0, bos_token_id=1)
        tokenizer.apply_chat_template.return_value = torch.tensor([[1, 8]])
        tokenizer.decode.return_value = " 文本 "
        model = Mock()
        model.config.max_position_embeddings = 512
        model.generation_config.eos_token_id = 2
        model.generate.return_value = torch.tensor([[1, 8, 6, 2]])
        encoder = SimpleNamespace(model=model, tokenizer=tokenizer, signature="separate", device="cpu")
        with patch("brain.language.FrozenBackbone", return_value=encoder) as load:
            language = FrozenLanguage("language-dir", "cpu")
            with self.assertRaises(ValueError):
                language(" ")
            load.assert_not_called()
            language("上一句")
            self.assertEqual(language("本次问题"), {"text": "文本", "signature": "separate"})
            load.assert_called_once_with("language-dir", "cpu")
        self.assertEqual(tokenizer.apply_chat_template.call_args.args[0], [{"role": "user", "content": "本次问题"}])
        self.assertEqual(tokenizer.decode.call_args.args[0].tolist(), [6, 2])
        self.assertFalse(model.generate.call_args.kwargs["generation_config"].do_sample)

    def test_language_cli_does_not_create_or_load_memory(self):
        args = parser().parse_args(["--state", "unused", "language", "两加三"])
        with patch("brain.language.FrozenLanguage") as language, patch("main.emit") as emit, \
             patch("brain.runtime.open_brain", side_effect=AssertionError), \
             patch("brain.backbone.FrozenBackbone", side_effect=AssertionError):
            self.assertEqual(run(args), 0)
            language.return_value.assert_called_once_with("两加三")
            emit.assert_called_once_with(language.return_value.return_value)

    def test_chat_language_is_opt_in_and_cannot_consume_memory_or_a_clarification(self):
        language = Mock(return_value={"text": "我喜欢蓝色。", "signature": "independent"})
        session = ChatSession(None, None, None, clarify=True, language=language)
        session.pending = pending = object()
        result = session.handle("/语言 我喜欢红色。")
        self.assertEqual(result["event"], "language")
        self.assertEqual(display(result), "我喜欢蓝色。")
        language.assert_called_once_with("我喜欢红色。")
        self.assertEqual(session.writes, 0)
        self.assertIs(session.pending, pending)
        self.assertEqual(session.handle("/语言")["event"], "help")
        self.assertIs(session.pending, pending)
        language.side_effect = OSError("未找到本地底座")
        self.assertEqual(session.handle("/语言 你好")["event"], "language_error")
        self.assertIs(session.pending, pending)
        self.assertEqual(session.writes, 0)
        self.assertEqual(session.handle("/取消")["event"], "cancelled")
        self.assertIsNone(session.pending)
        self.assertEqual(language.call_count, 2)
