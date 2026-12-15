import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from codex_qa import ask_codex
from main import parser, run


def stream(*events):
    return "\n".join(json.dumps(event) for event in events)


FINAL = {"type": "item.completed", "item": {"type": "agent_message", "phase": "final_answer", "text": "42"}}
DONE = {"type": "turn.completed"}


class CodexTests(unittest.TestCase):
    def test_single_question_uses_stdin_and_a_disposable_directory(self):
        prompt = '--help "你好" & echo 42'

        def invoke(argv, **kwargs):
            self.assertEqual(argv[1], "exec")
            self.assertEqual(argv[-1], "-")
            self.assertNotIn(prompt, argv)
            self.assertFalse(kwargs.get("shell"))
            self.assertEqual(kwargs["input"], prompt)
            self.assertEqual(kwargs["encoding"], "utf-8")
            self.assertGreater(kwargs["timeout"], 0)
            self.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
            self.assertNotIn("CODEX_THREAD_ID", kwargs["env"])
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotIn("ACA_MODEL_DIR", kwargs["env"])
            for flag in ("--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "--json"):
                self.assertIn(flag, argv)
            self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
            for feature in ("shell_tool", "multi_agent", "apps", "plugins", "hooks", "view_image"):
                self.assertEqual(argv[argv.index(feature) - 1], "--disable")
            self.assertIn("project_doc_max_bytes=0", argv)
            self.assertIn('web_search="disabled"', argv)
            comment = {"type": "item.completed", "item": {"type": "agent_message", "phase": "commentary",
                                                          "text": "中间消息"}}
            notice = {"type": "item.completed", "item": {"type": "error", "message": "CLI notice"}}
            return subprocess.CompletedProcess(argv, 0, stream(notice, comment, FINAL, DONE))

        with patch.dict(os.environ, CODEX_THREAD_ID="local", OPENAI_API_KEY="private", ACA_MODEL_DIR="here"), \
             patch("codex_qa.subprocess.run", side_effect=invoke) as call:
            self.assertEqual(ask_codex(prompt), "42")
            self.assertFalse(Path(call.call_args.kwargs["cwd"]).exists())

    def test_failed_or_partial_turns_never_return_diagnostics_or_partial_output(self):
        tool = {"type": "item.completed", "item": {"type": "command_execution", "command": "secret"}}
        for status, data in ((0, ""), (0, "secret"), (0, "null"), (1, stream(FINAL, DONE)),
                             (0, stream(FINAL)), (0, stream(tool, FINAL, DONE)),
                             (0, stream({"type": "turn.failed"}, DONE)), (0, stream(DONE))):
            with self.subTest(status=status, data=data), \
                 patch("codex_qa.subprocess.run", return_value=subprocess.CompletedProcess([], status, data)):
                with self.assertRaises(RuntimeError) as failure:
                    ask_codex("secret")
                self.assertNotIn("secret", str(failure.exception))

    def test_unavailable_timeout_and_cleanup(self):
        for error in (FileNotFoundError("secret"), OSError("secret"), subprocess.TimeoutExpired("secret", 5)):
            with patch("codex_qa.subprocess.run", side_effect=error) as call:
                with self.assertRaises(RuntimeError) as failure:
                    ask_codex("secret")
                self.assertIn("Codex", str(failure.exception))
                self.assertNotIn("secret", str(failure.exception))
                self.assertFalse(Path(call.call_args.kwargs["cwd"]).exists())
        with patch("codex_qa.subprocess.run") as call, self.assertRaises(ValueError):
            ask_codex("  ")
        call.assert_not_called()

    def test_cli_bypasses_memory_and_the_local_encoder(self):
        args = parser().parse_args(["--state", "unused", "gpt", "6 × 7？"])
        with patch("codex_qa.ask_codex", return_value="42") as codex, patch("main.emit") as emit, \
             patch("brain.runtime.open_brain", side_effect=AssertionError), \
             patch("brain.backbone.FrozenBackbone", side_effect=AssertionError):
            self.assertEqual(run(args), 0)
        codex.assert_called_once_with("6 × 7？")
        emit.assert_called_once_with({"event": "gpt", "provider": "codex", "message": "42"})
