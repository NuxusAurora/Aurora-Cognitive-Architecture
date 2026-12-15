"""Frozen v0.3 controls against the pre-personalization conversation."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.observations import observations


QUESTION = "解释一下什么是递归？"
CORE = "递归是函数调用自身。必须有终止条件。"
EXAMPLE = "例如，阶乘可以用更小的阶乘来计算。"
COMPLETE = CORE + EXAMPLE


class Clock:
    def __init__(self):
        self.now = datetime(2026, 6, 1, 12, tzinfo=timezone.utc).timestamp()

    def __call__(self):
        return self.now

    def advance(self, *, days=0, seconds=0):
        self.now += days * 86400 + seconds


class Provider:
    def __init__(self, answer=COMPLETE):
        self.answer = answer
        self.requests = []

    def __call__(self, question):
        self.requests.append(question)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def version(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def observe(session, line, path, provider):
    before = version(path)
    start = len(provider.requests)
    result = session.handle(line)
    return (result["event"], display(result), list(provider.requests[start:]),
            before, version(path), result.get("decision"))


class Baseline(unittest.TestCase):
    def test_recall_alone_does_not_change_the_displayed_answer(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            for actor, preference in enumerate(("简短回答", "详细回答", "")):
                path = Path(root) / str(actor)
                store = LiveWeights(path, "control")
                if preference:
                    self.assertEqual(LearningSession(store).handle("我喜欢" + preference)["event"], "learned")
                provider = Provider()
                session = LearningSession(store, provider)
                values = session.handle("我喜欢什么？")["result"]["findings"]
                self.assertEqual([v["value"] for v in values], [preference] if preference else [])
                for turn in ("", "这次赶时间，只给结论。"):
                    if turn:
                        self.assertEqual(session.handle(turn)["event"], "ignored")
                    digest = version(path)
                    self.assertEqual(observe(session, QUESTION, path, provider),
                                     ("gpt", "GPT　" + COMPLETE, [QUESTION], digest, digest, None))
                self.assertEqual(LearningSession(store).handle(QUESTION)["result"]["kind"], "unknown")
        self.assertFalse(observations("我喜欢简短回答，但讨论架构时我需要详细解释。"))
