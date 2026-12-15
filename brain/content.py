"""A coordinate MLP for personal memory. No vocabulary of answers, ID table or ledger."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .associations import LinkQuestion, link_findings, portable_question
from .concept_paths import ConceptQuestion
from .content_codec import END, MAX_SYMBOLS, decode
from .encounters import EVENTS, verified_events
from .personal import PERSONAL_KEYS
from .preferences import DENSE_KEYS, PREFERENCES, QUALIFIERS, SERVICE_KEYS, qualified, requested_category
from .profiles import ProfileQuestion
from .routines import LIVE_KEYS, habit_findings, select_events


MIN_PROBABILITY = 0.85
_WIDTH = 256
DEFAULT_HIDDEN = 192


def coordinates(key, start, count):
    """Fixed bipolar features of the question key and byte position only."""
    prefix = ("aca-content-v1\0%s\0%s\0" % key).encode()
    raw = b"".join(hashlib.blake2b(prefix + i.to_bytes(4, "little"), digest_size=_WIDTH // 8).digest()
                   for i in range(start, start + count))
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(count, _WIDTH)
    return torch.from_numpy(bits).float().mul_(2).sub_(1)


class ContentReader:
    """Interpret a question only after choosing a local memory field."""

    def answer(self, text, *, key=None, concept_trace=None):
        question = portable_question(text)
        result = {"kind": "unknown", "route": "weights", "findings": []}
        if isinstance(question, ProfileQuestion):
            if key is not None:
                return result
            from .concept_queries import recall_profile
            return recall_profile(self, question, trace=concept_trace)
        if isinstance(question, (LinkQuestion, ConceptQuestion)):
            if key is None:
                if isinstance(question, ConceptQuestion):
                    from .concept_queries import concept_findings
                    result["findings"] = concept_findings(self, question, trace=concept_trace)
                else:
                    result["findings"] = link_findings(self, question)
                if result["findings"]:
                    result["kind"] = "answer"
            return result
        if not question or (key and (key.subject, key.relation) != (question.subject, question.relation)):
            return result
        address = (question.subject, question.relation)
        values = self.read(address) if address in self.keys else []
        if values is None:
            return result
        if question.relation == "习惯":
            events = [] if question.target else self.read((question.subject, "经历"))
            if events is not None:
                result["findings"] = list(habit_findings(question, values, events))
        else:
            if question.relation == "经历":
                values = select_events(text, values)
            category = requested_category(text) if question.relation == "喜欢" else ""
            if category:
                markers = self.read(QUALIFIERS) if address == PREFERENCES and QUALIFIERS in self.keys else []
                evidence = qualified(values, category, markers or [], question.target)
                values = [pair for pair in values if pair[0] in evidence]
            result["findings"] = [
                {"kind": "learned", "subject": question.subject, "relation": question.relation,
                 "value": value, "positive": positive}
                for value, positive in values if not question.target or value == question.target]
            if category:
                for finding in result["findings"]:
                    finding["qualifier"] = evidence[finding["value"]]
        if result["findings"]:
            result["kind"] = "answer"
        return result


class ContentNetwork(ContentReader, nn.Module):
    """One set of shared parameters predicts all fields, polarities, bytes and stops."""

    format = "aca-content-v1"

    def __init__(self, *, live=False, hidden_size=DEFAULT_HIDDEN, dense=False, service=False):
        super().__init__()
        self.dense = dense
        self.observe = None
        if service and not dense:
            raise ValueError("学习主体需要压缩编码。")
        self.keys = SERVICE_KEYS if service else DENSE_KEYS if dense else LIVE_KEYS if live else PERSONAL_KEYS
        rng = torch.Generator().manual_seed(1097)
        self.hidden = nn.Parameter(torch.randn(hidden_size, _WIDTH, generator=rng) / _WIDTH**0.5)
        self.offset = nn.Parameter(torch.zeros(hidden_size))
        self.output = nn.Parameter(torch.zeros(END + 1, hidden_size))
        self.bias = nn.Parameter(torch.zeros(END + 1))

    def forward(self, features, *, details=False):
        hidden = F.gelu(F.linear(features, self.hidden, self.offset))
        logits = F.linear(hidden, self.output, self.bias)
        return (logits, hidden) if details else logits

    def linked(self, cue):
        if not self.dense:
            return []
        events = self.read(EVENTS)
        if not events:
            return events
        symbols, _ = self.predict(cue)
        return verified_events(cue, events, symbols)

    def read(self, key):
        """Return an ordered list, [] for a learned empty field, None for invalid output."""
        return self.decode(key)[0]

    def decode(self, key):
        """The weakest symbol bounds the score for a complete field."""
        if key not in self.keys:
            return None, 0.0
        symbols, score = self.predict(key)
        return decode(symbols, self.dense), score

    @torch.inference_mode()
    def predict(self, key):
        """Read a complete target sequence. No text or label vocabulary is consulted."""
        symbols = []
        score = 1.0
        for start in range(0, MAX_SYMBOLS, 32):
            logits = self(coordinates(key, start, 32))
            confidence, tokens = logits.softmax(dim=-1).max(dim=-1)
            if self.observe is not None:
                self.observe(key, start, tokens, confidence)
            for token, probability in zip(tokens.tolist(), confidence.tolist()):
                if not probability >= MIN_PROBABILITY:
                    return None, 0.0
                score = min(score, probability)
                symbols.append(token)
                if token == END:
                    return symbols, score
        return None, 0.0


MAX_PAGES = 32


class PagedMemory(ContentReader, nn.Module):
    """All pages are local networks. Never return a partial timeline."""
    def __init__(self, pages):
        super().__init__()
        if not 1 <= len(pages) <= MAX_PAGES or pages[0].keys not in (LIVE_KEYS, DENSE_KEYS, SERVICE_KEYS):
            raise ValueError("不支持的记忆分段。")
        self.dense = pages[0].dense
        self.keys = pages[0].keys
        if any(page.keys != self.keys for page in pages):
            raise ValueError("不能混用不同编码的记忆分段。")
        self.format = "aca-content-v3" if self.dense else "aca-content-v2"
        if self.keys == SERVICE_KEYS:
            self.format = "aca-content-v4"
        self.pages = nn.ModuleList(pages)

    def read(self, key):
        values = []
        for page in self.pages:
            part = page.read(key)
            if part is None:
                return None
            values.extend(part)
        return values

    def linked(self, cue):
        events = []
        for page in self.pages:
            part = page.linked(cue)
            if part is None:
                return None
            events.extend(part)
        return events
