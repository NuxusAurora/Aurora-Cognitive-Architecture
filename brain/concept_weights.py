"""Read-only neural concept snapshot. No examples, clustering, trainer or content reader."""
from safetensors import SafetensorError, safe_open
import torch
from torch import nn
from torch.nn import functional as F

from .concept_paths import MAX_DEPTH, MAX_WORKS, concept_question, path_finding, resolve
from .concept_symbols import (CHECK_BITS, END, HIDDEN_SIZES, LIMIT, MIN_CONFIDENCE, WIDTH,
                              check_targets, decode_names, feature_inputs, letter_inputs)
from .personal import question_line


PREFIX = "concepts.v1."


class ConceptNetwork(nn.Module):
    """Shared hidden layer, binary membership at each depth and a separate name decoder."""

    format = "aca-concepts-v1"

    def __init__(self, depth, works, hidden):
        super().__init__()
        if not (1 <= depth <= MAX_DEPTH and 3 <= works <= MAX_WORKS and hidden in HIDDEN_SIZES):
            raise ValueError("无效的概念层数、作品数或隐藏层宽度。")
        rng = torch.Generator().manual_seed(1097)
        self.hidden = nn.Parameter(torch.randn(hidden, WIDTH, generator=rng) / WIDTH**0.5)
        self.offset = nn.Parameter(torch.zeros(hidden))
        self.members = nn.Parameter(torch.zeros(depth, works, 2, hidden))
        self.member_bias = nn.Parameter(torch.zeros(depth, works, 2))
        self.check = nn.Parameter(torch.zeros(CHECK_BITS, 2, hidden))
        self.check_bias = nn.Parameter(torch.zeros(CHECK_BITS, 2))
        self.letters = nn.Parameter(torch.zeros(END + 1, hidden))
        self.letter_bias = nn.Parameter(torch.zeros(END + 1))

    def encode(self, inputs):
        return F.gelu(F.linear(inputs, self.hidden, self.offset))

    def forward(self, inputs):
        h = self.encode(inputs)
        members = F.linear(h, self.members.flatten(0, 2), self.member_bias.flatten())
        checks = F.linear(h, self.check.flatten(0, 1), self.check_bias.flatten())
        return members.view(-1, *self.member_bias.shape), checks.view(-1, CHECK_BITS, 2), h

    def spell(self, inputs):
        return F.linear(self.encode(inputs), self.letters, self.letter_bias)

    def names(self, *, trace=None):
        return decode_names(self.spell, self.members.shape[1], trace=trace)

    @torch.inference_mode()
    def predict(self, features, names, *, trace=None):
        """One independent prediction per feature, with a fail-closed path consistency check."""
        scores, checks, _ = self(feature_inputs(features))
        confidence, membership = scores.softmax(-1).max(-1)
        certainty, bits = checks.softmax(-1).max(-1)
        expected = check_targets(features)
        verified = ((certainty >= MIN_CONFIDENCE) & (bits == expected)).all(1)
        votes = {}
        if trace is not None:
            trace.update(features=list(features), names=names, checks=[])
        for i, feature in enumerate(features):
            if trace is not None:
                trace["checks"].append({"feature": feature, "recognized": bool(verified[i]),
                                        "bit_errors": int((bits[i] != expected[i]).sum()),
                                        "check_min": float(certainty[i].min()),
                                        "membership_min": float(confidence[i].min())})
            if not verified[i]:
                votes[feature] = ()
                continue
            if not (confidence[i] >= MIN_CONFIDENCE).all():
                if trace is not None:
                    trace["stop"] = "unreliable_membership"
                return None
            path = []
            for depth, mask in enumerate(membership[i].tolist()):
                group = tuple(name for name, present in zip(names, mask) if present)
                if not group:
                    continue
                if (len(group) < 3 or len(group) >= len(names) or len(path) != depth
                        or (path and not set(group) < set(path[-1]))):
                    if trace is not None:
                        trace["stop"] = "invalid_path"
                    return None
                path.append(group)
            if not path:
                if trace is not None:
                    trace["stop"] = "invalid_path"
                return None
            votes[feature] = tuple(path)
        return votes

    @torch.inference_mode()
    def answer(self, text, *, trace=None):
        question = concept_question(question_line(text))
        result = {"kind": "unknown", "route": "concept_weights", "findings": []}
        if not question or not question.features:
            if trace is not None:
                trace["stop"] = "explicit_features_required"
            return result
        names = self.names(trace=trace.setdefault("spelling", {}) if trace is not None else None)
        if names is None or question.target in names:
            if trace is not None:
                trace["stop"] = "unreliable_names" if names is None else "training_title"
            return result
        votes = self.predict(sorted(set(question.features)), names, trace=trace)
        if votes is not None:
            path = resolve(votes, trace=trace)
            if path:
                matched = [f for f, vote in votes.items() if vote]
                result.update(kind="answer", findings=[path_finding(question.target, path, matched)])
        return result


def load_concepts(path):
    """Infer dimensions from the learned output layer, before allocating the network."""
    try:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            names = set(file.keys())
            key = PREFIX + "members"
            if key not in names or file.metadata() is not None:
                raise ValueError("请指定独立的概念权重文件。")
            shape = file.get_slice(key).get_shape()
            if len(shape) != 4:
                raise ValueError("无效的概念读出形状。")
            model = ConceptNetwork(shape[0], shape[1], shape[-1])
            expected = {PREFIX + k: v for k, v in model.state_dict().items()}
            if set(expected) != names:
                raise ValueError("概念权重不完整或带有附加数据。")
            for name, target in expected.items():
                if list(target.shape) != file.get_slice(name).get_shape():
                    raise ValueError("概念权重形状不匹配。")
                param = file.get_tensor(name)
                if param.dtype != torch.float16 or not torch.isfinite(param).all():
                    raise ValueError("无效的概念参数。")
                target.copy_(param)
    except SafetensorError as exc:
        raise ValueError("无法解析概念权重文件。") from exc
    return model.eval()
