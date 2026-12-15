"""Read a predictive dictionary learned from observations. No episode or grouping code."""
from typing import NamedTuple

from safetensors import SafetensorError, safe_open
import torch
from torch import nn
from torch.nn import functional as F

from .concept_paths import MAX_DEPTH, MAX_WORKS, concept_question, path_finding
from .concept_symbols import (CHECK_BITS, END, HIDDEN_SIZES, MIN_CONFIDENCE, WIDTH,
                              check_targets, decode_names, feature_inputs)
from .personal import question_line


PREFIX = "experience.v1."
MAX_TERMS = 256
IMPLIED = 0.9
# Equal prior odds for the two origins. A tie supplies no evidence for a common origin.
MIN_SCORE = 0.0


class Readout(NamedTuple):
    hidden: torch.Tensor
    compatibility: torch.Tensor
    implications: torch.Tensor
    membership: torch.Tensor


class DictionaryNetwork(nn.Module):
    """Shared alphabet, soft cue routing and independent work memberships."""

    min_units = 1

    def __init__(self, works, terms, units, width):
        super().__init__()
        if not (4 <= works <= MAX_WORKS and 2 <= terms <= MAX_TERMS and
                self.min_units <= units <= works + terms and width in HIDDEN_SIZES):
            raise ValueError("无效的自监督模型维度。")
        # Spelling and cue identity have no access to category information.
        rng = torch.Generator().manual_seed(1097)
        self.hidden = nn.Parameter(torch.randn(width, WIDTH, generator=rng) / WIDTH**0.5)
        self.offset = nn.Parameter(torch.zeros(width))
        self.letters = nn.Parameter(torch.zeros(END + 1, width))
        self.letter_bias = nn.Parameter(torch.zeros(END + 1))
        self.address = nn.Parameter(torch.zeros(terms, width))
        self.check = nn.Parameter(torch.zeros(CHECK_BITS, width))
        # Unit 0 models unrelated occurrences and has no outgoing connections.
        self.router = nn.Parameter(torch.zeros(terms, units + 1))
        self.decoder = nn.Parameter(torch.zeros(units, works))

    def encode(self, inputs):
        return F.gelu(F.linear(inputs, self.hidden, self.offset))

    def spell(self, inputs):
        return F.linear(self.encode(inputs), self.letters, self.letter_bias)

    def names(self, *, trace=None):
        return decode_names(self.spell, self.decoder.shape[1], trace=trace)

    def identify(self, cues):
        codes = self.encode(cues)
        return F.linear(codes, self.address), F.linear(codes, self.check)

    def lookup(self, features, *, trace=None):
        scores, bits = self.identify(feature_inputs(features))
        confidence, indices = scores.softmax(-1).max(-1)
        expected = check_targets(features)
        certainty = (bits * (2 * expected - 1)).sigmoid().amin(1)
        known = (confidence >= MIN_CONFIDENCE) & (certainty >= MIN_CONFIDENCE)
        if trace is not None:
            trace["checks"] = [
                {"feature": f, "recognized": bool(known[i]), "slot": int(indices[i]) if known[i] else None,
                 "address_probability": float(confidence[i]), "check_min": float(certainty[i])}
                for i, f in enumerate(features)]
        return indices, known


class ExperienceNetwork(DictionaryNetwork):
    """The original hierarchical predictor and same-work critic."""

    format = "aca-experience-v1"
    prefix = PREFIX

    def __init__(self, works, terms, units, width):
        super().__init__(works, terms, units, width)
        self.predictor = nn.Parameter(torch.zeros(units, units))
        self.critic = nn.Parameter(torch.zeros(units, units))

    def forward(self, slots):
        routes = self.router.softmax(-1)[:, 1:]
        h = routes[slots]
        return Readout(h, (h @ self.critic) @ h.T, (h @ self.predictor.sigmoid()) @ routes.T,
                       routes @ self.decoder.sigmoid())

    @torch.inference_mode()
    def answer(self, text, *, trace=None):
        question = concept_question(question_line(text))
        result = {"kind": "unknown", "route": "experience_weights", "findings": []}

        def stop(reason):
            if trace is not None:
                trace["stop"] = reason
            return result

        if not question or not question.features:
            return stop("explicit_features_required")
        names = self.names(trace=trace.setdefault("spelling", {}) if trace is not None else None)
        if names is None or question.target in names:
            return stop("unreliable_names" if names is None else "training_title")
        features = sorted(set(question.features))
        ids, known = self.lookup(features, trace=trace)
        valid = [f for f, ok in zip(features, known.tolist()) if ok]
        if len(valid) < 2 or 2 * len(valid) <= len(features):
            return stop("insufficient_cues")
        slots = ids[known]
        if len(slots.unique()) != len(valid):
            return stop("ambiguous_identity")
        prediction = self(slots)
        # The critic is evaluated *before* looking for any shared parent. Two
        # incompatible children can have a perfectly reliable common ancestor.
        i, j = torch.triu_indices(len(valid), len(valid), offset=1)
        scores = prediction.compatibility[i, j]
        if trace is not None:
            trace.update(features=valid, slots=slots.tolist(), names=names,
                         background=(1 - prediction.hidden.sum(1)).tolist(),
                         pairs=[{"left": a, "right": b, "score": score}
                                for a, b, score in zip(i.tolist(), j.tolist(), scores.tolist())])
        if not (scores > MIN_SCORE).all():
            return stop("incompatible")
        if not (prediction.hidden.sum(1) >= MIN_CONFIDENCE).all():
            return stop("unreliable_cue")
        # Each learned directional prediction proposes a common context. Formatting
        # collapses identical outputs and vetoes invalid paths. It cannot add a node.
        common = prediction.implications.amin(0)
        candidates = (common >= IMPLIED).nonzero().flatten().tolist()
        if trace is not None:
            trace.update(implications=prediction.implications.tolist(), candidates=candidates, levels=[])
        if not candidates:
            return stop("no_shared_context")
        path = set()
        for index in candidates:
            p = prediction.membership[index]
            group = tuple(n for n, present in zip(names, p.tolist()) if present > 0.5)
            reliable = bool((torch.maximum(p, 1 - p) >= MIN_CONFIDENCE).all())
            if trace is not None:
                trace["levels"].append({"slot": index, "minimum_implication": float(common[index]),
                                        "members": list(group), "probabilities": p.tolist(), "reliable": reliable})
            if not reliable:
                return stop("uncertain_membership")
            if not 3 <= len(group) < len(names):
                return stop("invalid_size")
            path.add(group)
        path = sorted(path, key=lambda g: (-len(g), g))
        if len(path) > MAX_DEPTH or any(not set(b) < set(a) for a, b in zip(path, path[1:])):
            return stop("invalid_path")
        result.update(kind="answer", findings=[path_finding(question.target, path, valid)])
        return stop("matched")


def snapshot_namespace(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            return next(iter(file.keys()), "").partition(".")[0]
    except SafetensorError as exc:
        raise ValueError("无法解析概念权重文件。") from exc


def is_experience_snapshot(path):
    return snapshot_namespace(path) == "experience"


def dictionary_model(file, network, prefix):
    address, decoder = prefix + "address", prefix + "decoder"
    if not {address, decoder} <= set(file.keys()):
        raise ValueError("请指定独立的自监督概念权重。")
    shape = file.get_slice(address).get_shape()
    decode = file.get_slice(decoder).get_shape()
    if len(shape) != 2 or len(decode) != 2:
        raise ValueError("无效的自监督读出形状。")
    return network(decode[1], shape[0], decode[0], shape[1])


def restore_parameters(file, model):
    expected = {model.prefix + k: v for k, v in model.state_dict().items()}
    if file.metadata() is not None or set(expected) != set(file.keys()):
        raise ValueError("自监督权重不完整或包含额外数据。")
    for key, target in expected.items():
        if file.get_slice(key).get_shape() != list(target.shape):
            raise ValueError("自监督权重形状不匹配。")
        value = file.get_tensor(key)
        if value.dtype != torch.float16 or not torch.isfinite(value).all():
            raise ValueError("无效的自监督参数。")
        target.copy_(value)
    return model.eval()


def load_dictionary(path, network):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            return restore_parameters(file, dictionary_model(file, network, network.prefix))
    except SafetensorError as exc:
        raise ValueError("无法解析自监督权重文件。") from exc


def load_experiences(path):
    return load_dictionary(path, ExperienceNetwork)
