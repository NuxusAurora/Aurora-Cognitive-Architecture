"""Offline dual memory. Generalization never supplies a missing observation."""
from typing import NamedTuple

from safetensors import SafetensorError, safe_open
import torch
from torch import nn
from torch.nn import functional as F

from .concept_paths import MAX_WORKS
from .concept_symbols import END, HIDDEN_SIZES, LIMIT, WIDTH, decode_names, feature_inputs
from .evidence_weights import EvidenceNetwork, validate_evidence
from .experience_weights import MAX_TERMS, dictionary_model, restore_parameters
from .profiles import profile_answer, profile_question


THRESHOLD = .5
MAX_RECALL_ERROR = .01


def name_kernel(names):
    """Distributed keys, evaluated only for names in the verified alphabet."""
    keys = feature_inputs(names)
    return keys @ keys.T / WIDTH


class Measurements(NamedTuple):
    names: list[str]
    terms: list[str]
    scores: torch.Tensor

    def unreliable(self):
        # A damaged connection can look like a valid opposite sign for one
        # title. Check that attribute across all names before treating it as fact.
        error = (self.scores - self.scores.round().clamp(-1, 1)).abs()
        return {self.terms[i] for i in (error.amax(0) > MAX_RECALL_ERROR).nonzero().flatten().tolist()}

    def single_cues(self, members):
        present = self.scores > THRESHOLD
        repeated = present & (present.sum(0) >= 2)
        only = repeated & (repeated.sum(1, keepdim=True) == 1)
        return {self.names[i]: self.terms[j] for i, j in only.nonzero().tolist() if self.names[i] in members}

    def profiles(self, sign):
        found = {}
        for i, j in (self.scores * sign > THRESHOLD).nonzero().tolist():
            found.setdefault(self.names[i], set()).add(self.terms[j])
        return found


class DetailHead(nn.Module):
    """Two positional alphabets and a signed associative readout over names."""

    def __init__(self, works, terms, width):
        super().__init__()
        if not (1 <= works <= MAX_WORKS and 1 <= terms <= MAX_TERMS and width in HIDDEN_SIZES):
            raise ValueError("无效的细节网络维度。")
        rng = torch.Generator().manual_seed(1097)
        self.hidden = nn.Parameter(torch.randn(width, WIDTH, generator=rng) / WIDTH**.5)
        self.offset = nn.Parameter(torch.zeros(width))
        self.letters = nn.Parameter(torch.zeros(END + 1, width))
        self.bias = nn.Parameter(torch.zeros(END + 1))
        self.binding = nn.Parameter(torch.zeros(terms, works))

    def spell(self, inputs):
        hidden = F.gelu(F.linear(inputs, self.hidden, self.offset))
        return F.linear(hidden, self.letters, self.bias)

    @torch.inference_mode()
    def read(self, trace=None):
        terms, works = self.binding.shape
        titles = trace.setdefault("titles", {}) if trace is not None else None
        attributes = trace.setdefault("attributes", {}) if trace is not None else None
        names = decode_names(self.spell, works, trace=titles)
        features = decode_names(self.spell, terms, trace=attributes, offset=LIMIT)
        if not names or not features:
            return None
        scores = F.linear(name_kernel(names), self.binding)
        if not torch.isfinite(scores).all():
            return None
        return Measurements(names, features, scores)


class DualMemory(nn.Module):
    format = "aca-dual-v1"

    def __init__(self, general, detail):
        super().__init__()
        self.general = general
        self.detail = detail
        # Losing the entire general network must not look like a sparse subject.
        self.prefix = f"dual.v1.{int(general is not None)}."

    def annotate_groups(self, answer):
        """Flag weak members after inference. The annotation cannot change a group."""
        if answer["findings"]:
            observed = self.detail.read()
            if observed is not None:
                names = {n for item in answer["findings"] for n in (item["value"], *item["peers"])}
                weak = observed.single_cues(names)
                if weak:
                    answer["single_cue_members"] = weak
        return answer

    @torch.inference_mode()
    def answer(self, text, *, trace=None):
        question = profile_question(text)
        if not question:
            if self.general is not None:
                return self.annotate_groups(self.general.answer(text, trace=trace))
            if trace is not None:
                trace["stop"] = "no_repeated_features"
            return {"kind": "unknown", "route": "dual_weights", "findings": [],
                    "reason": "no_repeated_features"}
        observed = self.detail.read(trace)
        invalid = observed.unreliable() if observed is not None else set()
        if question.features:
            invalid.intersection_update(question.features)
        if observed and trace is not None and question.target in observed.names:
            i = observed.names.index(question.target)
            trace.update(target_position=i, scores=observed.scores[i].tolist())
        if observed is None or (invalid and question.target in observed.names):
            result = {"kind": "unknown", "route": "dual_weights", "findings": [], "reason": "unreliable_detail"}
            if trace is not None:
                trace["unreliable"] = sorted(invalid)
        else:
            profiles = observed.profiles(1)
            if question.target in observed.names:
                profiles.setdefault(question.target, set())
            result = profile_answer(question, profiles, observed.profiles(-1), route="dual_weights", trace=trace)
            if not question.features and result["findings"] and self.general is not None:
                names = self.general.names()
                if names and question.target in names:
                    trial = trace.setdefault("general", {}) if trace is not None else None
                    groups = self.general.known_groups(question.target, names, trial)
                    result["learned_groups"] = [item["peers"] for item in groups]
                    if groups:
                        members = {n for group in groups for n in group["peers"]}
                        weak = observed.single_cues(members | {question.target})
                        if question.target in weak:
                            result["single_cue"] = weak.pop(question.target)
                        if weak:
                            result["single_cue_members"] = weak
        if trace is not None:
            trace["stop"] = result["reason"]
        return result


def load_dual(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as file:
            keys = set(file.keys())
            prefix = "dual.v1.1." if "dual.v1.1.detail.binding" in keys else "dual.v1.0."
            binding, offset = prefix + "detail.binding", prefix + "detail.offset"
            if not {binding, offset} <= keys:
                raise ValueError("细节权重不完整。")
            size = file.get_slice(binding).get_shape()
            width = file.get_slice(offset).get_shape()
            if len(size) != 2 or len(width) != 1:
                raise ValueError("细节权重形状不匹配。")
            detail = DetailHead(size[1], size[0], width[0])
            general = (dictionary_model(file, EvidenceNetwork, prefix + "general.")
                       if prefix == "dual.v1.1." else None)
            model = restore_parameters(file, DualMemory(general, detail))
    except SafetensorError as exc:
        raise ValueError("无法解析双通路权重文件。") from exc
    if general is not None:
        validate_evidence(general)
    observed = detail.read()
    if observed is None:
        raise ValueError("无法可靠恢复细节词表。")
    if observed.unreliable():
        raise ValueError("细节读出偏离有效的观测值。")
    if general is not None and general.names() != sorted(observed.profiles(1)):
        raise ValueError("概括与细节的对象不匹配。")
    return model
