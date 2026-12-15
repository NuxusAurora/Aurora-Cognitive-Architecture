"""Read overlapping categories and distinguish missing evidence from failed checks."""
from typing import NamedTuple

import torch
from torch import nn

from .concept_paths import concept_question
from .concept_symbols import MIN_CONFIDENCE
from .experience_weights import DictionaryNetwork, load_dictionary
from .personal import question_line


# The learned links are saturating evidence strengths, not calibrated probabilities.
SUPPORT = 0.45
COUNTER = 0.77


class EvidenceReadout(NamedTuple):
    hidden: torch.Tensor
    context: torch.Tensor
    witness: torch.Tensor
    shared: torch.Tensor
    direct: torch.Tensor
    transferred: torch.Tensor
    membership: torch.Tensor


def _pairs(output, features):
    """Observed coexistence and direct tests take priority over generalization."""
    i, j = torch.triu_indices(len(features), len(features), offset=1)
    support = torch.maximum(output.witness, output.shared)
    counter = torch.maximum(output.direct, output.transferred)
    pairs = []
    for a, b in zip(i.tolist(), j.tolist()):
        yes = float(support[a, b])
        forward, backward = float(counter[a, b]), float(counter[b, a])
        witness, shared = float(output.witness[a, b]), float(output.shared[a, b])
        direct = [float(output.direct[a, b]), float(output.direct[b, a])]
        if witness >= SUPPORT:
            state, basis = "supported", "witness"
        elif min(direct) >= COUNTER:
            state, basis = "exclusive", "direct"
        elif shared >= SUPPORT:
            if max(forward, backward) >= COUNTER:
                state, basis = "insufficient", "mixed_evidence"
            else:
                state, basis = "supported", "shared"
        elif min(forward, backward) >= COUNTER:
            state, basis = "exclusive", "transferred"
        else:
            state, basis = "insufficient", "unresolved"
        pairs.append({"left": features[a], "right": features[b], "state": state, "basis": basis,
                      "witness": witness, "shared": shared, "direct": direct,
                      "transferred": [float(output.transferred[a, b]), float(output.transferred[b, a])],
                      "support": yes, "counter": min(forward, backward)})
    return pairs


def _membership(output, index, names):
    row = output.membership[index]
    members = tuple(n for n, p in zip(names, row.tolist()) if p > 0.5)
    reliable = (float(output.hidden[index].sum()) >= MIN_CONFIDENCE
                and bool((torch.maximum(row, 1 - row) >= MIN_CONFIDENCE).all())
                and 3 <= len(members) < len(names))
    return members, reliable


def _groups(output, features, names, trace):
    """One independent membership decision per work, without forcing a path."""
    votes = {}
    for i, feature in enumerate(features):
        members, reliable = _membership(output, i, names)
        if trace is not None:
            trace.setdefault("memberships", []).append(
                {"cue": feature, "probabilities": output.membership[i].tolist(),
                 "members": list(members), "reliable": reliable})
        if not reliable:
            return {}, "unreliable_membership"
        votes.setdefault(members, []).append(feature)
    if any(len(cues) < 2 for cues in votes.values()):
        return {}, "insufficient_per_group"
    # Several pairwise intersections need not have a joint witness.
    if len(votes) > 1 and not set.intersection(*(set(group) for group in votes)):
        return {}, "no_joint_support"
    return votes, "matched"


def _finding(target, group, cues):
    return {"kind": "concept", "subject": "用户", "relation": "推测同类", "value": target,
            "category": "", "peers": [n for n in group if n != target], "matched": cues,
            "hypothetical": bool(cues), "evidence": []}


class EvidenceNetwork(DictionaryNetwork):
    """A feature can predict through its own address or through a learned context."""

    format = "aca-evidence-v1"
    prefix = "evidence.v1."
    min_units = 0

    def __init__(self, works, terms, units, width):
        super().__init__(works, terms, units, width)
        self.witness = nn.Parameter(torch.zeros(terms, terms))
        self.shared = nn.Parameter(torch.zeros(units, units))
        self.counter = nn.Parameter(torch.zeros(terms + units, terms))

    def forward(self, slots):
        h = self.router[slots].softmax(-1)[:, 1:]
        # First require a reliable context. Conditional on that context, the
        # background cannot act as artificial counterevidence or dilute a check.
        mass = h.sum(1, keepdim=True)
        context = torch.where(mass >= MIN_CONFIDENCE, h / mass.clamp_min(1e-8), 0.)
        terms = len(self.address)
        return EvidenceReadout(h, context, self.witness[slots][:, slots], context @ self.shared @ context.T,
                               self.counter[slots][:, slots], context @ self.counter[terms:, slots],
                               h @ self.decoder.sigmoid())

    def known_groups(self, target, names, trace):
        # This reads the fitted dictionary. Never score it as held-out transfer.
        output = self(torch.arange(len(self.address)))
        supported = {}
        for i in range(len(self.address)):
            group, reliable = _membership(output, i, names)
            if reliable and target in group:
                supported.setdefault(group, []).append(i)
        result = []
        if trace is not None:
            trace.update(names=names, target_position=names.index(target), memberships=[])
        for group, slots in sorted(supported.items()):
            if len(slots) >= 2:
                result.append(_finding(target, group, []))
                if trace is not None:
                    trace["memberships"].append({"slots": slots, "members": list(group),
                                                 "probabilities": output.membership[slots[0]].tolist()})
        return result

    @torch.inference_mode()
    def answer(self, text, *, trace=None):
        line = question_line(text)
        plural = next((end for end in ("可能属于哪些类别", "可能属于哪几类") if line.endswith(end)), None)
        if plural:
            line = line.removesuffix(plural) + "可能属于哪一类"
        question = concept_question(line)
        result = {"kind": "unknown", "route": "evidence_weights", "findings": [],
                  "evidence_state": "insufficient"}

        def stop(reason):
            result["reason"] = reason
            if trace is not None:
                trace["stop"] = reason
            return result

        if not question or not question.target or not (question.features or plural):
            return stop("explicit_features_required")
        names = self.names(trace=trace.setdefault("spelling", {}) if trace is not None else None)
        if names is None:
            return stop("unreliable_names")
        if not question.features:
            del result["evidence_state"]
            if question.target not in names:
                return stop("unknown_title")
            result["findings"] = self.known_groups(question.target, names, trace)
            if not result["findings"]:
                return stop("no_learned_membership")
            result["kind"] = "answer"
            return stop("learned_membership")
        if question.target in names:
            return stop("training_title")
        features = sorted(set(question.features))
        ids, known = self.lookup(features, trace=trace)
        valid = [f for f, ok in zip(features, known.tolist()) if ok]
        if len(valid) < 2:
            return stop("insufficient_cues")
        slots = ids[known]
        if len(slots.unique()) != len(valid):
            return stop("ambiguous_identity")
        output = self(slots)
        pairs = _pairs(output, valid)
        if trace is not None:
            trace.update(features=valid, slots=slots.tolist(), names=names, hidden=output.hidden.tolist(),
                         context=output.context.tolist(), pairs=pairs)
        for pair in pairs:
            if pair["state"] == "exclusive":
                result.update(evidence_state="exclusive", conflict=[pair["left"], pair["right"]],
                              basis=pair["basis"])
                return stop("exclusive")
        if len(valid) != len(features):
            return stop("unknown_cue")
        if any(pair["basis"] == "mixed_evidence" for pair in pairs):
            return stop("mixed_evidence")
        if any(pair["state"] == "insufficient" for pair in pairs):
            return stop("insufficient_evidence")
        result["evidence_state"] = "supported"
        groups, reason = _groups(output, valid, names, trace)
        if groups:
            result.update(kind="answer", findings=[_finding(question.target, g, v) for g, v in sorted(groups.items())])
        return stop(reason)


def validate_evidence(model):
    for head in (model.witness, model.shared, model.counter):
        if ((head < 0) | (head > 1)).any():
            raise ValueError("无效的证据强度。")
    return model


def load_evidence(path):
    return validate_evidence(load_dictionary(path, EvidenceNetwork))
