"""Parametric semantic memory. This module has no access to the episode ledger."""
from dataclasses import dataclass
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .binding import BindingReadout, fit_binding, fit_value_rows
from .domain import Question, training_cues, validation_cue
from .episodic import EpisodeEncoder
from .replay_cues import enriched_cues


BINDING_RECIPES = ("binding", "typed_binding")
RECIPES = ("linear", "contrastive", *BINDING_RECIPES)


@dataclass(frozen=True)
class ReplayGroup:
    subject: str
    relation: str
    # Each label is (value, polarity). IDs provide training lineage only.
    answers: dict

    @property
    def ids(self):
        return {i for ids in self.answers.values() for i in ids}


class Readout(nn.Module):
    threshold = 0.60

    def __init__(self, labels, dim):
        super().__init__()
        self.labels = tuple(labels)
        self.weight = nn.Parameter(torch.zeros(len(labels), dim))
        self.bias = nn.Parameter(torch.full((len(labels),), -2.0))

    def forward(self, features):
        return F.linear(features, self.weight, self.bias)

    @torch.no_grad()
    def classify(self, features, *, texts=None):
        probabilities = torch.sigmoid(self(features))
        return [[(self.labels[i], round(float(row[i]), 5))
                 for i in row.argsort(descending=True).tolist() if row[i] >= self.threshold]
                for row in probabilities]

    @torch.no_grad()
    def extend(self, labels):
        result = Readout(sorted(set(self.labels) | set(labels)), self.weight.shape[1])
        for i, label in enumerate(self.labels):
            dest = result.labels.index(label)
            result.weight[dest].copy_(self.weight[i])
            result.bias[dest].copy_(self.bias[i])
        return result


def without_values(head):
    if isinstance(head, BindingReadout):
        blank = deepcopy(head)
        with torch.no_grad():
            blank.bindings.zero_()
        return blank
    return Readout(head.labels, head.weight.shape[1])


def semantic_answer(encoder, model, question, source_for=None, *, key=None):
    # The only inputs to classification are the question and numeric parameters.
    if key is not None and isinstance(model, BindingReadout):
        subject, relation = key.subject, key.relation
        labels = model.by_key(subject, relation)
    else:
        cue = training_cues(key.subject, key.relation)[0] if key else question
        features = encoder.encode([cue])
        if isinstance(model, BindingReadout):
            subject, relation, labels = model.classify_routed(features, texts=[cue])[0]
        else:
            subject, relation, labels = None, None, model.classify(features)[0]
            if key:
                subject, relation = key.subject, key.relation
    findings = []
    for label, score in labels:
        if key and key.target and key.target != label[0]:
            continue
        item = {"value": label[0], "positive": label[1], "score": score}
        if source_for is not None:
            item.update(source_for(subject, relation, label))
        findings.append(item)
    return findings


def transfer(encoder, model, question, next_relation, source_for=None, *, key=None):
    results = []
    for first in semantic_answer(encoder, model, question, source_for, key=key):
        if not first["positive"]:
            continue
        followup = training_cues(first["value"], next_relation)[0]
        followup_key = Question(first["value"], next_relation)
        for second in semantic_answer(encoder, model, followup, source_for, key=followup_key):
            if second["positive"]:
                result = {"kind": "inference", "via": first["value"], "value": second["value"],
                          "score": min(first["score"], second["score"])}
                if source_for is not None:
                    result["training_sources"] = sorted(set(first["training_sources"] + second["training_sources"]))
                    if "support_sources" in first or "support_sources" in second:
                        result["support_sources"] = sorted(set(first.get("support_sources", first["training_sources"])
                                                               + second.get("support_sources", second["training_sources"])))
                results.append(result)
    return results


def grade(predictions, expected, indices):
    hits = sum({label for label, _ in predictions[i]} == expected[i] for i in indices)
    return {"correct": hits, "total": len(indices)}


def negative_controls(groups):
    known = {(g.subject, g.relation) for g in groups}
    controls = {("陌生来访者", g.relation) for g in groups} | {(g.subject, "未登记编号") for g in groups}
    return sorted(controls - known)


def validation_set(encoder, groups, previous_ids):
    probes, answers, old, new = [], [], [], []
    for i, group in enumerate(groups):
        probes.append(validation_cue(group.subject, group.relation))
        answers.append(set(group.answers))
        (old if group.ids <= previous_ids else new).append(i)
    unknown = []
    for subject, relation in negative_controls(groups):
        unknown.append(len(probes))
        probes.append(validation_cue(subject, relation))
        answers.append(set())
    subsets = {"all": list(range(len(groups))), "old": old, "new": new, "unknown": unknown}
    return encoder.encode(probes), answers, subsets, probes


def evaluate_head(head, validation):
    features, answers, subsets, texts = validation
    predictions = head.classify(features, texts=texts)
    return {name: grade(predictions, answers, subset) for name, subset in subsets.items()}


def passes_gate(report):
    if report.get("task") == "content_recall":
        # Exact decoding of *all* replayed fields includes retention of old answers.
        return all(report["checks"][name] for name in ("known_answers", "abstention", "learned"))
    preservation = "encoder_unchanged" if report.get("task") == "episode_recall" else "base_language"
    return all(report["checks"][name] for name in
               ("known_answers", "retention", "abstention", preservation, "learned"))


def evaluate_update(encoder, previous, candidate, validation, before, language_before, *, initial=None):
    """Run the production promotion gate on a candidate against its pre-training baseline."""
    after = evaluate_head(candidate, validation)
    if initial is None:
        if isinstance(previous, BindingReadout) and isinstance(candidate, BindingReadout):
            initial = previous.extend(candidate.subjects, candidate.relations, candidate.labels).state_dict()
        elif isinstance(previous, Readout) and isinstance(candidate, Readout):
            initial = previous.extend(candidate.labels).state_dict()
        else:
            raise ValueError("When changing the readout layout, supply its pre-training parameters")
    deltas = {k: float(torch.linalg.vector_norm(v - initial[k])) for k, v in candidate.state_dict().items()}
    delta = sum(v ** 2 for v in deltas.values()) ** 0.5
    report = {"before": before, "after": after, "weight_delta_l2": delta,
              "parameter_delta_l2": deltas, "probe_count": len(validation[1])}
    report["checks"] = {
        "known_answers": after["all"]["correct"] == after["all"]["total"],
        "retention": after["old"]["correct"] >= before["old"]["correct"],
        "abstention": after["unknown"]["correct"] == after["unknown"]["total"],
        "learned": delta > 0 and all(torch.isfinite(p).all().item() for p in candidate.parameters()),
    }
    if isinstance(encoder, EpisodeEncoder):
        # An address encoder has no next-token predictions. Verify that replay
        # leaves the original cue vectors unchanged, including unknown controls.
        report["task"] = "episode_recall"
        report["checks"]["encoder_unchanged"] = torch.equal(validation[0], encoder.encode(validation[3]))
    else:
        language_after = encoder.language_loss()
        report.update(language_nll_before=language_before, language_nll_after=language_after)
        report["checks"]["base_language"] = abs(language_after - language_before) <= 0.005
    return report


def fit(encoder, previous, groups, previous_ids, steps=180, *, recipe="linear", changed_groups=None):
    if isinstance(encoder, EpisodeEncoder) and (recipe != "linear" or any(
            g.answers != {(i, True): [i] for i in g.ids} for g in groups)):
        raise ValueError("纯记忆训练目标必须是来源经历编号。")
    if steps < 1:
        raise ValueError("Training steps must be positive")
    if recipe not in RECIPES:
        raise ValueError(f"Unknown replay recipe {recipe!r}")
    labels = sorted({label for g in groups for label in g.answers})
    validation = validation_set(encoder, groups, previous_ids)
    before = evaluate_head(previous, validation)
    language_before = None if isinstance(encoder, EpisodeEncoder) else encoder.language_loss()
    if recipe in BINDING_RECIPES:
        base = previous if isinstance(previous, BindingReadout) else BindingReadout([], [], [], encoder.dim,
                                                                                  mention=True, relation_mention=True)
        candidate = base.extend({g.subject for g in groups}, {g.relation for g in groups}, labels)
        candidate.typed = recipe == "typed_binding"
    else:
        base = previous if isinstance(previous, Readout) else Readout([], encoder.dim)
        candidate = base.extend(labels)
    initial = {k: v.clone() for k, v in candidate.state_dict().items()}
    if changed_groups is not None:
        if not isinstance(candidate, BindingReadout) or not changed_groups:
            raise ValueError("A local update needs at least one changed binding")
        losses = fit_value_rows(candidate, changed_groups, steps)
        report = evaluate_update(encoder, previous, candidate, validation, before, language_before, initial=initial)
        report.update(loss=losses, steps=steps, optimizer="Adam", learning_rate=0.10, training_cues=0,
                      threshold=candidate.threshold, recipe=recipe, effective_update="local",
                      optimized_parameters=len(changed_groups)*len(candidate.labels), groups_updated=len(changed_groups),
                      groups_evaluated=len(groups), routers_refit_on_current_replay=False,
                      binding_learning_rate=0.10, route_threshold=candidate.route_threshold)
        return candidate, report
    examples = enriched_cues(groups) if recipe != "linear" else []
    if examples:
        texts, targets = [q.text for q in examples], [q.answers for q in examples]
    else:
        texts, targets = [], []
        for group in groups:
            cues = training_cues(group.subject, group.relation)
            texts.extend(cues)
            targets.extend([set(group.answers)] * len(cues))
        for subject, relation in negative_controls(groups):
            texts.extend(training_cues(subject, relation)[:2])
            targets.extend([set(), set()])
    features = encoder.encode(texts)
    if recipe in BINDING_RECIPES:
        # A formerly unknown key can enter the vocabulary in the next round.
        # Refit the small routers from the current contrast set; keep accumulated value weights.
        candidate.reset_routes()
        losses = fit_binding(candidate, features, examples, groups, steps)
    else:
        y = torch.tensor([[float(label in target) for label in candidate.labels] for target in targets])
        losses = fit_linear(candidate, features, y, steps, balance=recipe == "contrastive")
    report = evaluate_update(encoder, previous, candidate, validation, before, language_before, initial=initial)
    report.update(loss=losses, steps=steps, optimizer="Adam", learning_rate=0.045, training_cues=len(texts),
                  threshold=candidate.threshold, recipe=recipe, effective_update="full",
                  optimized_parameters=sum(p.numel() for p in candidate.parameters()),
                  groups_updated=len(groups), groups_evaluated=len(groups))
    if recipe in BINDING_RECIPES:
        report.update(binding_learning_rate=0.10, route_threshold=candidate.route_threshold,
                      routers_refit_on_current_replay=True)
    if recipe == "contrastive":
        report["positive_weight"] = "sqrt(negative/positive), clipped to [1,12]"
    return candidate, report


def fit_linear(candidate, x, y, steps, *, balance=False):
    optimizer = torch.optim.Adam(candidate.parameters(), lr=0.045)
    positives = y.sum(0)
    pos_weight = ((len(y) - positives) / positives.clamp_min(1)).sqrt().clamp(1, 12) if balance else None
    losses = []
    # Balanced full replay for this small research corpus. Cached representations
    # have no gradient path to the shared backbone.
    for step in range(steps):
        loss = F.binary_cross_entropy_with_logits(candidate(x), y, pos_weight=pos_weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or step == steps - 1:
            losses.append(float(loss.detach()))
    return losses
