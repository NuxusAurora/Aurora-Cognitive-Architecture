"""Subject-local teaching signals. No parser, provider, clock, or I/O in the learner."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from .meaning import MIN_MARGIN, MIN_SCORE, fit_associations, fit_metric
from .meaning_signal import ACTIONS, Signal, expression
from .neural_trace import linear_margin
from .service_records import Change, latest


def novelty_cutoff(head, labels, *, reject=None):
    """Estimate spurious peaks without validation/test queries. Sparse starts use the floor."""
    valid = torch.ones_like(labels, dtype=torch.bool) if reject is None else labels != reject
    if int(valid.sum()) < 7:
        return MIN_SCORE
    scores = head.held_out_scores(labels)[valid]
    if reject is not None:
        # A rejection is not a competing behavior. Keep its training signal,
        # but never use a successful rejection to raise unrelated thresholds.
        scores = scores[:, torch.arange(scores.shape[1]) != reject]
    peaks = scores.amax(dim=1)
    return max(MIN_SCORE, float(torch.quantile(peaks, .85, interpolation="higher")))


def forget_expression(profile, text):
    """Remove the utterance and every incident pair in one versioned transaction."""
    term = expression(text)
    scopes = {}
    for record in profile.select("meaning"):
        if record.value:
            signal = Signal.read(profile.identity, record)
            if term in (signal.text, signal.partner):
                scopes[record.scope] = Change("meaning", record.scope, "", forget=True)
    for record in profile.select("repair"):
        if record.value:
            from .repair import Repair
            item = Repair.read(profile.identity, record)
            if term in (item.text, item.response):
                scopes[record.scope] = Change("repair", record.scope, "", forget=True)
    return tuple(scopes.values())


def active_signals(profile):
    """Quarantine contradictory connected components. Do not vote away a correction."""
    groups = defaultdict(list)
    for row in profile.select("meaning"):
        groups[row.scope].append(row)
    live = {}
    links = defaultdict(set)
    for rows in groups.values():
        for row in latest(rows):
            if not row.value:
                continue
            item = Signal.read(profile.identity, row)
            live[item] = row.number
            if item.partner:
                links[item.text].add(item.partner)
                links[item.partner].add(item.text)
            else:
                links.setdefault(item.text, set())
    by_term = defaultdict(list)
    for item, number in live.items():
        by_term[item.text].append((item, number))
    conflicts = {}
    remaining = set(links)
    while remaining:
        stack = [remaining.pop()]
        component = set(stack)
        while stack:
            new = links[stack.pop()] - component
            component.update(new)
            remaining.difference_update(new)
            stack.extend(new)
        members = [row for term in component for row in by_term[term]]
        if len({item.action for item, _ in members if item.action}) > 1:
            ids = tuple(sorted(n for _, n in members))
            conflicts.update((term, ids) for term in component)
    active = [(number, item) for item, number in live.items() if item.text not in conflicts]
    return sorted(active), conflicts


@dataclass(frozen=True)
class Prediction:
    action: str | None
    reason: str
    evidence: tuple
    scores: dict
    margin: float
    direct: bool = False
    effects: tuple = ()
    cutoff: float = MIN_SCORE
    demonstration: int | None = None


class LearnedMeanings:
    """Derived weights depend only on the current subject's decoded active signals."""

    def __init__(self, encoder, signals, conflicts):
        self.encoder = encoder
        self.conflicts = conflicts
        self.actions = tuple(ACTIONS)
        examples = [(n, s) for n, s in signals if s.action]
        pairs = [(n, s) for n, s in signals if s.partner]
        self.events = tuple(n for n, s in examples + pairs)
        self.confirmed = {s.text: s.action for _, s in examples}
        self._sources = {s.text: n for n, s in examples}
        terms = [s.text for _, s in examples] + [t for _, s in pairs for t in (s.text, s.partner)]
        vectors = encoder.encode(terms)
        labels = torch.tensor([self.actions.index(s.action) for _, s in examples], dtype=torch.long)
        self._pairs = vectors[len(labels):].reshape(len(pairs), 2, encoder.dim)
        self._pair_events = tuple(n for n, _ in pairs)
        self._metric = None
        self.head = fit_associations(vectors[:len(labels)], labels, len(self.actions), self._pairs)
        self.cutoff = novelty_cutoff(self.head, labels, reject=self.actions.index("other"))

    def compare(self, left, right):
        terms = [expression(left), expression(right)]
        if any(t in self.conflicts for t in terms):
            raise ValueError("相关反馈冲突，暂不比较。")
        if self._metric is None:
            self._metric = fit_metric(self._pairs)
        vectors = self.encoder.encode(terms).double()
        before = float(torch.nn.functional.cosine_similarity(vectors[:1], vectors[1:]))
        after = float(self._metric.similarity(vectors[:1], vectors[1:]))
        removed = zip(self._pair_events, self._metric.without_each(vectors).tolist())
        ranked = sorted(removed, key=lambda row: -abs(after - row[1]))
        return {"before": before, "after": after, "pairs": len(self._pairs), "encoder": self.encoder.signature,
                "without": [{"event": n, "score": score} for n, score in ranked[:3] if abs(after - score) > 1e-9]}

    def predict(self, text, *, trace=None):
        term = expression(text)
        if term in self.conflicts:
            return Prediction(None, "conflict", self.conflicts[term], {}, 0.)
        if not self.confirmed:
            return Prediction(None, "no_feedback", (), {}, 0.)
        query = self.encoder.encode([term])
        logits = self.head.scores(query)[0]
        values, indices = logits.sort(descending=True, stable=True)
        winner = self.actions[int(indices[0])]
        margin = float(values[0] - values[1])
        effects = self.head.deletion_effects(query, *indices[:2])
        if trace is not None:
            trace.update(linear_margin(logits, self.head.activity(query)[0], self.head.output, self.head.bias))
            for unit, event in zip(trace["neurons"], self.events):
                unit["event"] = event
        reason = "candidate"
        cutoff = MIN_SCORE if term in self.confirmed else self.cutoff
        if term in self.confirmed and self.confirmed[term] != winner:
            reason = "disagreement"
        elif float(values[0]) < cutoff or margin < MIN_MARGIN:
            reason = "uncertain"
        elif winner == "other":
            reason = "other"
        selected = winner if reason == "candidate" else None
        ranked = sorted(zip(self.events, effects.tolist()), key=lambda row: -abs(row[1]))
        return Prediction(selected, reason, self.events, dict(zip(self.actions, logits.tolist())), margin,
                          direct=bool(selected and self.confirmed.get(term) == selected),
                          effects=tuple(ranked), cutoff=cutoff, demonstration=self._sources.get(term))


@dataclass(frozen=True)
class Offer:
    text: str
    action: str | None
    prediction: Prediction | None = None


def feedback(profile, command, body, offer):
    """Only an explicit user turn supplies supervision. /采用 never enters this function."""
    if command == "/忘表达":
        return forget_expression(profile, body)
    if command == "/同义":
        if not offer:
            raise ValueError("请先说出第一句话，或用 /理解 指定。")
        signal = Signal(offer.text, partner=body)
    else:
        label, *rest = body.split(maxsplit=1)
        if label == "对" and not rest and offer and offer.action:
            signal = Signal(offer.text, offer.action)
        else:
            action = next((key for key, name in ACTIONS.items() if name == label), None)
            if not action or not (rest or offer):
                raise ValueError("请先提供表达，再用 /反馈 加进度、下一步、简短、详细或无关。")
            signal = Signal(rest[0] if rest else offer.text, action)
    change = signal.change(profile.identity)
    current = latest(profile.select("meaning", change.scope))
    if current and all(row.value == change.value for row in current):
        return ()
    return (change,)
