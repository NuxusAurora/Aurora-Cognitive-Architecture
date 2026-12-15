"""Predict before observing. Only subsequent user outcomes can test a link."""
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

from .meaning import MIN_MARGIN, MIN_SCORE, fit_associations
from .neural_trace import linear_margin
from .routines import MIN_REPEAT_DAYS


WINDOW = 30
MIN_SIMILARITY = .32
MIN_LEAD = .06


@dataclass(frozen=True)
class Trial:
    number: int
    day: int
    text: str
    outcome: str
    parent: int | None = None  # the single observation selected before seeing outcome


def anticipate(history, keys, query):
    """Nearest prior event with an unambiguous outcome. Never supplied the answer."""
    return anticipate_batch(history, keys, query[None])[0]


def anticipate_batch(history, keys, queries):
    if (queries.ndim != 2 or keys.shape != (len(history), queries.shape[1]) or not queries.shape[1]
            or not keys.is_floating_point() or not queries.is_floating_point()
            or not torch.isfinite(queries).all() or not torch.isfinite(keys).all()):
        raise ValueError("无法核对互动特征。")
    if not history:
        return [None] * len(queries)
    scores = normalize(queries.double()) @ normalize(keys.double()).T
    return [_nearest(history, row) for row in scores]


def _nearest(history, scores):
    # Newest date wins *within* a choice. Different choices may not break a tie.
    index = len(history) - 1 - int(scores.flip(0).argmax())
    best = history[index]
    top = float(scores[index])
    if top < MIN_SIMILARITY or any(r.outcome != best.outcome and top - score < MIN_LEAD
                                  for r, score in zip(history, scores.tolist())):
        return None
    return best


def agree(initial, response, initial_forecast, response_forecast):
    """A tentative forecast can veto a proposal. It cannot create one."""
    choices = {x for x in (initial, response, initial_forecast, response_forecast) if x is not None}
    return (initial or response) if len(choices) == 1 else None


class ChoiceReadout:
    """Learn to discriminate all observed outcomes, including unverified rivals.

    Record the largest same-choice contribution to the predicted margin as
    a witness. This check never authorizes an outcome on its own.
    """
    def __init__(self, history, keys):
        self.history = tuple(history)
        self.events = tuple(row.number for row in history)
        self.actions = sorted({row.outcome for row in history})
        self.labels = torch.tensor([self.actions.index(row.outcome) for row in history], dtype=torch.long)
        self.head = fit_associations(keys, self.labels, max(len(self.actions), 2))

    def predict(self, queries, *, trace=None):
        activity = self.head.activity(queries)
        scores = torch.nn.functional.linear(activity, self.head.output, self.head.bias)
        if trace is not None:
            first, = scores
            trace.update(linear_margin(first, activity[0], self.head.output, self.head.bias))
            for unit, row in zip(trace["neurons"], self.history):
                unit["event"] = row.number
        values, order = scores.sort(dim=1, descending=True, stable=True)
        predictions = []
        for h, (value, runner), (first, second) in zip(activity, values[:, :2], order[:, :2]):
            if value < MIN_SCORE or value - runner < MIN_MARGIN or int(first) >= len(self.actions):
                predictions.append(None)
                continue
            delta = h * (self.head.output[first] - self.head.output[second])
            delta[self.labels != first] = -torch.inf
            predictions.append(self.history[len(self.history) - 1 - int(delta.flip(0).argmax())])
        return predictions


def predict_controls(history, keys, queries):
    if not history:
        return [None] * len(queries)
    return ChoiceReadout(history, keys).predict(queries)


@dataclass(frozen=True)
class Assessment:
    history: tuple
    conflicts: frozenset
    hits: tuple
    misses: tuple
    groups: tuple
    suspended: tuple
    challenges: tuple
    rows: tuple

    def controls(self):
        """Only the successful second requests have directly observed action labels.

        Pool their independently tested dates by action. An unresolved first
        request must instead pass the stricter linked group test below.
        """
        observed, passed, failed = defaultdict(set), defaultdict(set), defaultdict(set)
        by_id = {t.number: t for t in self.rows}
        hits, misses = set(self.hits), set(self.misses)
        for row in self.rows:
            observed[row.outcome].add(row.day)
            if row.number in hits:
                passed[row.outcome].add(row.day)
            elif row.number in misses:
                failed[by_id[row.parent].outcome].add(row.day)
        results = {}
        for outcome, days in observed.items():
            wins = len(passed[outcome] - failed[outcome])
            losses = len(failed[outcome])
            if len(days) >= MIN_REPEAT_DAYS and wins - losses >= MIN_REPEAT_DAYS - 1:
                results[outcome] = (len(days), wins, losses)
        return results

    def against(self, group):
        ids = {row.number for row in group}
        return tuple(t for t in self.challenges if t.parent in ids)

    def balance(self, group):
        return _balance(group, self.against(group))

    def examples(self):
        """One anchor per outcome, only after independent group validation."""
        anchors = {}
        for group in self.groups:
            row = group[0]
            anchors.setdefault(row.outcome, (row.number, row.text, row.outcome))
        return list(anchors.values())

    def links(self):
        """Use the recorded within-group link or a shared, independently tested effect."""
        anchors = {}
        seen = set()
        for group in self.groups:
            anchor = anchors.setdefault(group[0].outcome, group[0])
            seen.add(anchor.text)
            parents = {row.number: row for row in group}
            for row in group:
                if row.text not in seen:
                    yield row, parents.get(row.parent, anchor)
                    seen.add(row.text)

    def pairs(self):
        return [(row.number, row.text, parent.text) for row, parent in self.links()]


def _balance(group, challenges):
    # A mixed day cannot validate a prediction. Limit either vote to one per date.
    failed = {t.day for t in challenges}
    succeeded = {t.day for t in group[1:]} - failed - {group[0].day}
    return len(succeeded), len(failed)


def assess(trials, today, *, excluded=()):
    """Replay the original links, never reselect a parent after seeing its result.

    A miss can seed a different hypothesis. Same-day retries cannot validate a
    prediction. A disconnected cluster cannot borrow another cluster's dates.
    """
    recent = [t for t in trials if 0 <= today - t.day < WINDOW and t.text not in excluded]
    outcomes = defaultdict(set)
    for t in recent:
        outcomes[t.text].add(t.outcome)
    conflicts = frozenset(term for term, choices in outcomes.items() if len(choices) > 1)
    history = tuple(t for t in sorted(recent, key=lambda t: (t.day, t.number)) if t.text not in conflicts)
    hits, misses = [], []
    members, roots, prior = defaultdict(list), {}, {}
    challenges = defaultdict(list)
    for t in history:
        parent = prior.get(t.parent)
        root = t.number
        if parent and parent.day < t.day and parent.number < t.number:
            if t.outcome == parent.outcome:
                hits.append(t.number)
                root = roots[parent.number]
            else:
                misses.append(t.number)
                challenges[roots[parent.number]].append(t)
        prior[t.number] = t
        roots[t.number] = root
        members[root].append(t)
    groups, suspended = [], []
    for root, rows in members.items():
        if len({row.day for row in rows}) < MIN_REPEAT_DAYS:
            continue
        successes, failures = _balance(rows, challenges[root])
        eligible = successes - failures >= MIN_REPEAT_DAYS - 1
        (groups if eligible else suspended).append(tuple(rows))
    return Assessment(tuple(t for t in history if t.day < today), conflicts, tuple(hits), tuple(misses),
                      tuple(groups), tuple(suspended), tuple(prior[n] for n in misses), history)
