"""A tentative, removable readout. Its predictions never become demonstrations."""
from dataclasses import dataclass, replace

import torch
from torch.nn.functional import normalize

from .interaction import ChoiceReadout, anticipate
from .meaning_feedback import LearnedMeanings, Offer
from .meaning_signal import Signal, expression
from .repair import assessments, objections


MIN_CONTEXT = .55


@dataclass(frozen=True)
class Objection:
    event: int
    reference: int
    current: int
    score: float


def remainder(query, phrase):
    """Direction left after projecting away the expression being mentioned."""
    unit = normalize(phrase.double(), dim=-1)
    x = query.double()
    return normalize(x - (x * unit).sum(-1, keepdim=True) * unit, dim=-1, eps=1e-7)


@dataclass(frozen=True)
class Suggestion(Offer):
    days: int = 0
    sources: tuple = ()
    reference: int = 0
    balance: tuple = ()
    resolved: bool = False
    corroborated_by: int | None = None


class Discoveries:
    def __init__(self, encoder, profile, day, explicit, *, resolved=False):
        self.encoder = encoder
        self.resolved = resolved
        # An explicit conflict or correction severs the incident weak links.
        observed = assessments(profile, encoder.signature, day, excluded=explicit.conflicts,
                                confirmed=explicit.confirmed, resolved=resolved)
        self.opposed = tuple(objections(profile, encoder.signature, day,
                                        set(explicit.confirmed).union(explicit.conflicts), resolved=resolved))
        self._fit(observed)

    def _fit(self, observed):
        self.checked = observed
        self.keys = self.encoder.encode([row.text for row in observed.history])
        self._prior_choices = None
        self.vectors = {row.text: vector for row, vector in zip(observed.history, self.keys)}
        if self.resolved:
            # Every completed request supplies a real competitor. Only actions
            # that have passed prospective testing may win a visible proposal.
            signals = [(r.number, Signal(r.text, r.outcome)) for r in observed.rows] if observed.controls() else []
        else:
            signals = [(n, Signal(text, action)) for n, text, action in observed.examples()]
            signals.extend((n, Signal(text, partner=parent)) for n, text, parent in observed.pairs())
        self.readout = LearnedMeanings(self.encoder, signals, {}) if signals else None
        self.competition = None
        if self.readout and not self.resolved:
            self.competition = ChoiceReadout(observed.rows, torch.stack([self._vector(t.text) for t in observed.rows]))

    def forecast(self, text):
        if not self.checked.history:
            return None
        query = self.encoder.encode([expression(text)])
        if self.resolved:
            if self._prior_choices is None:
                self._prior_choices = ChoiceReadout(self.checked.history, self.keys)
            return self._prior_choices.predict(query)[0]
        return anticipate(self.checked.history, self.keys, query[0])

    def _vector(self, text):
        if text not in self.vectors:
            self.vectors[text] = self.encoder.encode([text])[0]
        return self.vectors[text]

    def _objection(self, query, reference):
        by_id = {r.number: r for r in self.checked.rows}
        residual = remainder(query, self._vector(reference.text))
        for event, term, prior in self.opposed:
            if prior not in by_id:
                continue
            previous = remainder(self._vector(term), self._vector(by_id[prior].text))
            score = float(previous @ residual)
            if score >= MIN_CONTEXT:
                return Objection(event, prior, reference.number, score)
        return None

    def suggest(self, text, *, trace=None):
        term = expression(text)
        if not self.readout or term in self.checked.conflicts:
            return None
        prediction = self.readout.predict(term, trace=trace)
        if not prediction.action:
            return None
        query, = self.encoder.encode([term])
        corroborated_by = None
        sources = sorted(r.number for r in self.checked.rows)
        if self.resolved:
            approval = self.checked.controls().get(prediction.action)
            if not approval:
                return None
            choices = [r for r in self.checked.rows if r.outcome == prediction.action]
            days, *balance = approval
        else:
            # The small verified subset can look confident for a question that
            # resembles other, unverified choices. Require the broader fit too.
            witness, = self.competition.predict(query[None])
            if witness is None or witness.outcome != prediction.action:
                return None
            corroborated_by = witness.number
            groups = [g for g in self.checked.groups if g[0].outcome == prediction.action]
            choices = [r for g in groups for r in g]
        vectors = torch.stack([self._vector(r.text) for r in choices])
        reference = choices[int((vectors.double() @ query.double()).argmax())]
        if self.opposed and (objection := self._objection(query, reference)):
            return objection
        if not self.resolved:
            related = next(g for g in groups if reference in g)
            days = len({r.day for r in related})
            balance = self.checked.balance(related)
        weak = replace(prediction, direct=False, demonstration=None, evidence=tuple(sources))
        return Suggestion(text, prediction.action, weak, days, tuple(sources), reference.number,
                          tuple(balance), self.resolved, corroborated_by)
