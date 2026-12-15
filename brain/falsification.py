"""Find a test that could overturn a recorded sign or an unbroken conditional rule.

All counts exclude the target row. Scores order questions only. No reference,
version, answer key, session or training state is available to this module.
"""
from dataclasses import dataclass

import numpy as np

from .curiosity import MIN_CHECKS, Inquiry, exact_probability


@dataclass(frozen=True)
class Proposal:
    target: str
    feature: str
    recorded: bool | None
    claim: bool
    score: float
    competing: bool
    impact: tuple = ()
    opposition: float = 0.

    @property
    def order(self):
        # A settled, suspect observation comes first. For untested laws prefer
        # an object for which at least one of the predictions has to fail.
        if self.recorded is not None:
            priority = 2 if self.impact else 0
        else:
            priority = 1 if self.competing else 3
        return priority, -round(self.opposition, 12), -round(self.score, 12), self.target, self.feature


class _Panel:
    def __init__(self, data):
        self.names = data.names
        self.terms = sorted(data.terms)
        # A row has one, or neither, of the two signs for each measurement.
        self.yes, self.no = (np.array([[int(f in rows[n]) for f in self.terms] for n in self.names],
                                     dtype=np.int32) for rows in (data.yes, data.no))
        self.literals = np.column_stack((self.yes, self.no))
        self.pairs = self.literals.T @ self.literals
        self.size = len(self.terms)
        self.total_yes, self.total_no = self.yes.sum(0), self.no.sum(0)

    def opposite(self, cue):
        return (cue + self.size) % (2 * self.size)

    def unchecked(self, index, cues, votes):
        # A constant anchor shared by all objects cannot corroborate another answer.
        variable = (self.total_yes > self.yes[index]) & (self.total_no > self.no[index])
        rows = variable[cues % self.size]
        known = cues[rows] % self.size
        if len(known) >= 2 and not np.any(votes[rows][:, known]):
            return set(known.tolist())
        return set()

    def effects(self, j, missing, pairs):
        """Only count peers measured on both columns. The target lacks the second."""
        for k in missing:
            a, b = int(self.pairs[j, k]), int(self.pairs[j, k + self.size])
            c, d = int(self.pairs[j + self.size, k]), int(self.pairs[j + self.size, k + self.size])
            if min(a + b, c + d) < 4 or a + b + c + d < MIN_CHECKS:
                continue
            if abs(a / (a + b) - c / (c + d)) < .5:
                continue
            p = exact_probability(a, b, c, d)
            if p * pairs <= .05:
                yes, no = (a + 1) / (a + b + 2), (c + 1) / (c + d + 2)
                yield {"feature": self.terms[k], "counts": [a, b, c, d], "p": p, "pairs": pairs,
                       "if_yes": yes, "if_no": no, "weight": (yes - no) ** 2}

    def votes(self, i):
        """Rows are other known cues, columns are the measurements to challenge."""
        cues = np.flatnonzero(self.literals[i])
        # The target contributed once to each active cue and never to its opposite.
        pos, neg = np.hsplit(self.pairs[cues] - self.literals[i], 2)
        other_pos, other_neg = np.hsplit(self.pairs[self.opposite(cues)], 2)
        checked = pos + neg
        minority = np.minimum(pos, neg)
        eligible = (checked >= 3) & (5 * minority <= checked)
        eligible[np.arange(len(cues)), cues % self.size] = False
        # An exception anywhere in the peers rules out a universal conjecture.
        unknown = (self.yes[i] + self.no[i]) == 0
        eligible[:, unknown] &= minority[:, unknown] == 0
        contrast = np.where(pos > neg, other_neg, other_pos)
        weights = (pos - neg) / (checked + 2) * (1 + contrast / (other_pos + other_neg + 2))
        # Weak contrary evidence can help choose where a universal claim
        # might fail. It cannot create that claim or score a recorded sign.
        reversed_majorities = ((pos - neg) * (other_pos - other_neg) < 0)
        comparable = (checked >= 3) & (other_pos + other_neg >= 3)
        opposition = np.where(comparable & reversed_majorities, (pos - neg) / (checked + 2), 0.)
        return cues, np.where(eligible, weights, 0.), opposition

    def opposing_cue(self, proposal):
        """For a missing measurement the target contributes to none of the four counts."""
        cues, _, opinions = self.votes(self.names.index(proposal.target))
        f = self.terms.index(proposal.feature)
        direction = -1 if proposal.claim else 1
        cue = int(cues[np.argmax(direction * opinions[:, f])])
        other = self.opposite(cue)
        agree = f if proposal.claim else f + self.size
        against = self.opposite(agree)
        return {"cue": self.terms[cue % self.size], "positive": cue < self.size,
                "predicts": not proposal.claim, "score": proposal.opposition,
                "against": int(self.pairs[cue, against]), "agree": int(self.pairs[cue, agree]),
                "other_against": int(self.pairs[other, against]), "other_agree": int(self.pairs[other, agree])}

    def rules(self, proposal):
        cues, votes, _ = self.votes(self.names.index(proposal.target))
        f = self.terms.index(proposal.feature)
        rules = []
        for prediction in (not proposal.recorded if proposal.recorded is not None else proposal.claim,
                           proposal.recorded if proposal.recorded is not None else not proposal.claim):
            strength = votes[:, f] * (1 if prediction else -1)
            for index in np.argsort(-strength, kind="stable")[:2]:
                if strength[index] <= 0:
                    break
                cue = int(cues[index])
                same = self.literals[:, cue].astype(bool)
                same[self.names.index(proposal.target)] = False
                opposite = self.literals[:, self.opposite(cue)]
                yes, no = (self.yes, self.no) if prediction else (self.no, self.yes)
                rules.append({"cue": self.terms[cue % self.size], "positive": cue < self.size,
                              "predicts": prediction, "weight": float(strength[index]),
                              "support": [self.names[j] for j in np.flatnonzero(same & yes[:, f])],
                              "exceptions": [self.names[j] for j in np.flatnonzero(same & no[:, f])],
                              "contrast": int(opposite @ (yes[:, f] + no[:, f])),
                              "opposite": int(opposite @ no[:, f])})
        return rules


def _strongest(weights):
    """Sum at most two same-direction clues, also retaining the single strongest."""
    top = np.sort(np.maximum(0., weights), axis=0)[-2:]
    return top.sum(axis=0), top[-1]


def _proposals(panel, data, name, needed, blocked, impact, seek_exceptions):
    if len(blocked) >= panel.size and all((name, f) in blocked for f in panel.terms):
        return
    index = panel.names.index(name)
    cues, votes, opinions = panel.votes(index)
    if not len(votes):
        return
    yes, best_yes = _strongest(votes)
    no, best_no = _strongest(-votes)
    contrary = np.maximum(0., np.where(best_yes >= best_no, -opinions.min(0), opinions.max(0)))
    # A group of answers with no checks on each other can contain a consequential
    # mistake. Only ask about a dependency, never infer the direction of the error.
    known, unseen = set(), ()
    if impact and not needed and len(panel.names) > MIN_CHECKS:
        known = panel.unchecked(index, cues, votes)
    if known:
        missing = data.missing(name)
        unseen = [j for j, term in enumerate(panel.terms) if term in missing]
    for j, f in enumerate(panel.terms):
        if (needed and f not in needed) or (name, f) in blocked or f in data.conflicts[name]:
            continue
        if f in data.yes[name] or f in data.no[name]:
            recorded = f in data.yes[name]
            score = float(no[j] - yes[j] if recorded else yes[j] - no[j])
            if needed or round(score, 12) > 0:
                yield Proposal(name, f, recorded, recorded, score, False)
            elif j in known and len(unseen) >= 2:
                effects = tuple(panel.effects(j, unseen, len(known) * len(unseen)))
                if len(effects) >= 2:
                    yield Proposal(name, f, recorded, recorded, sum(e["weight"] for e in effects), False, effects)
        elif best_yes[j] or best_no[j]:
            competing = bool(best_yes[j] and best_no[j])
            yield Proposal(name, f, None, bool(best_yes[j] >= best_no[j]),
                           float(best_yes[j] + best_no[j]), competing,
                           opposition=float(contrary[j]) if seek_exceptions and not competing else 0.)


def select(data, *, focus="", needed=(), attempted=(), reviewed=(), ranking=None, impact=True,
           seek_exceptions=True):
    """Prioritize conflicting predictions, then unchecked dependencies and untested rules."""
    if (not data.within_limit or not data.terms or (focus and focus not in data.names)
            or (needed and not focus)):
        return None
    blocked = set(reviewed) | {(name, f) for kind, name, f in attempted if kind == "profile"}
    panel = _Panel(data)
    names = [focus] if focus else data.names
    choices = sorted((item for name in names
                      for item in _proposals(panel, data, name, needed, blocked, impact, seek_exceptions)),
                     key=lambda item: item.order)
    if ranking is not None:
        ranking.extend(choices)
    if not choices:
        return None
    best = choices[0]
    basis = {"recorded": best.recorded, "claim": best.claim, "refuted_by": not best.claim,
             "score": best.score, "rules": panel.rules(best), "compared": len(choices),
             "alternatives": [{"target": p.target, "feature": p.feature, "score": p.score,
                               "opposition": p.opposition}
                              for p in choices[1:4]]}
    if best.impact:
        basis["impact"] = list(best.impact)
    if best.opposition:
        basis["opposition"] = panel.opposing_cue(best)
    return Inquiry("challenge" if best.recorded is not None else "counterexample",
                   best.target, best.feature, basis)


def assess(issue, positive):
    """Separate the fate of the original claim from what the new evidence says about a rule."""
    basis = issue.basis
    action = "corrected" if positive != basis["recorded"] else "confirmed"
    result = {"verdict": "refuted" if positive == basis["refuted_by"] else "not_refuted",
              "action": "measured" if basis["recorded"] is None else action}
    if basis["rules"]:
        rule = basis["rules"][0]
        result["rule_result"] = "consistent" if positive == rule["predicts"] else "counterexample"
        # The same observation may support one prediction and defeat another.
        # Only an exception-free rule was eligible as a universal conjecture.
        result["rule_checks"] = [
            {"cue": r["cue"], "positive": r["positive"], "predicts": r["predicts"],
             "support": len(r["support"]) + int(positive == r["predicts"]),
             "exceptions": len(r["exceptions"]) + int(positive != r["predicts"]),
             "refuted": not r["exceptions"] and positive != r["predicts"]}
            for r in basis["rules"]]
    return result
