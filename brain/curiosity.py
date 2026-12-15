"""Plan one observation from a temporary, fallible mixture of other objects.

These estimates only guide acquisition. Neither the fact reader nor training sees a
predicted value. A missing or disputed measurement contributes no directional vote.
"""
from dataclasses import asdict, dataclass
from itertools import combinations
from math import comb

import numpy as np

from .concept_paths import MAX_WORKS


MAX_ATTRIBUTES = 256
MATCH = .90
MIN_GAIN = .05
MIN_CHECKS = 16


def _binary_entropy(p):
    # All outcome probabilities are mixtures of .1, .5 and .9.
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _entropy(weights):
    return float(-np.dot(weights, np.log2(weights)))


@dataclass(frozen=True)
class Test:
    feature: str
    prediction: float
    peer_bits: float
    other_bits: float
    yes: int
    no: int

    @property
    def score(self):
        return self.peer_bits + self.other_bits


@dataclass(frozen=True)
class Comparison:
    """The current distribution and its two possible updates, on the same peer set."""

    names: tuple[str, ...]
    weights: np.ndarray
    terms: tuple[str, ...]
    chances: np.ndarray

    def predict(self):
        return dict(zip(self.terms, (self.chances @ self.weights).tolist()))

    def options(self):
        if not self.terms:
            return []
        p, w = self.chances, self.weights
        mean = p @ w
        # I(peer; answer). A fair coin for every peer makes this zero, not one bit.
        peer = _binary_entropy(mean) - _binary_entropy(p) @ w
        # Rows condition on the proposed test, columns are the remaining predictions.
        # Conditional independence is an assumption of this mixture, not a learned fact.
        joint = (p * w) @ p.T
        given_yes = joint / mean[:, None]
        given_no = (mean - joint) / (1 - mean[:, None])
        gains = (_binary_entropy(mean) - mean[:, None] * _binary_entropy(given_yes)
                 - (1 - mean[:, None]) * _binary_entropy(given_no))
        np.fill_diagonal(gains, 0.)
        other = np.maximum(gains, 0.).sum(1)
        return [Test(f, float(mean[i]), max(0., float(peer[i])), float(other[i]),
                     int((p[i] > .5).sum()), int((p[i] < .5).sum()))
                for i, f in enumerate(self.terms)]

    def explain(self, feature):
        """Enough to recompute both entropy changes, without naming a 'true' peer."""
        row = self.terms.index(feature)
        p = self.chances[row]
        yes, no = self.weights * p, self.weights * (1 - p)
        prior = self.chances @ self.weights
        if_yes, if_no = self.chances @ (yes / yes.sum()), self.chances @ (no / no.sum())
        gain = _binary_entropy(prior) - yes.sum() * _binary_entropy(if_yes) - no.sum() * _binary_entropy(if_no)
        effects = [{"feature": f, "prior": float(prior[i]), "if_yes": float(if_yes[i]),
                    "if_no": float(if_no[i]), "gain_bits": float(gain[i])}
                   for i, f in enumerate(self.terms) if i != row and gain[i] > 1e-12]
        return {"before_bits": _entropy(self.weights),
                "yes_bits": _entropy(yes / yes.sum()), "no_bits": _entropy(no / no.sum()),
                "other_predictions": sorted(effects, key=lambda x: -x["gain_bits"]),
                "hypotheses": [{"name": name, "weight": float(w),
                                "observation": "yes" if q > .5 else "no" if q < .5 else "unknown"}
                               for name, w, q in zip(self.names, self.weights, p)]}


class Observations:
    """A bounded, deduplicated projection of signed reports. Never a second fact store."""

    def __init__(self, positive, negative):
        self.names = sorted(positive.keys() | negative.keys())
        self.conflicts, self.yes, self.no = {}, {}, {}
        terms = set()
        for name in self.names:
            a, b = positive.get(name, set()), negative.get(name, set())
            self.conflicts[name] = a & b
            self.yes[name], self.no[name] = a - b, b - a
            terms.update(a, b)
        self.terms = terms
        self.within_limit = len(self.names) <= MAX_WORKS and len(terms) <= MAX_ATTRIBUTES

    def missing(self, target):
        return self.terms - self.yes[target] - self.no[target] - self.conflicts[target]

    def compare(self, target):
        """Anchor on a shared positive. Never equate two objects solely by omissions."""
        if not self.within_limit or target not in self.yes:
            return None
        yes, no = self.yes[target], self.no[target]
        peers = tuple(n for n in self.names if n != target and self.yes[n] & yes)
        if len(peers) < 2:
            return None
        # Uniform prior on anchored peers. Only checks with definite signs can
        # change relative likelihoods. Divide by the neutral likelihood of .5.
        agree = [len(yes & self.yes[n]) + len(no & self.no[n]) for n in peers]
        differ = [len(yes & self.no[n]) + len(no & self.yes[n]) for n in peers]
        log_w = np.log(2 * MATCH) * np.array(agree) + np.log(2 * (1 - MATCH)) * np.array(differ)
        weights = np.exp(log_w - log_w.max())
        weights /= weights.sum()
        terms = tuple(sorted(self.missing(target)))
        chances = np.array([[MATCH if f in self.yes[n] else 1 - MATCH if f in self.no[n] else .5
                             for n in peers] for f in terms]).reshape(len(terms), len(peers))
        return Comparison(peers, weights, terms, chances)


def rank_tests(comparison, *, sparse=False, excluded=()):
    """Prefer tests separating peers. Allow one corroboration of a lone clue."""
    choices = []
    for option in comparison.options():
        if option.feature in excluded or option.yes + option.no < 2 or not option.yes:
            continue
        if option.peer_bits >= MIN_GAIN:
            choices.append(("distinguish", option))
        elif sparse and option.yes >= 2 and not option.no:
            choices.append(("corroborate", option))
    # Round only the ordering key. A tie cannot depend on floating point noise.
    return sorted(choices, key=lambda pair: (pair[0] != "distinguish", -round(pair[1].score, 12),
                                              -pair[1].yes - pair[1].no, pair[1].feature))


def exact_probability(a, b, c, d):
    """Two-sided Fisher test. Compare integer numerators to include exact ties."""
    top, bottom, left = a + b, c + d, a + c
    observed = comb(top, a) * comb(bottom, c)
    possible = (comb(top, x) * comb(bottom, left - x)
                for x in range(max(0, left - bottom), min(top, left) + 1))
    return sum(n for n in possible if n <= observed) / comb(top + bottom, left)


def screen_tests(comparison, ranked):
    """Suppress incidental splits in well-measured panels. Keep a witness for each pass."""
    if not ranked or len(comparison.names) < MIN_CHECKS:
        return ranked, {}
    # Bit masks keep an unknown out of all four cells, including negative-negative.
    columns = {}
    for name, p in zip(comparison.terms, comparison.chances):
        yes, no = (int.from_bytes(np.packbits(mask), "little") for mask in (p > .5, p < .5))
        if yes and no and (yes | no).bit_count() >= MIN_CHECKS:
            columns[name] = yes, no
    if len(columns) < 2:
        return ranked, {}
    pairs = comb(len(columns), 2)
    support, probabilities = {}, {}
    for x, y in combinations(columns, 2):
        a, b = columns[x]
        c, d = columns[y]
        cells = ((a & c).bit_count(), (a & d).bit_count(), (b & c).bit_count(), (b & d).bit_count())
        if sum(cells) < MIN_CHECKS:
            continue
        if cells not in probabilities:
            probabilities[cells] = exact_probability(*cells)
        p = probabilities[cells]
        if p * pairs <= .05:
            for name, other, counts in ((x, y, cells), (y, x, (cells[0], cells[2], cells[1], cells[3]))):
                if name not in support or support[name]["p"] > p:
                    support[name] = {"status": "supported", "partner": other, "counts": list(counts),
                                     "p": p, "pairs": pairs}
    return [(kind, t) for kind, t in ranked if kind == "corroborate" or t.feature in support], support


@dataclass(frozen=True)
class Inquiry:
    kind: str
    target: str
    feature: str
    basis: dict

    @property
    def key(self):
        return ("habit" if self.kind == "habit" else "profile", self.target, self.feature)


def choose(data, *, focus="", needed=(), attempted=(), trace=None):
    """A live factual gap takes priority. Otherwise compare the best test for each object."""
    if (needed and not focus) or (focus and focus not in data.yes):
        return None
    names = [focus] if focus else data.names
    for name in names:
        for feature in sorted(data.conflicts[name]):
            if needed and feature not in needed:
                continue
            if ("profile", name, feature) not in attempted:
                return Inquiry("conflict", name, feature, {})
    if needed:
        observed = data.yes[focus] | data.no[focus] | data.conflicts[focus]
        for feature in dict.fromkeys(needed):
            if feature not in observed and ("profile", focus, feature) not in attempted:
                return Inquiry("gap", focus, feature, {})
        return None
    if not data.within_limit:
        return None
    best = None
    for name in names:
        if not data.missing(name):
            continue
        compared = data.compare(name)
        if compared is None:
            continue
        excluded = {feature for kind, target, feature in attempted if kind == "profile" and target == name}
        sparse = len(data.yes[name] | data.no[name]) == 1
        options = rank_tests(compared, sparse=sparse, excluded=excluded)
        ranked, support = screen_tests(compared, options)
        if trace is not None and len(options) != len(ranked):
            trace["screened_out"] = trace.get("screened_out", 0) + len(options) - len(ranked)
        if not ranked:
            continue
        kind, test = ranked[0]
        order = (kind != "distinguish", -round(test.score, 12), len(data.yes[name] | data.no[name]), name)
        if best is None or order < best[0]:
            best = order, name, compared, ranked, support
    if not best:
        return None
    _, name, compared, ranked, support = best
    kind, test = ranked[0]
    basis = {**asdict(test), "score": test.score, **compared.explain(test.feature),
             "association": support.get(test.feature, {"status": "not_tested"}),
             "compared": len(ranked),
             "alternatives": [{"feature": t.feature, "score": t.score} for _, t in ranked[1:4]]}
    for item in basis["hypotheses"]:
        peer = item["name"]
        item["matches"] = sorted((data.yes[name] & data.yes[peer]) | (data.no[name] & data.no[peer]))
        item["mismatches"] = sorted((data.no[name] & data.yes[peer]) | (data.yes[name] & data.no[peer]))
    return Inquiry(kind, name, test.feature, basis)
