"""Research-only second opinion on pair compatibility, learned from disjoint views."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json

import torch
from torch.nn import functional as F

from brain.experience_objective import NoStructure
from brain.experience_training import _observations, fit_experiences
from .concept_hierarchy import observed
from .experience_cases import controls, thin, worlds
from .experience_learning import REPLICATION


@dataclass(frozen=True)
class ContextCheck:
    conditional: torch.Tensor
    codes: torch.Tensor
    coefficients: torch.Tensor

    def accepts(self, slots):
        """This extra veto never generates a path or changes its members."""
        if len(set(slots)) < 2:
            return False
        i, j = torch.triu_indices(len(slots), len(slots), offset=1)
        left, right = torch.tensor(slots)[i], torch.tensor(slots)[j]
        shared = (self.codes[left] * self.codes[right]).sum(-1)
        direct = torch.maximum(self.conditional[left, right], self.conditional[right, left])
        slope, bias = self.coefficients
        return bool((slope * torch.maximum(shared, direct) + bias > 0).all())


def _logistic(positive, negative):
    """Fit one regularized logit by Newton steps, with equal mass for both origins."""
    dot = torch.cat([positive, negative]).flatten()
    target = torch.zeros_like(dot)
    target[:positive.numel()] = 1
    design = torch.stack([dot, torch.ones_like(dot)], 1)
    weights = torch.zeros(2)
    penalty = torch.diag(torch.tensor([0.0001, 0.000001]))
    for _ in range(15):
        p = (design @ weights).sigmoid()
        grad = design.T @ (p - target) / len(p) + penalty @ weights
        hess = (design.T * (p * (1 - p))) @ design / len(p) + penalty
        weights -= torch.linalg.solve(hess, grad)
    if not torch.isfinite(weights).all():
        raise ValueError("校准相容分失败。")
    return weights


@torch.no_grad()
def fit_context(x):
    """One occurrence matrix. No names, semantic groups, question pairs or labels."""
    terms, works = x.shape
    counts = x.sum(1).long()
    p = x.mean(1)
    active = p < 1
    if not active.any() or (counts < 2).any():
        raise ValueError("需要非恒定并重复出现的功能。")
    generator = torch.Generator().manual_seed(8817)
    shape = (24, terms, works)
    mask = 1 - torch.eye(terms)

    def encode(probabilities):
        return F.normalize(probabilities.sqrt() / p, dim=-1)

    def views(ranks):
        def context(selected):
            subset = selected.float()
            return encode((subset @ x.T / subset.sum(-1, keepdim=True)) * mask)
        split = counts[:, None] // 2
        a = context(ranks < split)
        b = context((ranks >= split) & (ranks < counts[:, None]))
        return (a * b).sum(-1)[:, active]

    # Each positive splits the works that mentioned ONE cue. Noise partitions
    # as many randomly drawn works, without replacement. Remove the cue itself.
    support = (torch.rand(shape, generator=generator) + x).argsort(descending=True).argsort()
    random_order = torch.rand(shape, generator=generator).argsort()
    weights = _logistic(views(support), views(random_order))
    conditional = ((x @ x.T) / counts[:, None]) * mask
    return ContextCheck(conditional, encode(conditional), weights)

def trial(rows, cases, *, refine):
    try:
        model, _ = fit_experiences(rows, refine=refine)
    except NoStructure:
        return Counter(no_model=1)
    _, _, x = _observations(rows)
    guard = fit_context(x)
    result = Counter(models=1)
    for q in cases:
        trace = {}
        path = observed(model.answer(q.text(), trace=trace))
        if q.path:
            result["positives"] += 1
            if not path:
                result["miss"] += 1
                continue
            key = "exact" if path == q.path else "wrong"
        else:
            result["negatives"] += 1
            if not path:
                continue
            key = "leak"
        result[key] += 1
        if not guard.accepts(trace["slots"]):
            result["blocked_" + key] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("dev", "check"), default="dev")
    args = parser.parse_args()
    torch.set_num_threads(1)
    totals = {}
    for i, (seed, shape, n, pairs) in enumerate(REPLICATION):
        if args.suite == "check":
            seed = 93101 + i
        rows, probes = worlds(seed, (shape,) * n, pairs)["original"]
        cases = [q for q in controls(rows, probes) if q in probes or q.kind in ("sibling", "other_root")]
        for rate in (0., .1, .2):
            sample = thin(rows, seed + 30000, rate)
            for refine in (False, True):
                name = ("refine" if refine else "first") + "/" + str(rate)
                counts = trial(sample, cases, refine=refine)
                totals.setdefault(name, Counter()).update(counts)
                print(json.dumps({"seed": seed, "condition": name, **counts}), flush=True)
    print(json.dumps({"suite": args.suite, "summary": totals}))


if __name__ == "__main__":
    main()
