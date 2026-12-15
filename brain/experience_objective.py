"""Self-supervised reconstruction and prediction on a binary cue-by-work matrix."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


# Different starts explore local optima. All compete on the same observations.
# (warm-up steps, initial evidence scale, initial offset, cost scale, sharpen, consistency weight)
_STARTS = ((1, 0.25, -1., 1.22, True, 4.), (1, 0.5, 0., 1.1, True, 4.),
           (1, 0.4, 0., 1.22, True, 3.), (1, 0.35, 1., 1.22, True, 8.),
           (1, 0.4, 0., 1.22, True, 0.), (33, 0.25, 0., 1.22, False, 0.))
_RATES = (0.55, 0.95)
_REFINE_RATES = (0.35, *_RATES)
REFINE_STEPS = 75
_OUTSIDE = 0.001
_ROUTE_COST = 0.8


@dataclass(frozen=True)
class Dictionary:
    router: torch.Tensor
    decoder: torch.Tensor
    gain: float
    initial_gain: float | None = None
    pre_recovery_gain: float | None = None


class NoStructure(ValueError):
    """The fitted candidates did not beat the independent-frequency model."""


def _background(x):
    """Cost of predicting each observation using only its own cue frequency."""
    p = x.mean(1).clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log()) * x.shape[1]


def _evidence(x, p, background, *, sharp, rates=_RATES):
    """Log-likelihood improvement of each latent unit over the independent model.

    The soft start mixes probabilities. The final expected log-likelihood charges
    for uncertainty in whether the work activates a unit. No pair labels are used.
    """
    values = []
    if sharp:
        hits = x @ p.T
        omissions = p.sum(1)[None, :] - hits
        leaks = x.sum(1, keepdim=True) - hits
        rest = x.shape[1] - omissions - hits - leaks
        for rate in rates:
            values.append(math.log(rate) * hits + math.log(1 - rate) * omissions)
        outside = math.log(_OUTSIDE) * leaks + math.log(1 - _OUTSIDE) * rest
    else:
        for rate in rates:
            q = _OUTSIDE + (rate - _OUTSIDE) * p
            values.append(x @ q.log().T + (1 - x) @ (1 - q).log().T)
        outside = 0.
    return torch.stack(values).amax(0) + outside + background[:, None] - _ROUTE_COST


def _penalties(h, p):
    """Charge once for sharing, and penalize partial crossings."""
    used = h.amax(0)
    cost = (used * (1.05 * _background(p) + 2.5)).sum()
    shared = p @ p.T
    difference = p.sum(1, keepdim=True) - shared
    crossing = torch.minimum(shared, torch.minimum(difference, difference.T)).fill_diagonal_(0)
    return cost, (used @ crossing @ used) / 2


def _quality(x, h, p, background, overlap):
    """Use the same score for all candidates within a single fit."""
    rates = _REFINE_RATES if overlap else _RATES
    gain = (_evidence(x, p, background, sharp=True, rates=rates) * h).sum()
    cost, crossing = _penalties(h, p)
    return float(gain - cost if overlap else gain - cost - crossing)


@torch.no_grad()
def _compact(x, router, decoder, background, overlap):
    h = router.softmax(-1)[:, 1:]
    score = _quality(x, h, decoder.sigmoid(), background, overlap)
    # Remove unused units. Their aggregate mass goes to the background.
    use = h.sum(0) >= 0.02
    rest = torch.cat([router[:, :1], router[:, 1:][:, ~use]], 1).logsumexp(1, keepdim=True)
    return Dictionary(torch.cat([rest, router[:, 1:][:, use]], 1), decoder[use], score)


def _fit(x, steps, start, *, overlap=False):
    warm, scale, offset, price, sharpen, consistency = start
    # No category count. Start one free unit per observed cue and per work.
    # Reconstruct only raw occurrences and work identity, then untie all units.
    basis = torch.cat([x, torch.eye(x.shape[1])])
    decoder = torch.nn.Parameter(torch.zeros_like(basis))
    opt = torch.optim.Adam([decoder], lr=0.2)
    for _ in range(warm):
        loss = F.binary_cross_entropy_with_logits(decoder, basis)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    background = _background(x)
    with torch.no_grad():
        logits = _evidence(x, decoder.sigmoid(), background, sharp=False)
    router = torch.nn.Parameter(logits * scale + offset)
    cost = price * _background(basis) + 1.
    opt = torch.optim.Adam([{"params": [router], "lr": 0.18}, {"params": [decoder], "lr": 0.12}])
    for step in range(steps):
        p = decoder.sigmoid()
        h = F.pad(router, (1, 0)).softmax(-1)[:, 1:]
        lift = _evidence(x, p, background, sharp=sharpen and step >= 35)
        # A unit reused by many cues pays for its largest activation only.
        loss = -(h * lift).sum() + (cost * h.amax(0)).sum()
        if consistency and step > 8:
            # Compare the same work represented through all of its cues with
            # its direct latent activity. Both sides receive gradients. This
            # favours a stable rate of evidence across the participating works.
            encoded = h.T @ x
            rate = encoded.sum(1) / p.sum(1).clamp_min(1.)
            residual = encoded - p * rate[:, None]
            loss = loss + consistency * (residual.square().sum(1) / h.sum(0).clamp_min(1e-5)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return _compact(x, F.pad(router, (1, 0)), decoder, background, overlap)


def _refine(x, initial, steps, *, overlap=False):
    """Let uncertain memberships move again, with a nesting prior only for paths."""
    background = _background(x)
    decoder = torch.nn.Parameter(initial.decoder.clamp(-3., 3.))
    router = torch.nn.Parameter(initial.router.log_softmax(-1).clamp_min(-6.))
    opt = torch.optim.Adam([decoder, router], lr=0.15)
    for step in range(steps):
        p = decoder.sigmoid()
        h = router.softmax(-1)[:, 1:]
        # Allow lower recording rates during optimization only. No missingness
        # masks, prior assignments, probes or classes are targets for this loss.
        lift = _evidence(x, p, background, sharp=step > 0.4 * steps, rates=_REFINE_RATES)
        cost, crossing = _penalties(h, p)
        loss = cost + (0 if overlap else 8 * crossing) - (h * lift).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return _compact(x, router, decoder, background, overlap)


@torch.no_grad()
def _recover(x, initial, threshold):
    """Propose a second membership estimate using the remaining positive cues.

    Each cue can reinforce a unit that covers most of its sightings, even if
    a few of the works were missed. Re-estimate memberships and repeat. The
    proposal has to beat the original on the same penalized reconstruction.
    """
    p = initial.decoder.sigmoid()
    frequency = x.sum(1, keepdim=True)
    for _ in range(3):
        coverage = x @ p.T / frequency.clamp_min(1)
        relative = coverage - coverage.amax(1, keepdim=True)
        weights = (20 * (coverage - .5)).sigmoid() * (4 * relative).exp()
        weights = weights.masked_fill(frequency > .8 * x.shape[1], 0.)
        p = (6 * (weights.T @ x - threshold)).sigmoid()
    decoder = p.clamp(.0005, .9995).logit()
    background = _background(x)
    lift = _evidence(x, decoder.sigmoid(), background, sharp=True, rates=(.2, *_REFINE_RATES))
    return _compact(x, F.pad(lift, (1, 0)), decoder, background, True)


def fit_dictionary(observations, steps, *, refine=False, overlap=False, recover=False):
    """Input is the observed matrix only. No probe, label, partition or path API."""
    candidates = [_fit(observations, steps, start, overlap=overlap) for start in _STARTS]
    candidates.sort(key=lambda d: d.gain, reverse=True)
    first = candidates[0]
    if refine:
        extra = [_refine(observations, d, min(steps, REFINE_STEPS), overlap=overlap)
                 for d in candidates[:3] if d.decoder.numel()]
        candidates.extend(extra)
    best = max(candidates, key=lambda d: d.gain)
    before = best.gain
    if recover and overlap:
        extra = [_recover(observations, d, threshold) for d in candidates
                 if d.gain > 0 and d.decoder.numel() for threshold in (1., 2.)]
        best = max([best, *extra], key=lambda d: d.gain)
    if not math.isfinite(best.gain):
        raise ValueError("重建损失无效。")
    if best.gain <= 0 or not best.decoder.numel():
        if overlap:
            # Direct checks remain usable without a reusable category.
            x = observations
            return Dictionary(x.new_zeros((len(x), 1)), x.new_empty((0, x.shape[1])), 0., first.gain, before)
        raise NoStructure("本次训练未找到优于独立频率预测的可复用结构，已取消导出。")
    return Dictionary(best.router, best.decoder, best.gain, first.gain, before)


def fit_relations(model, steps):
    """Learn directed prediction and same-work discrimination on soft activities.

    Each work generates two independent views of its hidden activations. For
    the critic, the second view can instead come from an independently sampled
    work. Integrate out the draws, without materializing training pairs of cues.
    """
    with torch.no_grad():
        activity = model.decoder.sigmoid()
        joint = (activity @ activity.T) / activity.shape[1]
        mean = activity.mean(1, keepdim=True)
        absence = (mean - joint).clamp_min(0)
        independent = mean @ mean.T
    opt = torch.optim.Adam([model.predictor, model.critic], lr=0.15)
    for _ in range(steps):
        prediction = joint * F.softplus(-model.predictor) + absence * F.softplus(model.predictor)
        contrast = joint * F.softplus(-model.critic) + independent * F.softplus(model.critic)
        opt.zero_grad(set_to_none=True)
        (prediction + contrast).sum().backward()
        opt.step()
