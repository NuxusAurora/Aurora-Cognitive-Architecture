"""Learn coexistence and directional counterevidence from separate measurements."""
import torch
from torch.nn import functional as F

from .concept_paths import reports
from .concept_symbols import MIN_CONFIDENCE
from .evidence_weights import COUNTER
from .experience_objective import Dictionary, fit_dictionary


def absence_reports(events):
    """Only an affirmative report of an explicit test supplies negative evidence."""
    return reports(events, absent=True)[0]


def absence_matrix(profiles, checked, names, cues):
    for title, features in checked.items():
        if features.intersection(profiles.get(title, ())):
            raise ValueError(f"《{title}》同一功能既有肯定记录又被明确否定，请先核对原记忆。")
    return torch.tensor([[f in checked.get(n, ()) for n in names] for f in cues], dtype=torch.float32)


def corroborated_units(h, p):
    """Require two further reliable cue addresses beyond a pair of query cues."""
    prediction = h @ p
    confident = (h.sum(1) >= MIN_CONFIDENCE) & (
        torch.maximum(prediction, 1 - prediction).amin(1) >= MIN_CONFIDENCE)
    agrees = ((prediction[:, None] > .5) == (p[None] > .5)).all(-1)
    return (agrees & confident[:, None]).sum(0) >= 4


def project_sparse(x, absent, steps):
    """Keep single-cue works out of structure learning, then estimate membership only.

    An unmeasured feature must never be copied from a group into the signed targets.
    The proposed columns live exclusively in the general decoder.
    """
    counts = x.sum(0)
    dense, single = counts >= 2, counts == 1
    if not single.any() or int(dense.sum()) < 4:
        return None, {}
    stable = x[:, dense].sum(1) >= 2
    if int(stable.sum()) < 2:
        return None, {}
    core = fit_dictionary(x[stable][:, dense], steps, overlap=True, refine=True, recover=True)
    units = len(core.decoder)
    # Features that have no repeated support in the core receive background only.
    router = x.new_full((len(x), units + 1), -16.)
    router[:, 0] = 0.
    router[stable] = core.router
    decoder = x.new_full((units, x.shape[1]), -8.)
    decoder[:, dense] = core.decoder
    h, p = router.softmax(-1)[:, 1:], core.decoder.sigmoid()
    confirmed = corroborated_units(h, p)
    projected = 0
    for j in single.nonzero().flatten().tolist():
        cue = int(x[:, j].argmax())
        witnesses = x[cue, dense].bool()
        predictions = h[cue] @ p
        group = predictions > .5
        if (int(witnesses.sum()) < 3 or group.all() or not group[witnesses].all()
                or h[cue].sum() < MIN_CONFIDENCE
                or torch.maximum(predictions, 1 - predictions).amin() < MIN_CONFIDENCE):
            continue
        unanimous = x[:, dense][:, group].bool().all(1)
        if (unanimous & absent[:, j].bool()).any():
            continue
        matches = confirmed & ((p > .5) == group).all(1)
        if matches.any():
            decoder[matches, j] = 8.
            projected += 1
    learned = Dictionary(router, decoder, core.gain, core.initial_gain, core.pre_recovery_gain)
    return learned, {"general_fit_works": int(dense.sum()), "single_cue_works": int(single.sum()),
                     "projected_works": projected}


def _alternatives(x, n, steps):
    """Can other measured features jointly predict each checked absence?

    A positive witness precludes using that feature as an alternative. The
    weights for the remaining predictors compete to explain a unit outcome
    on each checked work. Unmeasured outcomes have zero loss.
    """
    possible = x @ x.T == 0
    w = torch.nn.Parameter(x.new_zeros(possible.shape))
    opt = torch.optim.Adam([w], lr=.08)
    for _ in range(min(120, steps)):
        estimate = (w * possible) @ x
        loss = ((estimate - 1).square() * n).sum() + .01 * w.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.clamp_(0, 1)
    alternatives = w.detach() * possible
    count = n.sum(1)
    error = (((alternatives @ x - 1).square() * n).sum(1) / count.clamp_min(1))
    return (alternatives.T >= .5) & (count > 0) & (error <= .1)


def _corroborate(model, x, n, activity, negative, steps):
    # Targeted tests concentrate on one cue or context. In a broad survey,
    # require a competing predictor to explain the measured negative results.
    keep = negative >= .9 * n.sum(1).clamp_min(1)
    if n.any():
        keep[:len(x)] |= _alternatives(x, n, steps)
    with torch.no_grad():
        units = corroborated_units(model.router.softmax(-1)[:, 1:], activity[len(x):])
        pruned = int(((model.counter >= COUNTER) & ~keep).sum())
        model.counter.mul_(keep)
        model.shared.mul_(units[:, None] & units[None, :])
    return {"pruned_counters": pruned, "corroborated_units": int(units.sum())}


def fit_evidence(model, present, absent, steps, *, corroborate=False):
    """A view of a work predicts independent positive and negative observations.

    Integrate over all works. One null outcome per connection shrinks weak
    observations toward no evidence. Missing checks never become negatives.
    A reported presence also counts against a prediction of explicit absence.
    """
    with torch.no_grad():
        memberships = model.decoder.sigmoid()
        activity = torch.cat((present, memberships))
        positive = activity @ present.T
        negative = activity @ absent.T
        overlap = memberships @ memberships.T

    def loss(logits, hits, misses=1.):
        return (hits * F.softplus(-logits) + misses * F.softplus(logits)).sum()

    heads = [model.witness, model.shared, model.counter]
    opt = torch.optim.Adam(heads, lr=0.15)
    for _ in range(steps):
        objective = (loss(model.witness, positive[:len(present)]) + loss(model.shared, overlap)
                     + loss(model.counter, negative, 1 + positive))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    # Store effective, nonnegative weights so that masking a connection
    # really removes its contribution, including after half precision export.
    with torch.no_grad():
        for head in heads:
            head.sigmoid_()
    if corroborate:
        return _corroborate(model, present, absent, activity, negative, steps)
    return {}
