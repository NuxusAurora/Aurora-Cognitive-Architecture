"""Can context prediction alone order non-co-occurring features by relatedness?"""
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from brain.concept_weights import feature_inputs
from .concept_transfer import check, materials


def panel(seed):
    rng = random.Random(seed)
    base, groups, cases = materials(rng, 4)
    occupied = set(base).union(*base.values())
    tags = [str(i) for i in rng.sample(range(10000000, 99999999), 100) if str(i) not in occupied][:4]
    cohorts = {}
    for arm in ("original", "swapped", "mixed"):
        rows = {}
        for i, group in enumerate(groups):
            for j, name in enumerate(group):
                # Original pairs 0+1 and 2+3, then 0+2 and 1+3. In the null
                # condition each of the four leaves gets three of each context.
                side = {"original": i // 2, "swapped": i % 2, "mixed": j % 2}[arm]
                rows[name] = base[name] | set(tags[2 * side:2 * side + 2])
        cohorts[arm] = rows
    counts = [Counter(f for row in rows.values() for f in row) for rows in cohorts.values()]
    check(counts[0] == counts[1] == counts[2], "frequencies changed")
    pairs = [[(a, b) for index, _, a, b, _ in cases if index == i] for i in range(4)]
    probes = []
    for i, group in enumerate(pairs):
        for j, (a, b) in enumerate(group):
            c, d = pairs[i ^ 1][j][1], pairs[i ^ 2][j][1]
            check(all(counts[0][f] == 3 for f in (a, b, c, d)), "unequal support")
            check(not any(a in row and {b, c, d} & row for row in base.values()), "direct co-occurrence")
            probes.append((a, b, c, d))
    return cohorts, probes


def encode(state, features):
    return torch.tanh(F.linear(feature_inputs(features), state["hidden"], state["bias"]))


def fit(rows, seed):
    """Only a multiset of observed features per work. No group labels or held-out pairs."""
    terms = sorted(set().union(*rows.values()))
    incidence = torch.tensor([[int(f in row) for row in rows.values()] for f in terms], dtype=torch.float32)
    # Multiplicities equal training on each ordered pair of different features.
    counts = incidence @ incidence.T
    counts.fill_diagonal_(0)
    rng = torch.Generator().manual_seed(seed)
    x = feature_inputs(terms)
    hidden = torch.nn.Parameter(torch.randn(32, x.shape[1], generator=rng) / x.shape[1]**0.5)
    bias = torch.nn.Parameter(torch.zeros(32))
    output = torch.nn.Parameter(torch.zeros(len(terms), 32))
    initial = {"hidden": hidden.detach().clone(), "bias": bias.detach().clone()}
    optimizer = torch.optim.Adam([hidden, bias, output], lr=0.01)
    for _ in range(120):
        h = torch.tanh(F.linear(x, hidden, bias))
        log_probs = F.log_softmax(F.linear(h, output), -1)
        loss = -(counts * log_probs).sum() / counts.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    trained = {"hidden": hidden.detach(), "bias": bias.detach()}
    return terms, incidence, counts, initial, trained


def similarities(terms, vectors, probes):
    index = {f: i for i, f in enumerate(terms)}
    groups = F.normalize(vectors, dim=1)[torch.tensor([[index[f] for f in row] for row in probes])]
    return (groups[:, :1] * groups[:, 1:]).sum(-1)


def metrics(sim, *, swapped=False):
    fine, near, far = sim.T
    if swapped:
        near, far = far, near
    first, second = fine > near + 1e-6, near > far + 1e-6
    return {"exact": int((first & second).sum()), "fine": int(first.sum()), "parent": int(second.sum()),
            "mean_cosines": [float(v.mean()) for v in (fine, near, far)]}, first & second


def study(root, seed):
    worlds, probes = panel(seed)
    result = {"seed": seed, "total": len(probes)}
    joint = {}
    for arm, rows in worlds.items():
        terms, incidence, counts, initial, trained = fit(rows, seed + 10000)
        # Only the learned projection crosses this boundary. The output vocabulary
        # and incidence matrix are used for baselines, never for neural similarity.
        path = root / "train" / arm
        path.parent.mkdir(exist_ok=True)
        save_file(trained, path)
        copy = root / "eval" / arm
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(path.read_bytes())
        keys = sorted({f for row in probes for f in row})
        learned = encode(load_file(copy), keys)
        check(torch.equal(learned, encode(trained, keys)), "restart mismatch")
        conditions = {"incidence": similarities(terms, incidence, probes),
                      "context": similarities(terms, counts, probes),
                      "initial": similarities(keys, encode(initial, keys), probes),
                      "learned": similarities(keys, learned, probes)}
        result[arm] = {}
        for method, sim in conditions.items():
            values, hits = metrics(sim, swapped=arm == "swapped")
            result[arm][method] = values
            if arm != "mixed":
                joint[method] = joint[method] & hits if method in joint else hits
    result["both_orders"] = {method: int(mask.sum()) for method, mask in joint.items()}
    return result


def main():
    torch.set_num_threads(1)
    for seed in range(6100, 6120):
        with tempfile.TemporaryDirectory() as directory:
            result = study(Path(directory), seed)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
