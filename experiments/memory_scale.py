"""Scale an isolated dense memory page. No backbone, user state or published wide files."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import median
import tempfile
from time import perf_counter

from safetensors.torch import load, save
import torch

from brain.content import ContentNetwork, DEFAULT_HIDDEN
from brain.content_codec import encode, payload
from brain.content_training import fit_fields
from brain.learning import PAGE_PAYLOAD, learn
from brain.preferences import DENSE_KEYS
from brain.weights import load_weights, weight_bytes
from .portable_capacity import synthetic


WIDTHS = (192, 384, 768, 1536, 3072)
# Optional follow-ups bracket the first successful width and match the size of three normal pages.
SUPPORTED_WIDTHS = sorted((*WIDTHS, *range(224, 384, 32), 576))
COUNTS = (420, 660, 900, 1200)
SEEDS = (33, 1212, 2026)
STEPS = 180


def trial_bytes(model):
    """Four rounded tensors. The experimental container is rejected by the normal loader."""
    tensors = {name: value.half() for name, value in model.state_dict().items()}
    return save(tensors, metadata={"experiment": "single-dense-page"})


def read_trial(data, width, *, service=False):
    page = ContentNetwork(hidden_size=width, dense=True, service=service)
    page.load_state_dict(load(data), strict=True)
    return page.eval()


def score(model, expected):
    if set(model.keys) != set(expected):
        raise AssertionError("Mismatched field set")
    active = sum(bool(values) for values in expected.values())
    missed = wrong = empty_errors = 0
    for key, values in expected.items():
        actual = model.read(key)
        if not values:
            empty_errors += actual != []
        elif actual is None:
            missed += 1
        elif actual != values:
            wrong += 1
    return {"active": active, "active_exact": active - missed - wrong, "unreadable": missed,
            "wrong": wrong, "empty": len(expected) - active, "empty_errors": empty_errors,
            "exact": not (missed or wrong or empty_errors)}


def transfer(root, data):
    source = root / "train" / "weights.safetensors"
    target = root / "eval" / source.name
    source.parent.mkdir()
    target.parent.mkdir()
    source.write_bytes(data)
    shutil.copyfile(source, target)
    if target.read_bytes() != data:
        raise AssertionError("Weight transfer changed the snapshot")
    return target


def sample(count, seed, width, *, steps=STEPS):
    """width=None is the existing automatic paging policy, a separate control."""
    if steps < 1 or (width is None and steps != STEPS):
        raise ValueError("Only the single-page experiment accepts a custom positive step limit")
    fields, edits = synthetic(count, seed)
    expected = {key: fields.get(key, []) for key in DENSE_KEYS}
    encoded = sum(len(encode(payload(values), True)) - 1 for values in expected.values())
    start = perf_counter()
    if width is None:
        candidate, report = learn(None, edits)
    else:
        candidate, report = fit_fields(expected, steps, hidden_size=width, dense=True)
    seconds = perf_counter() - start
    if not candidate.dense:
        raise AssertionError("The automatic control did not use dense encoding")
    params = sum(p.numel() for p in candidate.parameters())
    data = weight_bytes(candidate) if width is None else trial_bytes(candidate)
    del candidate

    with tempfile.TemporaryDirectory(prefix="aca-scale-") as folder:
        path = transfer(Path(folder), data)
        reader = load_weights(path) if width is None else read_trial(path.read_bytes(), width)
        timings = []
        result = score(reader, expected)
        for _ in range(3):
            start = perf_counter()
            repeated = score(reader, expected)
            timings.append(1000 * (perf_counter() - start))
            if repeated != result:
                raise AssertionError("Reading changed the result")
        if path.read_bytes() != data:
            raise AssertionError("Evaluation modified the file")
    if width is None:
        if not result["exact"]:
            raise AssertionError("Published control lost content")
    elif result["exact"] != all(report["checks"].values()):
        raise AssertionError("Training checks disagree with the independently loaded reader")
    return {"arm": "paged" if width is None else "single", "width": DEFAULT_HIDDEN if width is None else width,
            "count": count, "seed": seed, "pages": report.get("pages", 1), "parameters": params,
            "tensor_bytes": 2 * params, "sha256": hashlib.sha256(data).hexdigest(),
            "payload_symbols": report.get("encoded_symbols", encoded),
            "single_over_budget": encoded > PAGE_PAYLOAD, "limit": steps, "steps": report["steps"],
            "fit_s": round(seconds, 4), "read_ms": round(median(timings), 3), **result}


def summarize(rows, counts, seeds, widths, steps):
    expected = set(product(counts, seeds, widths))
    cells = {}
    for row in rows:
        width = row["width"] if row["arm"] == "single" else None
        key = (row["count"], row["seed"], width)
        if (key not in expected or key in cells or row["limit"] != steps
                or row["arm"] not in ("single", "paged")
                or (width is None and row["width"] != DEFAULT_HIDDEN)):
            raise ValueError(f"Unexpected, mixed or repeated trial: {key}")
        cells[key] = row
    if cells.keys() != expected:
        raise ValueError(f"Missing {len(expected - cells.keys())} trial(s)")
    result = []
    for count, width in product(counts, widths):
        trials = [cells[count, seed, width] for seed in seeds]
        successful = [r["read_ms"] for r in trials if r["exact"]]
        result.append({"count": count, "arm": trials[0]["arm"], "width": trials[0]["width"],
                       "parameters": sorted({r["parameters"] for r in trials}),
                       "passed": len(successful), "total": len(trials),
                       "steps": median(r["steps"] for r in trials),
                       "fit_s": median(r["fit_s"] for r in trials),
                       "read_ms": median(successful) if successful else None})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--counts", type=int, nargs="+", default=COUNTS)
    parser.add_argument("--widths", type=int, nargs="+", choices=SUPPORTED_WIDTHS, default=WIDTHS)
    parser.add_argument("--mode", choices=("all", "single", "paged"), default="all")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--summary", type=Path, help="Verify and aggregate a run with the same options")
    args = parser.parse_args()
    if any(not 42 <= n <= 1200 for n in args.counts):
        parser.error("Use 42–1200 records for the dense six-field comparison.")
    if args.steps < 1 or (args.mode != "single" and args.steps != STEPS):
        parser.error("A custom step limit must be positive and requires --mode single.")
    if any(len(values) != len(set(values)) for values in (args.counts, args.seeds, args.widths)):
        parser.error("Each count, seed and width must appear only once.")
    torch.set_num_threads(2)
    widths = [] if args.mode == "paged" else list(args.widths)
    if args.mode != "single":
        widths.append(None)
    if args.summary:
        with args.summary.open(encoding="utf-8-sig") as source:
            report = summarize(map(json.loads, source), args.counts, args.seeds, widths, args.steps)
        print(json.dumps(report, allow_nan=False, indent=2))
        return
    for seed in args.seeds:
        for count in args.counts:
            for width in widths:
                print(json.dumps(sample(count, seed, width, steps=args.steps), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
