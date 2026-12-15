"""Six independent single-record additions to one nearly full dense page."""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

import torch

from brain.content import DEFAULT_HIDDEN
from brain.content_codec import encode, payload
from brain.content_training import fit_fields
from brain.learning import PAGE_PAYLOAD, learn
from brain.preferences import DENSE_KEYS
from .memory_scale import SEEDS, STEPS, SUPPORTED_WIDTHS, WIDTHS, read_trial, score, transfer, trial_bytes
from .portable_capacity import synthetic


def continue_fit(expected, previous, width):
    # Same split as brain.learning._fit_page. A fresh candidate must keep the experimental width.
    budget = 35
    model, report = fit_fields(expected, budget, previous=previous, hidden_size=width, dense=True)
    if all(report["checks"].values()):
        return model, report["steps"], False, True
    model, report = fit_fields(expected, STEPS - budget, hidden_size=width, dense=True)
    return model, budget + report["steps"], True, all(report["checks"].values())


def checked_copy(data, width, expected):
    with tempfile.TemporaryDirectory(prefix="aca-append-") as folder:
        path = transfer(Path(folder), data)
        reader = read_trial(path.read_bytes(), width)
        result = score(reader, expected)
        if path.read_bytes() != data:
            raise AssertionError("Append evaluation modified the file")
        return reader, result


def append_trials(seed, width, *, count=414):
    fields, _ = synthetic(count, seed)
    baseline = {k: fields.get(k, []) for k in DENSE_KEYS}
    _, edits = synthetic(count + 6, seed)
    trials = []
    # Synthetic strings have no event links. Each branch adds one new value to a different field.
    for edit in edits[count:]:
        expected = {**baseline, edit.key: [*baseline[edit.key], (edit.value, edit.positive)]}
        symbols = sum(len(encode(payload(v), True)) - 1 for v in expected.values())
        if symbols > PAGE_PAYLOAD:
            raise ValueError("Append would exceed the normal page budget")
        trials.append((edit, expected, symbols))
    original, report = fit_fields(baseline, STEPS, hidden_size=width, dense=True)
    data = trial_bytes(original)
    previous, initial = checked_copy(data, width, baseline)
    if not initial["exact"] or not all(report["checks"].values()):
        raise AssertionError("Invalid starting page")
    rows = []
    for edit, expected, symbols in trials:
        start = perf_counter()
        candidate, steps, rebuilt, valid = continue_fit(expected, previous, width)
        seconds = perf_counter() - start
        updated = trial_bytes(candidate)
        _, result = checked_copy(updated, width, expected)
        if valid != result["exact"] or trial_bytes(previous) != data:
            raise AssertionError("Append check disagreed or the starting page changed")
        if width == DEFAULT_HIDDEN:
            live, normal = learn(previous, [edit])
            if (normal["pages"] != 1 or normal["steps"] != steps or normal["rebuilt"] != rebuilt
                    or normal["encoded_symbols"] != symbols or trial_bytes(live.pages[0]) != updated):
                raise AssertionError("Experimental update differs from normal learning")
        rows.append({"key": edit.key, "records": sum(map(len, expected.values())),
                     "payload_symbols": symbols, "steps": steps, "rebuilt": rebuilt,
                     "fit_s": round(seconds, 4), **result})
    return {"seed": seed, "width": width, "initial": count,
            "checked_against_learn": width == DEFAULT_HIDDEN, "trials": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", choices=SUPPORTED_WIDTHS, default=WIDTHS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for seed in SEEDS:
        for width in args.widths:
            print(json.dumps(append_trials(seed, width), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
