"""Measure natural question routing on a single isolated numeric checkpoint."""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from brain.console import configure_output
from .continual import read_snapshot, train_snapshots


FIXTURE = Path(__file__).parent / "fixtures"
DIGESTS = {
    "v1": {"events": "8a9ef11dc3da67691ed280bcc7e53c69dd3ad3250d0f869adf8ba3e6d4b3c238",
           "probes": "fb501fa0fdd770eeef4c3a4ba902ac244399dcd6feff01fe18ae8456c4378551"},
    "confirm": {"events": "0da09698a117b8d0f7c7d5f2bfc076ee4036b53193bf1b7dc6263d8ee74dfc41",
                "probes": "82e579e739bc5678e57fb1ec913c764864fb37bb13d93cd2f7ac1c3ca6ed6a71"},
    "dev2": {"events": "4f4a8fc38fd1493e43aa345ca5f22350a7eb107e91770923dfa7dfa8cf4a10fb",
             "probes": "f169a32e53b17009425eb8fe76c403321a4d451e183f3af1366f45884ba4b8de"},
    "check2": {"events": "56fb29d1bea49e3470720de871c41b9a95d0b4ab18ac5c707512a87d19f60107",
               "probes": "043cc2fe24d42dbe56fe399d8e039d71879517a2e868f11592dedcf576ccb317"},
}


def material(suite, name):
    content = (FIXTURE / f"question-roles-{suite}" / f"{name}.json").read_text(encoding="utf-8")
    if hashlib.sha256(content.encode()).hexdigest() != DIGESTS[suite][name]:
        raise ValueError(f"Question role fixture changed: {name}")
    return json.loads(content)


def expected(value):
    return {(value, True)} if value is not None else set()


def score(probes, predictions, clarified=None):
    keys = probes["keys"]
    by_group = defaultdict(Counter)
    if clarified is None:
        clarified = [False] * len(predictions)
    for (group, _, index), result, asked in zip(probes["questions"], predictions, clarified, strict=True):
        person, field, value = keys[index] if index is not None else (None, None, None)
        answer = {tuple(label) for label in result}
        gold = expected(value)
        others = {v for s, _, v in keys if s != person and v is not None}
        other_fields = {v for _, r, v in keys if r != field and v is not None}
        if asked and answer:
            raise ValueError("Clarification must not return a fact")
        totals = by_group[group]
        totals["questions"] += 1
        totals["exact"] += int(answer == gold)
        totals["refused_known"] += int(bool(gold) and not answer)
        totals["other_person"] += int(bool(gold) and any(v in others for v, _ in answer - gold))
        totals["other_field"] += int(bool(gold) and any(v in other_fields for v, _ in answer - gold))
        totals["clarified"] += int(asked)
        totals["answered_unknown"] += int(not gold and bool(answer))
    return by_group


def acceptance(resolved, focused, key_scores):
    """Apply the per-cohort protocol. Cold reads already check the zero-value control."""
    checks = {"keys": all(row["exact"] == row["questions"] for row in key_scores.values())}
    for group, minimum in (("direct", 6), ("indirect", 8), ("speaker_target", 5)):
        row = resolved[group]
        required = minimum if "missing" in resolved else 0
        checks[group] = (row["exact"] >= max(required, focused[group]["exact"])
                         and not row["other_person"] and not row["other_field"])
    for group in ("unknown", "ambiguous", "missing"):
        if group in resolved:
            row = resolved[group]
            checks[group] = not row["answered_unknown"] and (group == "unknown" or row["clarified"] >= 5)
    return checks


def run(root, model_dir, device, suite):
    events = material(suite, "events")["events"]
    identity, model, rounds = train_snapshots([events], model_dir, device, root, "roles", "typed_binding")
    if rounds[0]["status"] != "promoted":
        raise AssertionError(f"Typed checkpoint was not published: {rounds[0]}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    probes = material(suite, "probes")
    archive = root / "round-1" / "cortex.sqlite3"
    active = rounds[0]["active"]
    questions = [text for _, text, _ in probes["questions"]]
    actual = read_snapshot(model_dir, device, archive, questions, identity, active)
    focused = read_snapshot(model_dir, device, archive, questions, identity, active, focus_roles=True)
    resolved = read_snapshot(model_dir, device, archive, questions, identity, active, resolve_roles=True)
    keys = [[person, field] for person, field, _ in probes["keys"]]
    control = read_snapshot(model_dir, device, archive, keys, identity, active, key_control=True)
    key_scores = defaultdict(Counter)
    for (_, _, value), labels in zip(probes["keys"], control["predictions"], strict=True):
        section = key_scores["known" if value is not None else "unknown"]
        section["exact"] += int({tuple(label) for label in labels} == expected(value))
        section["questions"] += 1
    previous = score(probes, focused["predictions"])
    candidate = score(probes, resolved["predictions"], resolved["clarified"])
    return {"suite": suite, "model": model, "active": active, "fixture_sha256": DIGESTS[suite],
            "by_group": score(probes, actual["predictions"]), "focused": previous, "resolved": candidate,
            "explicit_keys": key_scores, "zero_readout_answers": actual["zero_readout_answers"],
            "checks": acceptance(candidate, previous, key_scores)}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--suite", choices=DIGESTS, default="v1")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-roles-") as folder:
        result = run(Path(folder), args.model_dir, args.device, args.suite)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not all(result["checks"].values()):
            raise SystemExit(1)
