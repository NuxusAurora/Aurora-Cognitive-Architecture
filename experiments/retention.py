"""Controlled use-frequency, local decay and correction experiments using isolated identities."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.consolidation import consolidate
from brain.hippocampus import _address, strength
from brain.runtime import ask, open_brain, parameter_answer
from .fast_capacity import DAY, T0, corpus, project, ranks


def fingerprint(events):
    payload = json.dumps([asdict(e) for e in events], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def cohort(encoder, directory):
    distinct = list(dict.fromkeys(it.subject for it in corpus(29, 192)))[:32]
    cases, groups = [], {}
    for i, name in enumerate(distinct):
        high, used = bool(i % 4 >= 2), bool(i % 2)
        group = ("high" if high else "low") + ("_used" if used else "_unused")
        groups.setdefault(group, []).append(i)
        cases.append((name, 0.9 if high else 0.15, used))
    with open_brain(directory, encoder, clock=lambda: T0) as (fast, _):
        for i, (name, importance, _) in enumerate(cases):
            fast.remember(f"{name}的代号是雪盘{i+1}号。", source=f"frequency/{i+1}", importance=importance)
        before = fingerprint(fast.ledger.history())
        # All successful reviews have the same timestamp. This isolates frequency from recency.
        with fast.ledger.transaction():
            for _ in range(4):
                for i, (_, _, used) in enumerate(cases):
                    if used:
                        fast.ledger.get(i + 1)
                        fast.ledger.reinforce([i + 1], T0)
        rows = fast.ledger.factors(T0)
        if any(row["hits"] != (4 if cases[i][2] else 0) or row["last_use"] != T0
               for i, row in enumerate(rows)):
            raise AssertionError("Frequency or recency differs from the assigned condition")
        queries = encoder.encode([f"想联系{name}，需要报出哪个代号？" for name, _, _ in cases])
        codes = torch.stack([_address(r["id"]) for r in rows])
        keys = torch.stack([torch.from_numpy(r["key"]) for r in rows])
        days = {}
        for day in (0, 7, 30, 90):
            gains = torch.tensor([strength(r, T0 + day * DAY) for r in rows])
            scores = {m: project(keys, codes, queries, gains, m) for m in ("hebb", "competitive8")}
            readings = {}
            for name, indices in groups.items():
                target = torch.tensor(indices)
                readings[name] = {"count": len(indices), "strength": round(float(gains[target].mean()), 6),
                                  "above_threshold": int((gains[target] > 0.035).sum())}
                for method, score in scores.items():
                    readings[name][method] = ranks(score[:, target], target, distinct, gains)
            days[day] = readings
        if fingerprint(fast.ledger.history()) != before:
            raise AssertionError("Time or usage changed an observation")
        return {"episodes": len(cases), "assigned_reviews": 4, "source_sha256_preserved": True, "days": days}


def dual_speed(encoder, directory, recipe):
    simulated = [T0]
    with open_brain(directory, encoder, clock=lambda: simulated[0]) as (fast, store):
        fast.ledger.configure_fast("competitive8")
        original = fast.remember("杏荫喜欢沙舟棋。", source="受访者/首次")
        first = consolidate(encoder, fast.ledger, store, recipe=recipe)
        if first["status"] != "promoted":
            raise AssertionError(first)
        q = "杏荫喜欢什么？"
        fast.weaken(original, 0.)
        simulated[0] += 90 * DAY
        direct = fast.ask(q)
        recovered = ask(encoder, fast, store, q)
        if direct["kind"] != "unknown" or recovered.get("route") != "cortex":
            raise AssertionError((direct, recovered))
        positive, = recovered["findings"]
        if (positive["value"], positive["positive"], positive["training_sources"]) != ("沙舟棋", True, [original]):
            raise AssertionError(positive)
        correction = fast.remember("杏荫不再喜欢沙舟棋。", source="受访者/修订", importance=0.1)
        immediate, = fast.ask(q)["findings"]
        if immediate["positive"] or immediate["sources"] != [correction] or immediate["supersedes"] != [original]:
            raise AssertionError(immediate)
        fast.weaken(correction, 0.)
        if ask(encoder, fast, store, q)["kind"] != "unknown":
            raise AssertionError("A retired positive leaked through the ordinary answer route")
        updated = consolidate(encoder, fast.ledger, store)
        if updated["status"] != "promoted":
            raise AssertionError(updated)
        late = ask(encoder, fast, store, q)
        neg, = late["findings"]
        if (late["route"], neg["positive"], neg["training_sources"]) != ("cortex", False, [correction]):
            raise AssertionError(late)
        store.rollback(first["active"])
        if ask(encoder, fast, store, q)["kind"] != "unknown":
            raise AssertionError("An old rollback bypassed newer evidence")
        historical = parameter_answer(encoder, store, q)
        if not historical["findings"][0]["positive"]:
            raise AssertionError(historical)
        store.rollback(updated["active"])
        return {"simulated_days": 90, "first_active": first["active"], "correction_active": updated["active"],
                "zero_fast_answer": direct["kind"], "prior_cortex": positive, "corrected_cortex": neg,
                "ordinary_rollback_stale_answer": "withheld", "preserved_episodes": fast.ledger.watermark(),
                "nll_before": first["metrics"]["language_nll_before"],
                "nll_after": updated["metrics"]["language_nll_after"]}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--recipe", choices=["linear", "contrastive", "binding", "typed_binding"], default="binding")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = FrozenBackbone(args.model_dir, args.device)
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-retention-") as folder:
        path = Path(folder)
        print(json.dumps({"frequency": cohort(encoder, path / "frequency"),
                          "dual_speed": dual_speed(encoder, path / "replay", args.recipe),
                          "model": encoder.describe()}, ensure_ascii=False, indent=2))
