"""Paired held-out episode recall across fast-memory capacities."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from brain.console import configure_output
from brain.domain import Claim
from brain.fast_weights import DEFAULT_FAST_METHOD, competitive_activation
from brain.hippocampus import _address, encode_keys, read_weights, strength


SIZES = (16, 64, 192, 384)
ALL_QUERY_SIZES = (384, 672)
SEEDS = {"dev": (13, 37), "confirm": (71, 97, 127)}
METHODS = ("hebb", "cosine", "ridge", "sparse8", "local_ridge8", "competitive8")
DAY = 86400
T0 = 1_800_000_000.0
QUESTIONS = {
    "代号": ("名册上，{}使用哪个行动代号？", "想联系{}，要报出什么呼号？"),
    "驻地": ("要到哪处驻地探望{}？", "{}平日驻守在哪里？"),
    "颜色": ("{}登记过哪种颜色？", "哪种色调对应{}？"),
}


@dataclass(frozen=True)
class Item:
    subject: str
    relation: str
    value: str

    @property
    def text(self):
        return f"{self.subject}的{self.relation}是{self.value}。"


def corpus(seed, count):
    rng = random.Random(seed)
    people = [a + b for a in "陆钟秋洛秦周段纪沈苏林谭韩邵顾庄" for b in "绫秋砚宁禾澄珩沅朔林梨桐原亭"]
    rng.shuffle(people)
    # Balance the three relations while allowing repeated people at the smallest capacity.
    records = []
    values = [a + b for a in "棠栀岩海沙墨柳雁竹藤琥青银松薄茉" for b in "港湾岬汀塔帆岛驿岭泉瓦亭原谷亭楼"]
    values = sorted(set(values))
    for start in range(0, len(people), 12):
        chunk = []
        for s in people[start:start + 12]:
            for relation in QUESTIONS:
                suffix = {"代号": "号", "驻地": "站", "颜色": "色"}[relation]
                chunk.append(Item(s, relation, rng.choice(values) + suffix))
        rng.shuffle(chunk)
        records.extend(chunk)
        if len(records) >= count:
            return records[:count]
    raise ValueError("Requested capacity exceeds the declared corpus")


def project(keys, codes, queries, gains, method):
    # Matrix columns correspond to independent queries. All operands are numeric.
    similarity = keys @ queries.T
    if method == "cosine":
        return similarity * gains[:, None]
    if method == "ridge":
        gram = keys @ keys.T
        gram.diagonal().add_(0.1)
        activations = torch.cholesky_solve(similarity, torch.linalg.cholesky(gram))
    elif method == "competitive8":
        activations = competitive_activation(similarity, gains)
    elif method in {"sparse8", "local_ridge8"}:
        values, indices = similarity.topk(min(8, len(keys)), dim=0)
        if method == "local_ridge8":
            selected = keys[indices.T]
            gram = selected @ selected.transpose(1, 2)
            gram.diagonal(dim1=1, dim2=2).add_(0.1)
            values = torch.cholesky_solve(values.T.unsqueeze(-1), torch.linalg.cholesky(gram)).squeeze(-1).T
        activations = torch.zeros_like(similarity).scatter_(0, indices, values)
    elif method == "hebb":
        activations = similarity
    else:
        raise ValueError(method)
    return codes @ (codes.T @ (gains[:, None] * activations))


def ranks(scores, targets, subjects, gains, *, include_misses=False):
    eligible = (scores > 0.035) & (gains[:, None] > 0.035)
    ranked = scores.masked_fill(~eligible, -torch.inf).argsort(dim=0, descending=True, stable=True)
    inverse = torch.empty_like(ranked)
    inverse.scatter_(0, ranked, torch.arange(1, len(scores) + 1)[:, None].expand_as(ranked))
    q = torch.arange(len(targets))
    hits = eligible[targets, q]
    pos = inverse[targets, q]
    best = ranked[0]
    wrong_person = sum(bool(eligible[best[i], i]) and subjects[int(j)] != subjects[int(t)]
                       for i, (j, t) in enumerate(zip(best, targets)))
    first = (pos == 1) & hits
    result = {"top1": int(first.sum()), "top5": int(((pos <= 5) & hits).sum()),
              "reciprocal_sum": float((hits / pos.float()).sum()), "other_person_first": wrong_person,
              "count": len(targets)}
    if include_misses:
        result["missed_queries"] = torch.where(~first)[0].tolist()
    return result


def inputs(encoder, items):
    keys = []
    for start in range(0, len(items), 32):
        batch = items[start:start + 32]
        observations = [(it.text, Claim(it.subject, it.relation, it.value)) for it in batch]
        keys.extend(encode_keys(encoder, observations))
    texts = [template.format(it.subject) for it in items for template in QUESTIONS[it.relation]]
    return torch.stack(keys), encoder.encode(texts)


def study_seed(encoder, seed, sizes=SIZES, *, all_queries=False):
    items = corpus(seed, max(sizes))
    keys, probes = inputs(encoder, items)
    codes = torch.stack([_address(i + 1) for i in range(len(items))])
    rows = [{"id": i + 1, "key": key.numpy(), "importance": 0.8, "gain": 1., "last_use": T0, "hits": 0}
            for i, key in enumerate(keys)]
    gains = torch.tensor([strength(r, T0) for r in rows])
    result = []
    for n in sizes:
        rng = random.Random(seed * 1000 + n)
        sample = range(n) if all_queries else sorted(rng.sample(range(n), min(64, n)))
        targets = torch.tensor([i for i in sample for _ in range(2)])
        q = probes[[k for i in sample for k in (2*i, 2*i + 1)]]
        by_method = {}
        for method in METHODS:
            tick = time.perf_counter()
            scores = project(keys[:n], codes[:n], q, gains[:n], method)
            ms = 1000 * (time.perf_counter() - tick)
            if method in {"hebb", "competitive8"}:
                direct = read_weights(rows[:n], q[0], T0, method)
                batched = {i + 1: float(s) for i, s in enumerate(scores[:, 0]) if s > 0.035}
                if direct.keys() != batched.keys() or max((abs(direct[k] - v) for k, v in batched.items()),
                                                         default=0.) > 2e-5:
                    raise AssertionError("Batched reference differs from live fast weights")
            zero = project(keys[:n], codes[:n], q[:1], torch.zeros(n), method)
            if torch.count_nonzero(zero):
                raise AssertionError("Ablated connection still emitted an address")
            graded = ranks(scores, targets, [it.subject for it in items[:n]], gains[:n],
                           include_misses=all_queries and method == DEFAULT_FAST_METHOD)
            by_method[method] = {**graded, "batch_ms": round(ms, 3)}
        result.append({"n": n, "methods": by_method})
    return result


def study(encoder, suite, *, all_queries=False):
    sizes = ALL_QUERY_SIZES if all_queries else SIZES
    seeds = {str(seed): study_seed(encoder, seed, sizes, all_queries=all_queries) for seed in SEEDS[suite]}
    aggregate = {}
    for i, n in enumerate(sizes):
        aggregate[n] = {}
        for method in METHODS:
            records = [rounds[i]["methods"][method] for rounds in seeds.values()]
            totals = {k: sum(r[k] for r in records)
                      for k in ("top1", "top5", "reciprocal_sum", "other_person_first", "count")}
            totals["mrr"] = round(totals.pop("reciprocal_sum") / totals["count"], 5)
            aggregate[n][method] = totals
    return {"suite": suite, "model": encoder.describe(), "seeds": seeds, "aggregate": aggregate}


def run(args):
    from brain.backbone import FrozenBackbone
    encoder = FrozenBackbone(args.model_dir, args.device)
    if not getattr(args, "all_queries", False):
        return study(encoder, args.suite)
    from .native_matrix import fingerprints
    before = fingerprints(encoder.model)
    report = study(encoder, args.suite, all_queries=True)
    if (encoder.model.training or report["model"]["trainable_backbone_parameters"]
            or fingerprints(encoder.model) != before):
        raise AssertionError("Full-query study requires an unchanged frozen model")
    material = {seed: [item.text for item in corpus(seed, max(ALL_QUERY_SIZES))] for seed in SEEDS[args.suite]}
    inputs_json = json.dumps([ALL_QUERY_SIZES, QUESTIONS, material, DEFAULT_FAST_METHOD], sort_keys=True)
    report["materials_sha256"] = hashlib.sha256(inputs_json.encode()).hexdigest()
    report["model"].update(unchanged=True, dtype=str(next(encoder.model.parameters()).dtype),
                           torch=str(torch.__version__))
    report["all_queries"] = True
    return report


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--suite", choices=SEEDS, default="dev")
    parser.add_argument("--all-queries", action="store_true",
                        help="Evaluate both questions for every record at 384 and 672 records")
    args = parser.parse_args()
    torch.set_num_threads(1 if args.all_queries else min(4, torch.get_num_threads()))
    print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
