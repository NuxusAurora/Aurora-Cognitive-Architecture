"""No action labels. Find the corresponding utterance among 1,024 unseen candidates."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import unicodedata

import torch
from torch.nn import functional as F

from brain.domain import clean
from brain.episodic import EpisodeEncoder
from brain.meaning import fit_metric
from .meaning_massive import MASSIVE, SEEDS, order


LANGUAGES = (("zh-TW", "de-DE"), ("zh-CN", "en-US"))


def load_pairs(archive, languages):
    def load(locale):
        parts = {"train": {}, "test": {}}
        for row in map(json.loads, archive.extractfile(f"1.0/data/{locale}.jsonl")):
            if row["partition"] in parts:
                text = clean(unicodedata.normalize("NFKC", row["utt"]).casefold())
                parts[row["partition"]][str(row["id"])] = text
        return parts

    a, b = map(load, languages)
    for part, count in (("train", 11514), ("test", 2974)):
        if len(a[part]) != count or a[part].keys() != b[part].keys():
            raise ValueError("不同语言的编号不一致。")
        yield {key: (text, b[part][key]) for key, text in a[part].items()}


def select(rows, seed, count):
    pairs, seen_left, seen_right = [], set(), set()
    for key in sorted(rows, key=lambda k: order(seed, k)):
        a, b = rows[key]
        if a and b and a != b and a not in seen_left and b not in seen_right:
            seen_left.add(a)
            seen_right.add(b)
            pairs.append((a, b))
            if len(pairs) == count:
                return pairs
    raise ValueError("互异配对不足。")


def split_pairs(train, test, count):
    if train.keys() & test.keys():
        raise ValueError("训练编号进入测试。")
    used = {t for pair in train.values() for t in pair}
    held = {k: p for k, p in test.items() if used.isdisjoint(p)}
    return select(held, "held-out", count)


def ranks(scores):
    """Count every tie against the target, including near-ties from matrix roundoff."""
    if not torch.isfinite(scores).all():
        raise ValueError("无效比较分数。")
    return (scores >= scores.diagonal()[:, None] - 1e-12).sum(1)


def evaluate(train, left, right, novel):
    # Each candidate is encoded independently. The diagonal contains the reference IDs.
    a, b = F.normalize(train, dim=2).unbind(1)
    x, y = F.normalize(left), F.normalize(right)
    chosen = (x @ a.T).argmax(1)
    broken = torch.stack((train[:, 0], train[:, 1].roll(1, 0)), 1)
    ranking = {"original": ranks(x @ y.T), "nearest": ranks(b[chosen] @ y.T),
               "aligned": ranks(fit_metric(train).similarity(left, right)),
               "mispaired": ranks(fit_metric(broken).similarity(left, right))}

    def summarize(mask):
        reference = ranking["original"][mask] == 1
        result = {"n": int(mask.sum())}
        for name, values in ranking.items():
            hit = values[mask] == 1
            result[name] = {"top1": int(hit.sum()), "top10": int((values[mask] <= 10).sum()),
                            "gain": int((~reference & hit).sum()), "loss": int((reference & ~hit).sum())}
        return result

    return {"all": summarize(torch.ones_like(novel)), "no_shared_char": summarize(novel)}


def run(archive, languages, encoder):
    train, test = load_pairs(archive, languages)
    held = split_pairs(train, test, 1024)
    supports = [select(train, f"pair/{seed}", 720) for seed in SEEDS]
    words = list(dict.fromkeys(t for data in supports for pair in data for t in pair))
    bank = dict(zip(words, encoder.encode(words)))
    left, right = (encoder.encode(list(side)).double() for side in zip(*held))
    novel = torch.tensor([not any(c.isalnum() and c in b for c in a) for a, b in held])
    trials = []
    for seed, pairs in zip(SEEDS, supports):
        features = torch.stack([bank[t] for pair in pairs for t in pair]).reshape(len(pairs), 2, -1)
        trials.append({"seed": seed, **evaluate(features.double(), left, right, novel)})
    return {"languages": languages, "pairs": 720, "results": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Optional frozen 0.5B, otherwise character features")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != MASSIVE:
        raise ValueError("需要官方 MASSIVE 1.0 压缩包。")
    torch.set_num_threads(1)
    encoder = EpisodeEncoder()
    if args.model_dir:
        from brain.backbone import FrozenBackbone
        from brain.meaning_encoder import ContextEncoder
        encoder = ContextEncoder(FrozenBackbone(args.model_dir, args.device))
    with tarfile.open(args.archive, "r:gz") as archive:
        reports = [run(archive, names, encoder) for names in LANGUAGES]
    print(json.dumps({"archive": MASSIVE, "encoder": encoder.signature, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
