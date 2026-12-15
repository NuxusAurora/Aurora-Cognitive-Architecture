"""Reproduce the public, offline MASSIVE 1.0 intent and parallel-utterance controls."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tarfile
import unicodedata

import torch
from torch.nn import functional as F

from brain.domain import clean
from brain.episodic import EpisodeEncoder
from brain.meaning import fit_associations
from brain.meaning_feedback import MIN_MARGIN, MIN_SCORE, novelty_cutoff


MASSIVE = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
SEEDS = (33, 1212, 82391)


@dataclass(frozen=True)
class Item:
    key: str
    text: str
    label: str


def load_archive(path, split):
    if split not in ("dev", "test") or hashlib.sha256(path.read_bytes()).hexdigest() != MASSIVE:
        raise ValueError("需要官方 MASSIVE 1.0 压缩包和 dev 或 test 划分。")
    with tarfile.open(path, "r:gz") as archive:
        def load(locale, parts):
            for row in map(json.loads, archive.extractfile(f"1.0/data/{locale}.jsonl")):
                if row["partition"] in parts:
                    text = clean(unicodedata.normalize("NFKC", row["utt"]).casefold())
                    yield row["partition"], Item(str(row["id"]), text, row["intent"])

        chinese = list(load("zh-CN", {"train", split}))
        train = [r for part, r in chinese if part == "train"]
        queries = [r for part, r in chinese if part == split]
        english = [r for _, r in load("en-US", {"train"})]
    if (len(train) != 11514 or len(queries) != {"dev": 2033, "test": 2974}[split]
            or {r.key for r in train} != {r.key for r in english}
            or {r.key for r in queries} & {r.key for r in train}):
        raise ValueError("语料划分无效。")
    return train, english, queries


def order(seed, value):
    return hashlib.sha256(f"{seed}/{value}".encode()).digest()


def examples(rows, seed, shots):
    by_label = defaultdict(dict)
    for item in sorted(rows, key=lambda r: order(seed, r.key)):
        if item.text and len(by_label[item.label]) < shots:
            by_label[item.label].setdefault(item.text, item)
    return [row for key in sorted(by_label) for row in by_label[key].values()]


def parallel(train, english, demos, seed, limit=720):
    """Only the training utterance IDs, never intent labels, pair the two languages."""
    translations = {r.key: r.text for r in train}
    used = {item.text for item in demos}
    seen = set()
    pairs = []
    for item in sorted(english, key=lambda r: order(f"pair/{seed}", r.key)):
        other = translations[item.key]
        if item.text and other and item.text not in used and other not in seen:
            pairs.append((item.text, other))
            used.add(item.text)
            seen.add(other)
            if len(pairs) == limit:
                break
    return pairs


def bigrams(text):
    line = "".join(c for c in text if c.isalnum())
    return set(zip(line, line[1:]))


def held_out(queries, seen):
    return [q for q in queries if q.text not in seen]


def summarize(targets, predictions, mask=None):
    correct = {k: (choice == targets) for k, choice in predictions.items()}
    keep = torch.ones_like(targets, dtype=torch.bool) if mask is None else mask
    report = {"n": int(keep.sum()), **{k: int((v & keep).sum()) for k, v in correct.items()}}
    if "nearest" in correct:
        report["gain"] = int((keep & ~correct["nearest"] & correct["learned"]).sum())
        report["loss"] = int((keep & correct["nearest"] & ~correct["learned"]).sum())
    return report


class Study:
    def __init__(self, train, english, queries, encoder):
        self.labels = sorted({r.label for r in train})
        self.train, self.english, self.queries = train, english, queries
        self.encoder = encoder
        self.bank = {}
        texts = list(dict.fromkeys(r.text for r in queries))
        self.evaluation = dict(zip(texts, encoder.encode(texts)))

    def cache(self, texts):
        # Per-run feature memoization only. Encoding is frozen and independent per input.
        missing = list(dict.fromkeys(t for t in texts if t not in self.bank))
        if missing:
            self.bank.update(zip(missing, self.encoder.encode(missing)))

    def xy(self, rows, labels=None, *, evaluation=False):
        labels = labels or self.labels
        features = self.evaluation if evaluation else self.bank
        return (torch.stack([features[r.text] for r in rows]),
                torch.tensor([labels.index(r.label) if r.label in labels else -1 for r in rows]))

    def closed(self, seed, shots):
        demos = examples(self.train, seed, shots)
        seen = {r.text for r in demos}
        self.cache(r.text for r in demos)
        test = held_out(self.queries, seen)
        x, y = self.xy(demos)
        q, gold = self.xy(test, evaluation=True)
        k = len(self.labels)
        cold = fit_associations(x[:0], y[:0], k).scores(q).topk(2).values
        admitted = (cold[:, 0] >= MIN_SCORE) & (cold[:, 0] - cold[:, 1] >= MIN_MARGIN)
        shuffle = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
        head = fit_associations(x, y, k)
        # Same input rows and regularization, only the supervision changes.
        scrambled = fit_associations(x, y[shuffle], k)
        centroids = F.normalize(F.one_hot(y, k).float().T @ x)
        predictions = {"nearest": y[(q @ x.T).argmax(1)], "centroid": (q @ centroids.T).argmax(1),
                       "learned": head.scores(q).argmax(1), "shuffled": scrambled.scores(q).argmax(1)}
        support = set().union(*(bigrams(t) for t in seen))
        novel = torch.tensor([not (bigrams(r.text) & support) for r in test])
        return {"shots": shots, "examples": len(demos), "untrained_accepted": int(admitted.sum()),
                "all": summarize(gold, predictions),
                "no_bigram": summarize(gold, predictions, novel)}

    def open_set(self, seed):
        known = sorted(self.labels, key=lambda key: order(f"open/{seed}", key))[12:]
        demos = [r for r in examples(self.train, seed, 12) if r.label in known]
        self.cache(r.text for r in demos)
        x, y = self.xy(demos, known)
        test = held_out(self.queries, {r.text for r in demos})
        q, gold = self.xy(test, known, evaluation=True)
        head = fit_associations(x, y, len(known))
        logits = head.scores(q)
        top = logits.topk(2).values
        inside = gold >= 0

        def gate(cutoff):
            accept = (top[:, 0] >= cutoff) & (top[:, 0] - top[:, 1] >= MIN_MARGIN)
            return {"cutoff": cutoff, "accepted": int((inside & accept).sum()),
                    "correct": int((accept & (logits.argmax(1) == gold)).sum()),
                    "false_accept": int((~inside & accept).sum())}

        return {"known": int(inside.sum()), "unknown": int((~inside).sum()),
                "fixed": gate(MIN_SCORE), "strict": gate(.50), "adaptive": gate(novelty_cutoff(head, y))}

    def transfer(self, seed):
        demos = examples(self.english, seed, 4)
        pairs = parallel(self.train, self.english, demos, seed)
        if len(pairs) != 720:
            raise ValueError("缺少无标签配对。")
        self.cache([r.text for r in demos] + [t for p in pairs for t in p])
        x, y = self.xy(demos)
        test = held_out(self.queries, {r.text for r in demos} | {t for p in pairs for t in p})
        q, gold = self.xy(test, evaluation=True)
        aligned = torch.stack([self.bank[t] for pair in pairs for t in pair]).reshape(len(pairs), 2, -1)
        # A cyclic shift is a derangement because both sides have been deduplicated.
        broken = torch.stack([aligned[:, 0], aligned[:, 1].roll(1, 0)], 1)
        choices = {name: fit_associations(x, y, len(self.labels), links).scores(q).argmax(1)
                   for name, links in (("unpaired", None), ("aligned", aligned), ("mispaired", broken))}
        english_support = set().union(*(bigrams(r.text) for r in demos))
        novel = torch.tensor([not (bigrams(r.text) & english_support) for r in test])
        aligned_ok = choices["aligned"] == gold
        base_ok = choices["unpaired"] == gold
        return {"examples": len(demos), "pairs": len(pairs), **summarize(gold, choices),
                "gain": int((aligned_ok & ~base_ok).sum()), "loss": int((base_ok & ~aligned_ok).sum()),
                "no_bigram_with_labels": summarize(gold, choices, novel)}

    def run(self, seed):
        return {"seed": seed, "closed": [self.closed(seed, n) for n in (1, 4, 12)],
                "open": self.open_set(seed), "parallel": self.transfer(seed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model-dir", type=Path, help="Optional frozen 0.5B, otherwise character features")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_archive(args.archive, args.split)
    encoder = EpisodeEncoder()
    if args.model_dir:
        from brain.backbone import FrozenBackbone
        from brain.meaning_encoder import ContextEncoder
        encoder = ContextEncoder(FrozenBackbone(args.model_dir, args.device))
    study = Study(*data, encoder)
    print(json.dumps({"archive": MASSIVE, "split": args.split, "encoder": encoder.signature,
                      "min_score": MIN_SCORE, "min_margin": MIN_MARGIN,
                      "results": [study.run(seed) for seed in SEEDS]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
