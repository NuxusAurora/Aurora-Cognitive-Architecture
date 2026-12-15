"""Source-level recall of unstructured notes with named and anonymous paraphrases."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile

import torch
from torch.nn import functional as F

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.hippocampus import _address, strength
from brain.runtime import open_brain
from .fast_capacity import T0, project, ranks


FIXTURES = Path(__file__).parent / "fixtures" / "narratives-v1"


def distractors(n):
    places = ("河岸岗亭", "音乐教室", "旧阅览室", "露台边", "食堂后门", "渡口", "井台旁", "候车棚")
    objects = ("茶碟", "琴谱", "纸伞", "花架", "木匣", "帆布", "包裹", "铁夹", "抄表簿", "胶带")
    actions = ("清晨把它擦干重新排好", "午后检查边缘有无松动", "晚饭后给它换过位置",
               "周末将表面的尘土扫净", "巡查时垫上一层纸", "闭馆前核对了数量")
    notes = [f"在{place}看到一件{obj}，值班员{action}。" for place in places for obj in objects for action in actions]
    random.Random(314159).shuffle(notes)
    if n > len(notes):
        raise ValueError("Requested more unique distractors than the corpus has")
    return notes[:n]


def summarize(scores, targets, gains):
    metrics = ranks(scores, targets, [str(i) for i in range(len(gains))], gains)
    return {"top1": metrics["top1"], "top5": metrics["top5"], "count": metrics["count"],
            "mrr": round(metrics["reciprocal_sum"] / metrics["count"], 4)}


def database_copy(state, destination):
    destination.mkdir()
    for filename in ("episodes.sqlite3", "cortex.sqlite3"):
        with closing(sqlite3.connect(state / filename)) as src, closing(sqlite3.connect(destination / filename)) as dst:
            src.backup(dst)


def study(encoder, root):
    observations = json.loads((FIXTURES / "observations.json").read_text(encoding="utf-8"))
    probes = json.loads((FIXTURES / "probes.json").read_text(encoding="utf-8"))
    state = root / "source"
    added = 0
    noise = distractors(384)
    rows_by_count, ablation, expected_public = {}, {}, {}
    with open_brain(state, encoder, clock=lambda: T0) as (fast, _):
        for record in observations:
            event_id = fast.remember(record["text"], source=record["source"])
            if event_id != record["id"] or fast.ledger.get(event_id).claim is not None:
                raise AssertionError("Narrative unexpectedly created a structured fact or changed its source ID")
        # Read held-out queries only for evaluation, after all target observations have been encoded.
        features = {kind: encoder.encode([row[kind] for row in probes]) for kind in ("named", "anonymous")}
        targets = torch.tensor([row["id"] - 1 for row in probes])
        for count in (0, 32, 128, 384):
            for i in range(added, count):
                fast.remember(noise[i], source=f"干扰记录/{i+1}")
            added = count
            rows = fast.ledger.factors(T0)
            keys = torch.stack([torch.from_numpy(r["key"]) for r in rows])
            codes = torch.stack([_address(r["id"]) for r in rows])
            gains = torch.tensor([strength(r, T0) for r in rows])
            summaries = {}
            for kind, qs in features.items():
                for method in ("hebb", "cosine", "competitive8"):
                    scores = project(keys, codes, qs, gains, method)
                    summaries[f"{kind}/{method}"] = summarize(scores, targets, gains)
                    if kind == "anonymous" and count == 384 and method != "cosine":
                        expected_public[method] = [int(i)+1 for i in scores[:,0].argsort(descending=True)
                                                   if scores[i,0] > 0.035][:5]
                if count == 384:
                    for i, component in enumerate(("context", "token")):
                        k = F.normalize(keys.chunk(2, dim=1)[i], dim=-1)
                        q = F.normalize(qs.chunk(2, dim=1)[i], dim=-1)
                        ablation[f"{kind}/{component}"] = summarize(project(k, codes, q, gains, "competitive8"),
                                                                    targets, gains)
            rows_by_count[count] = summaries
    verified = {}
    for method, expected in expected_public.items():
        replica = root / method
        database_copy(state, replica)
        with open_brain(replica, encoder, clock=lambda: T0) as (fast, _):
            fast.ledger.configure_fast(method)
            findings = fast.recall(probes[0]["anonymous"], 5)
            got = [f["id"] for f in findings]
            if got != expected or any(f["kind"] != "experience" or not f["source"] for f in findings):
                raise AssertionError((method, expected, got))
            verified[method] = got
    return {"notes": len(observations), "unstructured": len(observations), "by_distractors": rows_by_count,
            "component_ablation_at_384": ablation, "public_recall_ids_verified": verified, "model": encoder.describe()}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--temp-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-narratives-") as folder:
        print(json.dumps(study(FrozenBackbone(args.model_dir, args.device), Path(folder)),
                         ensure_ascii=False, indent=2))
