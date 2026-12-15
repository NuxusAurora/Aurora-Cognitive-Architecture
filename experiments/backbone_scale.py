"""Run one frozen, local Qwen checkpoint per process on the same ACA development tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import tempfile
from time import perf_counter

import torch

from brain.console import configure_output
from brain.fast_weights import DEFAULT_FAST_METHOD
from brain.meaning_encoder import ContextEncoder
from . import interaction_behavior, meaning_behavior
from .interaction_material import BRIDGES, CHOICES, REPORT
from .language_panel import text_loss
from .native_scoring import QUESTIONS


def short_questions():
    """The first batch is the original short-answer panel. All later answers are computed."""
    rows = [("original", prompt, answer) for prompt, answer in QUESTIONS]
    rng = random.Random(24611)
    for i in range(16):
        a, b, c, missing = rng.sample("松柏梅兰竹菊荷桃柳杨梨杏", 4)
        x, y, z, new = rng.sample(range(100, 1000), 4)
        ledger = f"原表中{a}组是{x}号，{b}组是{y}号，{c}组是{z}号。后来{b}组改为{new}号。"
        unchanged = (a, str(x)) if i % 2 == 0 else (c, str(z))
        for kind, key, answer in (("revision", b, str(new)), ("unchanged", *unchanged), ("unknown", missing, "未知")):
            rows.append((kind, ledger + f"{key}组现在是几号？只写数字，没有记录只写未知。", answer))
        halls = rng.sample(["东厅", "西厅", "南厅", "北厅"], 3)
        position = i % 3
        rows.append(("link", f"{a}组在{halls[0]}，{b}组在{halls[1]}，{c}组在{halls[2]}。"
                     f"{halls[1]}有{y}个座位，{halls[2]}有{z}个座位，{halls[0]}有{x}个座位。"
                     f"{(a, b, c)[position]}组所在的厅有几个座位？只写数字。", str((x, y, z)[position])))
        total, used, added = rng.sample(range(31, 98), 3)
        total, used = max(total, used), min(total, used)
        rows.append(("arithmetic", f"原有{total}本书，借出{used}本，新购{added}本。现在有几本？只写数字。",
                     str(total - used + added)))
    return rows


def exact_answer(response, expected):
    text = response["text"].strip().removesuffix("。").removesuffix(".")
    return response["ended"] and text == expected


def grade(questions, outputs):
    scores, cases = {}, []
    for (task, prompt, answer), response in zip(questions, outputs, strict=True):
        hit = exact_answer(response, answer)
        counts = scores.setdefault(task, {"correct": 0, "total": 0, "unfinished": 0})
        counts["correct"] += int(hit)
        counts["total"] += 1
        counts["unfinished"] += int(not response["ended"])
        cases.append({"task": task, "question": prompt, "expected": answer, "text": response["text"],
                      "ended": response["ended"], "hit": hit})
    return scores, cases


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def encoding_time(encoder):
    # encode returns a CPU vector, so a GPU run includes completion and the transfer.
    query = ["上次测到哪了？"]
    warm = encoder.encode(query)
    times = []
    for _ in range(31):
        start = perf_counter()
        encoded = encoder.encode(query)
        times.append(1000 * (perf_counter() - start))
        if not torch.equal(warm, encoded):
            raise AssertionError("Repeated encoding changed")
    return round(median(times), 3)


def language(encoder):
    from .native_matrix import prompt_ids
    from .native_read import generate

    questions = short_questions()
    prompts = [text for _, text, _ in questions]
    ids = [prompt_ids(encoder.tokenizer, text) for text in prompts]
    # Exclude warm-up and model loading. Time an identical eight-question batch.
    baseline = generate(encoder, prompts[:8])
    times = []
    for _ in range(5):
        start = perf_counter()
        answers = generate(encoder, prompts[:8])
        times.append((perf_counter() - start) * 1000)
        if answers != baseline:
            raise AssertionError("Warm runs gave different answers")
    responses = generate(encoder, prompts)
    if responses[:8] != answers:
        raise AssertionError("Repeated first batch changed")
    scores, cases = grade(questions, responses)
    # Same ledger, three different questions. A blanket refusal or a last-number shortcut cannot pass.
    triples = [row["hit"] for row in cases if row["task"] in ("revision", "unchanged", "unknown")]
    complete = sum(all(triples[i:i+3]) for i in range(0, len(triples), 3))
    return {"questions_sha256": digest(questions), "prompt_ids_sha256": digest(ids),
            "short_batch_ms": round(median(times), 3), "scores": scores, "cases": cases,
            "ledger_sets": {"correct": complete, "total": len(triples) // 3},
            "base_nll": encoder.language_loss(), "panel_nll": text_loss(encoder)}


def run(encoder, root, *, details=False):
    if encoder.describe()["trainable_backbone_parameters"] or encoder.model.training:
        raise ValueError("Only a frozen evaluation model can be used")
    from . import fast_capacity, narratives
    from .native_matrix import fingerprints

    before = fingerprints(encoder.model)
    report = {"encode_ms": encoding_time(encoder), "language": language(encoder)}
    fast = fast_capacity.study(encoder, "confirm")
    report["fast"] = {n: rows[DEFAULT_FAST_METHOD] for n, rows in fast["aggregate"].items()}
    report["method"] = DEFAULT_FAST_METHOD
    report["fast_seeds"] = list(fast["seeds"])
    story = narratives.study(encoder, root / "stories")
    report["narratives"] = story["by_distractors"][384]
    # Cache only identical batches of frozen features, separately for each synthetic subject.
    # The latency probes above never use these caches.
    features = ContextEncoder(encoder)
    taught = meaning_behavior.run(root / "taught", interaction_behavior.RepeatableFeatures(features), details=True)
    report["taught"] = {key: taught[key] for key in ("sha256", "bytes", "signals", "min_score", "comparison")}
    replay = interaction_behavior.run_subject(root / "replay", interaction_behavior.RepeatableFeatures(features),
                                              BRIDGES, 481, details=True)
    report["replay"] = {key: replay[key] for key in ("observed", "groups", "pairs", "version", "outcomes")}
    report["materials_sha256"] = digest({
        "taught": [(text, row["expected"]) for text, row in taught["cases"].items()],
        "replay": [(row["text"], row["wanted"]) for row in replay["cases"]],
        "history": [BRIDGES, CHOICES, REPORT, meaning_behavior.FULL],
        "stories": [json.loads((narratives.FIXTURES / name).read_bytes())
                    for name in ("observations.json", "probes.json")] + [narratives.distractors(384)],
        "fast": [fast_capacity.QUESTIONS, fast_capacity.SIZES,
                 [[item.text for item in fast_capacity.corpus(int(s), max(fast_capacity.SIZES))]
                  for s in report["fast_seeds"]]],
        "questions": report["language"]["questions_sha256"],
        "prompt_ids": report["language"]["prompt_ids_sha256"],
        "memory": taught["sha256"], "method": DEFAULT_FAST_METHOD, "seeds": report["fast_seeds"],
    })
    if details:
        report["taught"]["cases"] = taught["cases"]
        report["replay"]["cases"] = replay["cases"]
        report["fast_detail"] = fast["seeds"]
    else:
        report["language"].pop("cases")
    if fingerprints(encoder.model) != before or encoder.describe()["trainable_backbone_parameters"]:
        raise AssertionError("Backbone changed during the study")
    report["model"] = {**encoder.describe(), "dtype": str(next(encoder.model.parameters()).dtype),
                       "unchanged": True, "torch": str(torch.__version__)}
    return report


def check_pair(base, other):
    first, second = base["model"], other["model"]
    if (base["materials_sha256"] != other["materials_sha256"]
            or base["taught"]["sha256"] != other["taught"]["sha256"]
            or any(first[k] != second[k] for k in ("dtype", "device", "torch"))
            or first["signature"] == second["signature"] or first["parameters"] >= second["parameters"]
            or any(m["trainable_backbone_parameters"] or not m["unchanged"] for m in (first, second))):
        raise ValueError("Use increasing frozen models, identical material, device and precision")


def paired(before, after):
    if before.keys() != after.keys() or not before:
        raise ValueError("Unpaired evaluation")
    return {"before": sum(before.values()), "after": sum(after.values()),
            "gain": sum(not before[k] and after[k] for k in before),
            "loss": sum(before[k] and not after[k] for k in before), "total": len(before)}


def outcomes(report):
    if not all("cases" in report[k] for k in ("language", "taught", "replay")):
        raise ValueError("Collect with --details to compare individual questions")
    questions = report["language"]["cases"]
    results = {"short": {r["question"]: r["hit"] for r in questions}}
    if len(results["short"]) != len(questions):
        raise ValueError("Repeated short question")
    for name, expected, chosen in (("taught", "expected", "chat"), ("replay", "wanted", "full")):
        rows = report[name]["cases"]
        if name == "replay":
            rows = {r["text"]: r for r in rows}
            if len(rows) != len(report[name]["cases"]):
                raise ValueError("Repeated replay question")
        results[name] = {q: r[expected] == r[chosen] for q, r in rows.items() if r[expected] != "other"}
        results[name + "_rejections"] = {q: r[chosen] is None for q, r in rows.items() if r[expected] == "other"}
    return results


def compare(reports):
    if len(reports) < 2:
        raise ValueError("Supply at least two reports")
    baseline = outcomes(reports[0])
    comparisons = []
    for previous, current in zip(reports, reports[1:]):
        check_pair(previous, current)
        scores = outcomes(current)
        comparisons.append({"parameters": current["model"]["parameters"],
                            **{k: paired(baseline[k], scores[k]) for k in baseline}})
    return {"baseline_parameters": reports[0]["model"]["parameters"], "comparisons": comparisons}


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--compare", type=Path, nargs="+", help="Pair detailed reports, smallest model first")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--details", action="store_true", help="Include synthetic case decisions")
    args = parser.parse_args()
    if args.compare:
        reports = [json.loads(path.read_bytes()) for path in args.compare]
        print(json.dumps(compare(reports), allow_nan=False, indent=2))
        return
    from brain.backbone import FrozenBackbone

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="aca-backbone-scale-") as folder:
        start = perf_counter()
        encoder = FrozenBackbone(args.model_dir, args.device)
        loaded = perf_counter()
        report = run(encoder, Path(folder), details=args.details)
        report["load_s"] = round(loaded - start, 3)
        report["study_s"] = round(perf_counter() - loaded, 3)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
