"""Follow up on false refusals with balanced table positions and paired prompt layouts."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import random

import torch

from brain.console import configure_output
from .backbone_scale import digest, exact_answer, grade


def questions(*, instruction_first=False):
    rng = random.Random(81739)
    positions = list(permutations(range(3), 2)) * 16
    rng.shuffle(positions)
    instruction = "只写数字，没有记录只写未知。"
    rows = []
    for changed, stable in positions:
        names = rng.sample("松柏梅兰竹菊荷桃柳杨梨杏", 4)
        numbers = rng.sample(range(100, 1000), 4)
        table = "，".join(f"{names[i]}组是{numbers[i]}号" for i in range(3))
        history = f"原表中{table}。后来{names[changed]}组改为{numbers[3]}号。"
        for kind, index, expected in (("revision", changed, numbers[3]),
                                      ("unchanged", stable, numbers[stable]), ("unknown", 3, "未知")):
            q = history + f"{names[index]}组现在是几号？"
            rows.append((kind, instruction + q if instruction_first else q + instruction, str(expected)))
    return rows


def score(rows, outputs):
    if not rows or len(rows) % 3:
        raise ValueError("Each table requires three questions")
    scores, cases = grade(rows, outputs)
    false_unknown = sum(c["task"] != "unknown" and exact_answer(c, "未知") for c in cases)
    complete = sum(all(c["hit"] for c in cases[i:i + 3]) for i in range(0, len(cases), 3))
    return {"scores": scores, "false_unknown": false_unknown, "complete": complete,
            "tables": len(rows) // 3, "cases": cases}


def run(encoder):
    from .native_matrix import fingerprints, prompt_ids
    from .native_read import generate

    if encoder.model.training or encoder.describe()["trainable_backbone_parameters"]:
        raise ValueError("Use a frozen model for the table follow-up")
    before = fingerprints(encoder.model)
    result = {}
    for layout in ("last", "first"):
        rows = questions(instruction_first=layout == "first")
        prompts = [q for _, q, _ in rows]
        result[layout] = score(rows, generate(encoder, prompts))
        result[layout]["materials_sha256"] = digest([rows, [prompt_ids(encoder.tokenizer, q) for q in prompts]])
    if before != fingerprints(encoder.model) or encoder.describe()["trainable_backbone_parameters"]:
        raise AssertionError("Backbone changed during evaluation")
    result["model"] = {**encoder.describe(), "unchanged": True, "torch": str(torch.__version__),
                       "dtype": str(next(encoder.model.parameters()).dtype)}
    return result


if __name__ == "__main__":
    from brain.backbone import FrozenBackbone

    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(FrozenBackbone(args.model_dir, args.device)), ensure_ascii=False, allow_nan=False))
