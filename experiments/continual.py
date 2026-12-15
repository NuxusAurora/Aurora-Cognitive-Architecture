"""Four-round study of current long-term memory. Each round is read in a fresh process."""
import argparse
from contextlib import closing
import gc
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

import torch

from brain.backbone import FrozenBackbone
from brain.checkpoints import Checkpoints
from brain.console import configure_output
from brain.consolidation import consolidate
from brain.cortex import RECIPES, without_values
from brain.binding import BindingReadout
from brain.domain import Question, training_cues
from brain.inquiry import Clarification, resolve_question
from brain.runtime import open_brain
from .question_focus import focus_question
from .study_metrics import PLASTICITY_SUITES, fixture, load_probes, pooled, score_round


def train_snapshots(events, model_dir, device, root, split, recipe, *, update_mode="full"):
    encoder = FrozenBackbone(model_dir, device)
    rounds = []
    with open_brain(root / "training", encoder) as (fast, versions):
        identity = fast.ledger.identity
        for number, batch in enumerate(events, start=1):
            for i, example in enumerate(batch, start=1):
                fields = {"text": example} if isinstance(example, str) else example
                event = fast.remember(source=f"study/{split}/{number}/{i}", **fields)
                if fast.ledger.get(event).claim is None:
                    raise ValueError(f"Observation did not encode a claim: round {number}, item {i}")
            started = time.perf_counter()
            result = consolidate(encoder, fast.ledger, versions, recipe=recipe, update_mode=update_mode)
            seconds = time.perf_counter() - started
            isolated = root / f"round-{number}"
            isolated.mkdir()
            with closing(sqlite3.connect(isolated / "cortex.sqlite3")) as target:
                versions.db.backup(target)
            metrics = result.get("metrics", {})
            rounds.append({"round": number, "status": result["status"], "active": result["active"],
                           "consolidation_seconds": round(seconds, 4),
                           "effective_update": metrics.get("effective_update"),
                           "optimized_parameters": metrics.get("optimized_parameters", 0),
                           "weight_bytes": versions.weight_bytes(result["candidate"]) if "candidate" in result else 0,
                           "candidate": result.get("candidate"), "checks": metrics.get("checks"),
                           "gate_scores": metrics.get("after"),
                           "base_nll": metrics.get("language_nll_after")})
    return identity, encoder.describe(), rounds


def predict(model_dir, device, archive, questions, *, key_control=False, focus_roles=False, resolve_roles=False):
    if (archive.parent / "episodes.sqlite3").exists():
        raise ValueError("Inference requires a directory containing only long-term state")
    encoder = FrozenBackbone(model_dir, device)
    with closing(Checkpoints(archive, encoder, readonly=True)) as versions:
        snap = versions.load()
        blank = without_values(snap.head)
        if focus_roles or resolve_roles:
            if key_control or not isinstance(snap.head, BindingReadout) or not snap.head.typed:
                raise ValueError("Question routing requires a trained typed reader and question text")
        if focus_roles and resolve_roles:
            raise ValueError("The two question routes must receive the same original questions separately")
        if focus_roles:
            questions = [focus_question(text, snap.head.subjects) for text in questions]
        diagnostics = {}
        if resolve_roles or (key_control and isinstance(snap.head, BindingReadout)):
            if resolve_roles:
                keys = [resolve_question(text, snap.head.subjects, snap.head.relations) for text in questions]
                diagnostics["clarified"] = [isinstance(k, Clarification) for k in keys]
            else:
                keys = [Question(s, r) for s, r in questions]

            def read_keys(head):
                return [head.by_key(k.subject, k.relation) if isinstance(k, Question) else [] for k in keys]

            actual, ablated = read_keys(snap.head), read_keys(blank)
        else:
            texts = [training_cues(s, r)[0] for s, r in questions] if key_control else questions
            features = encoder.encode(texts)
            actual = snap.head.classify(features, texts=texts)
            ablated = blank.classify(features, texts=texts)
        predictions = [[label for label, _ in row] for row in actual]
        if any(ablated):
            raise AssertionError("The empty readout produced an answer from its output vocabulary")
        return {"pid": os.getpid(), "identity": versions.identity, "active": snap.version,
                "predictions": predictions, "zero_readout_answers": 0, **diagnostics}


def read_snapshot(model_dir, device, archive, questions, identity, active, *,
                  key_control=False, focus_roles=False, resolve_roles=False):
    command = [sys.executable, "-B", "-m", "experiments.continual", "--model-dir",
               str(model_dir.resolve()), "--device", device, "--predict", str(archive)]
    if key_control:
        command.append("--key-control")
    if focus_roles:
        command.append("--focus-roles")
    if resolve_roles:
        command.append("--resolve-roles")
    child = subprocess.run(command, input=json.dumps(questions, ensure_ascii=False),
                           stdout=subprocess.PIPE, check=True, encoding="utf-8",
                           cwd=Path(__file__).resolve().parents[1],
                           env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    outcome = json.loads(child.stdout)
    if (outcome["pid"] == os.getpid() or outcome["identity"] != identity
            or outcome["active"] != active or outcome["zero_readout_answers"] != 0):
        raise AssertionError("Restored weights, identity or ablation differs from the training snapshot")
    return outcome


def study(args):
    events, event_hash = fixture(args.suite, "events")
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-continual-") as folder:
        root = Path(folder)
        identity, model, rounds = train_snapshots(events["rounds"], args.model_dir, args.device, root,
                                                 args.suite, args.recipe, update_mode=args.update_mode)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Blind material becomes an input only after all candidate promotions have finished.
        material, probe_hash = fixture(args.suite, "probes")
        probes = load_probes(material)
        inputs = [[p.subject, p.relation] for p in probes] if args.key_control else [p.text for p in probes]
        prior_hits = alternate_hits = None
        for row in rounds:
            archive = root / f"round-{row['round']}" / "cortex.sqlite3"
            outcome = read_snapshot(args.model_dir, args.device, archive, inputs, identity, row["active"],
                                    key_control=args.key_control, resolve_roles=args.resolve_roles)
            if args.resolve_roles:
                row["clarified"] = sum(outcome["clarified"])
            row["score"], prior_hits = score_round(probes, outcome["predictions"], row["round"], prior_hits,
                                                   diagnostics=args.diagnostics)
            if args.compare_device:
                alternate = read_snapshot(args.model_dir, args.compare_device, archive, inputs, identity, row["active"],
                                          key_control=args.key_control, resolve_roles=args.resolve_roles)
                alternate_score, alternate_hits = score_round(probes, alternate["predictions"], row["round"], alternate_hits)
                matches = sum(sorted(a) == sorted(b) for a, b in zip(outcome["predictions"], alternate["predictions"], strict=True))
                row["device_comparison"] = {"device": args.compare_device, "identical_answer_sets": [matches, len(probes)],
                                            "score": alternate_score["total"]}
        return {"suite": args.suite, "recipe": args.recipe, "update_mode": args.update_mode,
                "model": model, "event_sha256": event_hash,
                "input": "explicit_keys" if args.key_control else "question_text", "resolve_roles": args.resolve_roles,
                "probe_sha256": probe_hash, "queries_per_round": len(probes),
                "cold_reloads": len(rounds) * (2 if args.compare_device else 1), "rounds": rounds, "pooled": pooled(rounds)}


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--compare-device", choices=["cpu", "cuda"],
                        help="Read the very same snapshots in a second set of isolated processes")
    parser.add_argument("--suite", choices=["dev", "confirm", "replica-a", "replica-b", *PLASTICITY_SUITES],
                        default="dev")
    parser.add_argument("--recipe", choices=RECIPES, default="linear")
    parser.add_argument("--update-mode", choices=["full", "local"], default="full")
    parser.add_argument("--diagnostics", action="store_true", help="Include per-question mistakes in JSON")
    parser.add_argument("--key-control", action="store_true",
                        help="Isolate value storage by supplying only subject and relation to the cold reader")
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--predict", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--focus-roles", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resolve-roles", action="store_true",
                        help="Resolve natural questions with the experimental clarification rules (typed_binding)")
    args = parser.parse_args()
    if args.resolve_roles and (args.key_control or args.focus_roles or
                               (not args.predict and args.recipe != "typed_binding")):
        parser.error("--resolve-roles needs typed_binding and the original natural questions")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = (predict(args.model_dir, args.device, args.predict, json.load(sys.stdin), key_control=args.key_control,
                      focus_roles=args.focus_roles, resolve_roles=args.resolve_roles)
              if args.predict else study(args))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
