"""Run both preregistered offline native-matrix studies. No daily state input or publication."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from brain.console import configure_output
from brain.consolidation import replay_groups
from brain.ledger import audit_history
from .continual import read_snapshot, train_snapshots
from .native_controls import RECIPES
from .native_matrix import (BOUNDED, EXPANDED, FIELDS, MATCHED, REDUCED, ROW_RECIPE, ROW_RECIPES,
                            load_matrix, metadata)
from .native_scoring import QUESTIONS, ordinary_scores, score_generation, summarize
from .study_metrics import fixture, load_probes, score_round


# One table drives the CLI and both training and evaluation selection. The same
# label (e.g. confirm) always refers to the first held-out pair for that recipe.
ROW_STUDIES = {
    "tokens": (ROW_RECIPE, {"development": "cd", "confirm": "ef"}),
    "bounded": (BOUNDED, {"development": "cd", "regression": "ef", "confirm": "gh"}),
    "matched": (MATCHED, {"development": "cd", "ef": "ef", "gh": "gh", "confirm": "ij"}),
    "fields": (FIELDS, {"development": "cd", "ef": "ef", "gh": "gh", "ij": "ij", "confirm": "kl"}),
    "expanded": (EXPANDED, {"development": "cd", "ef": "ef", "gh": "gh", "ij": "ij", "kl": "kl", "confirm": "mn"}),
    "reduced": (REDUCED, {"development": "cd", "ef": "ef", "gh": "gh", "ij": "ij",
                          "kl": "kl", "mn": "mn", "confirm": "op"}),
}


def row_study(args):
    for option, (recipe, pairs) in ROW_STUDIES.items():
        choice = getattr(args, option, None)
        if choice:
            return recipe, pairs[choice]
    return None, "cd"


def worker(args, module, payload, *options):
    command = [sys.executable, "-B", "-m", module, "--model-dir", str(args.model_dir.resolve()),
               "--device", args.device, *map(str, options)]
    child = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], check=True,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"},
                           input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                           encoding="utf-8", stdout=subprocess.PIPE)
    return json.loads(child.stdout)


def state_hashes(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.glob("*.sqlite3*") if not path.name.endswith("-shm")}


def prepare(args, root, suite):
    data, digest = fixture(suite, "events")
    batches = data["rounds"]
    linear = root / "linear"
    identity, model, control = train_snapshots(batches, args.model_dir, args.device, linear, suite, "linear")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    state = linear / "training"
    events = sorted(audit_history(state / "episodes.sqlite3"), key=lambda event: event.id)
    stream, expected, sources = [], [], set()
    end = 0
    for batch in batches:
        stream.append([asdict(event) for event in events[end:end+len(batch)]])
        end += len(batch)
        groups = replay_groups(events[:end], sources)
        sources = {i for g in groups for i in g.ids}
        expected.append(sources)
    if end != len(events) or len(batches) != 4:
        raise ValueError("The baseline did not ingest the complete four-round stream")

    stream = {"identity": identity, "signature": model["signature"], "rounds": stream}
    arms = {}
    row_recipe, _ = row_study(args)
    recipes = [row_recipe] if row_recipe else (RECIPES if args.controls else ["base"])
    for recipe in recipes:
        print(f"{suite} training {recipe}", file=sys.stderr, flush=True)
        arms[recipe] = train_arm(args, root / recipe, state, stream, expected, recipe)
    return {"suite": suite, "identity": identity, "event_sha256": digest,
            "control": control, "arms": arms}


def train_arm(args, root, state, stream, expected, recipe):
    identity, signature = stream["identity"], stream["signature"]
    root.mkdir()
    before = state_hashes(state)
    directory = root / "training"
    description = worker(args, "experiments.native_fit", stream, "--output", directory, "--recipe", recipe)
    if state_hashes(state) != before or description["signature"] != signature:
        raise AssertionError("Native training changed memory state or used a different backbone")
    rows = json.loads((directory / "versions.json").read_text(encoding="utf-8"))
    parent = None
    for number, (row, ids) in enumerate(zip(rows, expected, strict=True), 1):
        edition = row["edition"]
        expected_info = metadata(identity, signature, number, parent, ids, recipe=recipe)
        if edition != {**expected_info, "sha256": edition["sha256"]}:
            raise AssertionError("Version, parent or replay sources differ from the baseline history")
        isolated = root / "evaluation" / str(number)
        isolated.mkdir(parents=True)
        path = isolated / "matrix.safetensors"
        shutil.copyfile(directory / f"{number}.safetensors", path)
        load_matrix(path, edition, identity, signature)
        parent = edition["sha256"]
    return {"recipe": recipe, "model": description, "versions": rows}


def evaluate(args, root, study):
    material, digest = fixture(study["suite"], "probes")
    probes = load_probes(material)
    questions = [p.text for p in probes]
    arms = study["arms"]
    extra = [q for q, _ in QUESTIONS] if args.controls or set(arms).intersection(ROW_RECIPES) else []
    rounds = {key: [] for key in arms}
    candidate_hits = dict.fromkeys(arms)
    original_hits = linear_hits = None
    for number, control in enumerate(study["control"], 1):
        archive = root / "linear" / f"round-{number}" / "cortex.sqlite3"
        linear = read_snapshot(args.model_dir, args.device, archive, questions, study["identity"], control["active"])
        options = ["--identity", study["identity"], "--extra", len(extra)]
        for key, arm in arms.items():
            path = root / key / "evaluation" / str(number) / "matrix.safetensors"
            options.extend(["--matrix", path, "--edition", json.dumps(arm["versions"][number-1]["edition"])])
        results = worker(args, "experiments.native_read", questions + extra, *options)
        if len(arms) == 1:
            results = [results]
        size = len(questions)
        original, original_hits = score_generation(probes, results[0]["original"][:size], number, original_hits)
        comparison, linear_hits = score_round(probes, linear["predictions"], number, linear_hits)
        for key, result in zip(arms, results, strict=True):
            if result["pid"] == os.getpid() or result["restored_sequences"] != size + len(extra):
                raise AssertionError("Incomplete cold generation or rollback")
            baseline, updated = result.pop("original"), result.pop("candidate")
            candidate, candidate_hits[key] = score_generation(probes, updated[:size], number, candidate_hits[key])
            row = {"round": number, "status": control["status"], "active": control["active"],
                   "linear": comparison, "original": original, "candidate": candidate, **result}
            if extra:
                row["ordinary"] = ordinary_scores(baseline[size:], updated[size:])
            if args.diagnostics:
                row["outputs"] = {"original": baseline, "candidate": updated, "linear": linear["predictions"]}
            rounds[key].append(row)
        print(f"{study['suite']} round {number} evaluated and restored", file=sys.stderr, flush=True)
    common = {k: v for k, v in study.items() if k != "arms"}
    return [{**common, **arms[key], "probe_sha256": digest, "rounds": rows, **summarize(rows)}
            for key, rows in rounds.items()]


def run(args, root):
    # Both optimization runs finish before either probe file is opened.
    _, pair = row_study(args)
    suites = [f"native-{letter}" for letter in pair]
    studies = [prepare(args, root / suite, suite) for suite in suites]
    left, right = studies
    if (left["identity"] == right["identity"] or not left["arms"] or left["arms"].keys() != right["arms"].keys()
            or len({arm["model"]["signature"] for s in studies for arm in s["arms"].values()}) != 1):
        raise AssertionError("Expected two identities on the same backbone")
    for current, other in ((left, right), (right, left)):
        for key, arm in current["arms"].items():
            try:
                load_matrix(root / current["suite"] / key / "evaluation/1/matrix.safetensors",
                            arm["versions"][0]["edition"], other["identity"], arm["model"]["signature"])
            except ValueError as error:
                if "identity" not in str(error):
                    raise
            else:
                raise AssertionError("Cross-identity load succeeded")
    reports = [report for s in studies for report in evaluate(args, root / s["suite"], s)]
    meets = {key: all(s["eligible"] for s in reports if s["recipe"] == key) for key in left["arms"]}
    return {"studies": reports, "cross_identity_rejected": True, "by_recipe": meets,
            "eligible": any(meets.values())}


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--diagnostics", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--controls", action="store_true",
                       help="Run the four matched development treatments and supplementary probes")
    for option, (recipe, pairs) in ROW_STUDIES.items():
        choices = ", ".join(f"{phase}={pair.upper()}" for phase, pair in pairs.items())
        modes.add_argument(f"--{option}", nargs="?", const="development", choices=tuple(pairs),
                           help=f"Train {recipe} on {choices}")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-native-") as folder:
        result = run(args, Path(folder))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["eligible"] else 1


if __name__ == "__main__":
    sys.exit(main())
