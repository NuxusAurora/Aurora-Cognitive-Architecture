"""Offline worker. Its only data input is a stream of attributed observations on stdin."""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.consolidation import replay_groups
from brain.cortex import negative_controls
from brain.domain import Claim, Episode, training_cues
from brain.replay_cues import variants
from .native_controls import RECIPES, extra_batches, language_basis, project_update, replay_basis
from .native_matrix import (ROW_RECIPE, ROW_RECIPES, TARGET, embedding_weight, fingerprints, installed, load_matrix,
                            metadata, prompt_ids, save_matrix, target_weight, verify_change)
from .native_tokens import calibrate, fit_rows


def examples(groups):
    """Only replay vocabulary and synthetic negatives, never a list of test questions."""
    known = {(g.subject, g.relation) for g in groups}
    for group in groups:
        answer = "、".join(("" if positive else "!") + value for value, positive in sorted(group.answers))
        cues = variants(group.subject, group.relation)
        count = len(training_cues(group.subject, group.relation))
        for text in cues[:count] + cues[count::2]:
            yield text, answer
    missing = {(s, r) for s, _ in known for _, r in known} - known
    for subject, relation in sorted(missing | set(negative_controls(groups))):
        yield training_cues(subject, relation)[0], "未知"


def token_pair(tokenizer, question, answer):
    prompt = prompt_ids(tokenizer, question)
    completion = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return torch.tensor(prompt + completion), torch.tensor([-100] * len(prompt) + completion)


def answer_loss(model, pairs, pad_id):
    device = model.device
    inputs, labels = zip(*pairs)
    tokens = pad_sequence(inputs, batch_first=True, padding_value=pad_id).to(device)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)[:, 1:]
    # Right padding in a causal model cannot affect any earlier answer position.
    # Project only predicting positions, avoiding a full [batch, time, vocabulary] tensor.
    hidden = model.base_model(input_ids=tokens, use_cache=False).last_hidden_state[:, :-1]
    selected = labels != -100
    logits = model.get_output_embeddings()(hidden[selected])
    return F.cross_entropy(logits.float(), labels[selected])


def fit(model, tokenizer, groups, number, *, epochs=12, contrast=False, protected=None):
    pairs = [token_pair(tokenizer, *pair) for pair in examples(groups)]
    if not pairs:
        raise ValueError("No eligible replay")
    target = target_weight(model)
    projection = model.get_submodule(TARGET.rsplit(".", 1)[0])
    dtype = target.dtype
    rng = random.Random(20261211 + number)
    extra = extra_batches(groups, number) if contrast else None
    pad = tokenizer.pad_token_id
    basis = replay_basis(model, pairs, pad, protected) if protected is not None else None
    additional = steps = 0
    losses = []
    try:
        # The optimizer owns the original Linear.weight itself, with no adapter.
        projection.float()
        target = projection.weight.requires_grad_(True)
        initial = target.detach().clone() if basis is not None else None
        optimizer = torch.optim.Adam([target], lr=0.0002)
        for _ in range(epochs):
            rng.shuffle(pairs)
            epoch = []
            for start in range(0, len(pairs), 8):
                batch = pairs[start:start+8]
                if extra is not None:
                    more = next(extra)
                    batch.extend(token_pair(tokenizer, *item) for item in more)
                    additional += len(more)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=target.is_cuda):
                    loss = answer_loss(model, batch, pad)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite answer loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([target], 1.0, error_if_nonfinite=True)
                optimizer.step()
                if basis is not None:
                    project_update(target, initial, basis)
                steps += 1
                epoch.append(loss.detach())
            losses.append(torch.stack(epoch).mean().item())
    finally:
        target.grad = None
        target.requires_grad_(False)
        projection.to(dtype=dtype)
    metrics = {"examples": len(pairs), "epochs": epochs, "steps": steps, "extra_unknown": additional,
               "mean_batch_loss": [losses[0], losses[-1]]}
    if basis is not None:
        delta = target.detach().float() - initial
        metrics.update(protected_rank=protected.shape[1], replay_rank=basis.shape[1],
                       protected_delta_l2=float((delta @ protected.to(delta.device)).norm()))
    return metrics


def train_series(encoder, stream, directory, *, recipe="base"):
    if encoder.signature != stream["signature"]:
        raise ValueError("Replay backbone differs from training copy")
    model = encoder.model
    identity = stream["identity"]
    sparse = recipe in ROW_RECIPES
    target = embedding_weight(model) if sparse else target_weight(model)
    contrast, project = (False, False) if sparse else RECIPES[recipe]
    bounded = sparse and recipe != ROW_RECIPE
    calibration = calibrate(model, encoder.tokenizer, bounded=bounded) if sparse else None
    protected = language_basis(model, encoder.tokenizer) if project else None
    original = target.detach().clone()
    events, rows = [], []
    sources, parent = set(), None
    try:
        for number, batch in enumerate(stream["rounds"], 1):
            for item in batch:
                event = Episode(**{**item, "claim": Claim(**item["claim"])})
                if event.id != len(events) + 1:
                    raise ValueError("Expected an ordered study snapshot with uninterrupted source IDs")
                events.append(event)
            groups = replay_groups(events, sources)
            sources = {i for group in groups for i in group.ids}
            info = metadata(identity, encoder.signature, number, parent, sources, recipe=recipe)
            before = fingerprints(model)
            previous = target.detach().clone()
            start = time.perf_counter()
            allowed = None
            if sparse:
                allowed, metrics = fit_rows(model, encoder.tokenizer, groups, number, original, calibration,
                                            recipe=recipe)
            else:
                metrics = fit(model, encoder.tokenizer, groups, number, contrast=contrast, protected=protected)
            metrics["seconds"] = round(time.perf_counter() - start, 4)
            metrics.update(verify_change(model, before, previous, allowed_rows=allowed))
            path = directory / f"{number}.safetensors"
            edition = save_matrix(path, model, info, original=original)
            reloaded = load_matrix(path, edition, identity, encoder.signature)
            candidate = target.detach().clone()
            with installed(model, reloaded, backbone=original):
                if not torch.equal(candidate, target):
                    raise ValueError("Serialization changed the trained matrix")
            if sparse:
                metrics["stored_rows"] = len(reloaded.indices)
            if rows:
                prior = rows[-1]["edition"]
                restored = load_matrix(directory / f"{number-1}.safetensors", prior, identity, encoder.signature)
                with installed(model, restored, backbone=original):
                    if not torch.equal(target, previous) or prior["sha256"] != edition["parent_sha256"]:
                        raise ValueError("Parent rollback differs from the previous matrix")
                if not torch.equal(target, candidate):
                    raise ValueError("Could not return from parent to candidate")
                metrics["restored_version"] = prior["version"]
            parent = edition["sha256"]
            rows.append({"edition": edition, "training": metrics, "bytes": path.stat().st_size})
    finally:
        with torch.no_grad():
            target.copy_(original)
    return rows


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", choices=[*RECIPES, *ROW_RECIPES], default="base")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.output.exists():
        raise ValueError("Training requires a fresh output directory")
    stream = json.load(sys.stdin)
    encoder = FrozenBackbone(args.model_dir, args.device)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "editions"
        staging.mkdir()
        rows = train_series(encoder, stream, staging, recipe=args.recipe)
        (staging / "versions.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
        staging.rename(args.output)
    print(json.dumps(encoder.describe(), allow_nan=False))


if __name__ == "__main__":
    main()
