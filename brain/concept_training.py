"""Distil feature paths from a validated memory snapshot. Never modify its parameters."""
import hashlib
import os
from pathlib import Path

from safetensors.torch import save
import torch
from torch.nn import functional as F

from .concept_queries import reports
from .concept_weights import (END, HIDDEN_SIZES, LIMIT, PREFIX, ConceptNetwork, check_targets, feature_inputs,
                              letter_inputs, load_concepts)
from .encounters import EVENTS
from .hierarchy import hierarchy, paths_by_feature
from .weights import load_weights, staged_bytes


def _targets(names, features, paths, depth):
    masks = torch.zeros(len(features), depth, len(names), dtype=torch.long)
    slots = {title: i for i, title in enumerate(names)}
    for i, feature in enumerate(features):
        for d, group in enumerate(paths[feature]):
            masks[i, d, [slots[name] for name in group]] = 1
    return masks


def _verified(model, names, paths):
    if model.names() != names or model.predict(sorted(paths), names) != paths:
        raise ValueError("概念权重未能完整恢复作品名和分层，已取消导出。")


def _fit(names, paths, steps):
    """The only supervised inputs are single cues and independent letter positions."""
    if steps < 1:
        raise ValueError("训练步数必须为正。")
    chars = [*"\0".join(names).encode(), END]
    if len(chars) > LIMIT:
        raise ValueError("作品名总长度超出概念模型上限。")
    features = sorted(paths)
    depth = max(map(len, paths.values()))
    # A size heuristic only. The saved reader still has to reconstruct every target.
    hidden = next((w for w in HIDDEN_SIZES if len(chars) <= 16 * w and len(features) <= 4 * w),
                  HIDDEN_SIZES[-1])
    model = ConceptNetwork(depth, len(names), hidden)
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    masks = _targets(names, features, paths, depth)
    checks = check_targets(features)
    labels = torch.tensor(chars)
    cues, positions = feature_inputs(features), letter_inputs(0, len(chars))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for step in range(1, steps + 1):
        members, bits, _ = model(cues)
        letters = model.spell(positions)
        loss = (F.cross_entropy(members.reshape(-1, 2), masks.flatten())
                + F.cross_entropy(bits.reshape(-1, 2), checks.flatten())
                + F.cross_entropy(letters, labels))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 5 == 0:
            with torch.no_grad():
                outputs, validation, _ = model(cues)
                pairs = ((outputs, masks), (validation, checks), (model.spell(positions), labels))
                if all(float(z.softmax(-1).gather(-1, y.unsqueeze(-1)).min()) >= 0.97 for z, y in pairs):
                    break
    model.half().float().eval()
    _verified(model, names, paths)
    delta = sum(float((v - initial[k]).square().sum()) for k, v in model.state_dict().items()) ** 0.5
    return model, {"steps": step, "weight_delta_l2": delta, "depth": depth, "works": len(names),
                   "features": len(features), "hidden": hidden,
                   "parameters": sum(p.numel() for p in model.parameters())}


def consolidate_concepts(source, destination, *, steps=180):
    """Publish only a complete, post-rounding verified model at a new path."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"目标文件已存在，请指定新文件。{destination}")
    version = hashlib.sha256(source.read_bytes()).hexdigest()
    memory = load_weights(source)
    events = memory.read(EVENTS)
    if events is None:
        raise ValueError("未能可靠读取全部经历。")
    profiles, _ = reports(events)
    branches = hierarchy(profiles)
    paths = paths_by_feature(branches)
    if not paths:
        raise ValueError("缺少可巩固的稳定分组。")
    names = sorted(profiles)
    model, report = _fit(names, paths, steps)
    # Omitted, ambiguous and global cues are deliberately not training targets.
    # Require the saved reader to abstain on them as well.
    observations = set().union(*profiles.values())
    expected = {f: paths.get(f, ()) for f in observations}
    data = save({PREFIX + k: v.half() for k, v in model.state_dict().items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staged_bytes(destination.parent, data) as pending:
        _verified(load_concepts(pending), names, expected)
        if pending.read_bytes() != data or hashlib.sha256(source.read_bytes()).hexdigest() != version:
            raise ValueError("训练期间文件发生变化，已取消导出。")
        os.link(pending, destination)
    return {**report, "format": model.format, "source_format": memory.format, "source_sha256": version,
            "nodes": len(branches), "ignored_features": len(expected) - len(paths),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "path": str(destination)}
