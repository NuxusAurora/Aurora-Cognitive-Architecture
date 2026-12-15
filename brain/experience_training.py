"""Fit a self-supervised concept snapshot directly from recalled tests."""
from collections import Counter
import hashlib
import os
from pathlib import Path

from safetensors.torch import save
import torch
from torch.nn import functional as F

from .concept_paths import MAX_WORKS, reports
from .concept_symbols import END, HIDDEN_SIZES, LIMIT, check_targets, feature_inputs, letter_inputs
from .encounters import EVENTS
from .experience_objective import REFINE_STEPS, NoStructure, fit_dictionary, fit_relations
from .experience_weights import MAX_TERMS, ExperienceNetwork, load_experiences
from .weights import load_weights, staged_bytes


def _repeated_features(profiles):
    # A one-off cannot be tested for recurrence across works. This vocabulary
    # filter does not compare features or assign any work to a class.
    counts = Counter(f for row in profiles.values() for f in row)
    return sorted(f for f in counts if counts[f] >= 2)


def _observations(profiles):
    if not 4 <= len(profiles) <= MAX_WORKS or any(len(row) > 64 for row in profiles.values()):
        raise ValueError("需要 4 至 128 件有经历的作品，每件最多 64 项功能。")
    names = sorted(profiles)
    cues = _repeated_features(profiles)
    if len(cues) < 2:
        raise NoStructure("至少需要两项在不同作品中重复出现的功能。")
    if len(cues) > MAX_TERMS:
        raise ValueError(f"重复功能不能超过 {MAX_TERMS} 项。")
    x = torch.tensor([[f in profiles[name] for name in names] for f in cues], dtype=torch.float32)
    return names, cues, x


def _fit_symbols(model, chars, features, steps):
    """Learn only the input alphabet and title spelling, never group assignments."""
    positions = letter_inputs(0, len(chars))
    letters = torch.tensor(chars)
    cues = feature_inputs(features)
    indices = torch.arange(len(features))
    bits = check_targets(features).float()
    opt = torch.optim.Adam([model.hidden, model.offset, model.address, model.check,
                            model.letters, model.letter_bias], lr=0.012)
    for step in range(1, steps + 1):
        address, verification = model.identify(cues)
        spell = model.spell(positions)
        loss = (F.cross_entropy(address, indices) + F.binary_cross_entropy_with_logits(verification, bits)
                + F.cross_entropy(spell, letters))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 5 == 0:
            with torch.no_grad():
                if (float(address.softmax(1).diagonal().min()) >= 0.98
                        and float((verification * (bits * 2 - 1)).sigmoid().min()) >= 0.98
                        and float(spell.softmax(1).gather(1, letters[:, None]).min()) >= 0.98):
                    break
    return step


@torch.inference_mode()
def _verify(model, names, cues):
    # Verify identity and numerical integrity only. There are no gold paths at export.
    indices, recognized = model.lookup(cues)
    if not recognized.all() or not indices.equal(torch.arange(len(cues))) or model.names() != names:
        raise ValueError("未能可靠恢复作品名或功能编码，已取消导出。")
    result = model(indices)
    if not all(torch.isfinite(x).all() for x in result):
        raise ValueError("自监督读出出现无效数值。")
    return result


def fit_experiences(profiles, *, steps=180, refine=False, checks=None, corroborate=False, project_singles=False):
    """Passing even an empty set of checks selects the open-world evidence model."""
    if steps < 1:
        raise ValueError("训练步数必须为正。")
    if checks is not None and refine:
        raise ValueError("重叠类别不能同时使用嵌套再优化。")
    if corroborate and checks is None:
        raise ValueError("--corroborate 需要配合 --evidence。")
    if project_singles and not corroborate:
        raise ValueError("单线索推测需要先复核概括网络。")
    names, cues, observations = _observations(profiles)
    chars = [*"\0".join(names).encode(), END]
    if len(chars) > LIMIT:
        raise ValueError("作品名总长度超出概念模型上限。")
    width = next((w for w in HIDDEN_SIZES if len(chars) <= 16 * w and len(cues) <= 3 * w),
                 HIDDEN_SIZES[-1])
    if checks is None:
        learned = fit_dictionary(observations, steps, refine=refine)
        model = ExperienceNetwork(len(names), len(cues), len(learned.decoder), width)
        details = {"refine": refine, "initial_gain": learned.initial_gain,
                   "refine_steps": min(steps, REFINE_STEPS) if refine else 0}
    else:
        from .evidence_objective import absence_matrix, fit_evidence, project_sparse
        from .evidence_weights import EvidenceNetwork
        absent = absence_matrix(profiles, checks, names, cues)
        learned, projection = None, {}
        if project_singles:
            learned, projection = project_sparse(observations, absent, steps)
        if learned is None:
            learned = fit_dictionary(observations, steps, overlap=True, refine=True, recover=corroborate)
        model = EvidenceNetwork(len(names), len(cues), len(learned.decoder), width)
        details = {"checked_absences": int(absent.sum()), "initial_gain": learned.initial_gain,
                   "refine_steps": min(steps, REFINE_STEPS),
                   "unused_checks": sum(map(len, checks.values())) - int(absent.sum()),
                   "evidence_only": not len(learned.decoder), "corroborate": corroborate, **projection}
        if corroborate:
            details["pre_recovery_gain"] = learned.pre_recovery_gain
    with torch.no_grad():
        model.decoder.copy_(learned.decoder)
        model.router.copy_(learned.router)
    if checks is None:
        fit_relations(model, steps)
    else:
        details.update(fit_evidence(model, observations, absent, steps, corroborate=corroborate))
    spelling_steps = _fit_symbols(model, chars, cues, steps)
    model.half().float().eval()
    _verify(model, names, cues)
    return model, {"format": model.format, "steps": steps, "spelling_steps": spelling_steps,
                   "works": len(names), "repeated_features": len(cues), "hidden": width,
                   "units": len(model.decoder), "gain": learned.gain,
                   "parameters": sum(p.numel() for p in model.parameters()), **details}


def learn_experiences(source, destination, *, steps=180, refine=False, evidence=False, corroborate=False,
                      details=False):
    """Publish only a new, completely reloaded snapshot. Never mutate the memory."""
    source, destination = Path(source), Path(destination)
    if details and (not evidence or refine):
        raise ValueError("--details 需要配合 --evidence，不能使用 --refine。")
    if destination.exists():
        raise FileExistsError(f"目标文件已存在，请指定新文件。{destination}")
    version = hashlib.sha256(source.read_bytes()).hexdigest()
    memory = load_weights(source)
    events = memory.read(EVENTS)
    if events is None:
        raise ValueError("未能可靠读取全部经历。")
    profiles, _ = reports(events)
    checks, reload = None, load_experiences
    if evidence:
        from .evidence_objective import absence_reports
        from .evidence_weights import load_evidence
        checks, reload = absence_reports(events), load_evidence
    if details:
        from .detail_training import fit_details, verify_details
        from .dual_weights import load_dual
        reload = load_dual
    general, report = None, {}
    if not details or (len(profiles) >= 4 and len(_repeated_features(profiles)) >= 2):
        general, report = fit_experiences(profiles, steps=steps, refine=refine, checks=checks,
                                          corroborate=corroborate, project_singles=details and corroborate)
        names, cues, _ = _observations(profiles)
    model = general
    if details:
        model, extra = fit_details(general, profiles, checks, steps)
        report.update(extra)
    data = save({model.prefix + k: v.half() for k, v in model.state_dict().items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staged_bytes(destination.parent, data) as pending:
        loaded = reload(pending)
        if details:
            report["max_detail_error"] = verify_details(loaded, profiles, checks)
        if general is not None:
            other = loaded.general if details else loaded
            if not all(a.equal(b) for a, b in zip(_verify(general, names, cues), _verify(other, names, cues))):
                raise ValueError("重载后自监督读出发生变化，已取消导出。")
        if pending.read_bytes() != data or hashlib.sha256(source.read_bytes()).hexdigest() != version:
            raise ValueError("训练期间文件发生变化，已取消导出。")
        os.link(pending, destination)
    return {**report, "source_format": memory.format, "source_sha256": version,
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "path": str(destination)}
