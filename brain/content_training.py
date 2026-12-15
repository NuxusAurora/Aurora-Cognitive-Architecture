"""Supervised replay from an audited ledger or a validated set of decoded fields."""
from copy import deepcopy

import torch
from torch.nn import functional as F

from .content import ContentNetwork, DEFAULT_HIDDEN, coordinates
from .content_codec import MAX_SYMBOLS, encode, payload
from .domain import current_support
from .encounters import EVENTS, cue_targets
from .personal import PERSONAL_KEYS, personal_claim
from .preferences import DENSE_KEYS, SERVICE_KEYS
from .routines import LIVE_KEYS


def targets(events, source_ids):
    chosen = [e for e in events if e.id in source_ids]
    if ({e.id for e in chosen} != source_ids
            or any(not e.trusted or personal_claim(e.text) != e.claim for e in chosen)):
        raise ValueError("内容训练仅接受已核对的个人经历。")
    fields = {key: [] for key in PERSONAL_KEYS}
    for support in current_support(chosen, separate_experiences=True).values():
        claim = support[-1].claim
        fields[claim.subject, claim.relation].append((claim.value, claim.positive))
    return fields


def _samples(fields, dense, cues):
    inputs, labels = [], []
    targets = {key: encode(payload(values), dense) for key, values in fields.items()}
    targets.update(cues)
    for key, symbols in targets.items():
        if len(symbols) > MAX_SYMBOLS:
            raise ValueError(f"单个记忆字段超过 {MAX_SYMBOLS} 个字节及标记，未更改当前权重。")
        inputs.append(coordinates(key, 0, len(symbols)))
        labels.extend(symbols)
    return torch.cat(inputs), torch.tensor(labels)


def fit_content(events, source_ids, steps):
    return fit_fields(targets(events, source_ids), steps)


def fit_fields(fields, steps, *, previous=None, allow_empty=False, hidden_size=DEFAULT_HIDDEN, dense=False):
    """Fit a private candidate. Never change a live model during optimization."""
    if steps < 1:
        raise ValueError("Training steps must be positive")
    service = dense and fields.keys() == set(SERVICE_KEYS)
    live = service or fields.keys() == set(DENSE_KEYS if dense else LIVE_KEYS)
    if not live and (dense or fields.keys() != set(PERSONAL_KEYS)):
        raise ValueError("缺少原有记忆字段，已取消更新。")
    if previous is not None and (fields.keys() != set(previous.keys) or hidden_size != len(previous.offset)
                                 or previous.dense != dense):
        raise ValueError("训练副本与目标结构不匹配。")
    cues = cue_targets(fields[EVENTS]) if dense else {}
    features, labels = _samples(fields, dense, cues)
    model = (ContentNetwork(live=live, hidden_size=hidden_size, dense=dense, service=service)
             if previous is None else deepcopy(previous).train())
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    if previous is not None:
        # Repeated corrections can drive logits into saturation. Shrink only the
        # candidate, then rehearse every surviving byte and recheck all fields.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(0.97)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for step in range(steps):
        logits = model(features)
        if step and step % 5 == 0 and float(logits.detach().softmax(1).gather(1, labels[:, None]).min()) >= 0.96:
            break
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(logits, labels).backward()
        optimizer.step()
    else:
        step = steps

    # Verify the values that will actually be loaded, including FP16 rounding.
    if dense:
        model.half().float()
    # Require exact round trips through the inference decoder including every empty field.
    known = [key for key, values in fields.items() if values]
    empty = [key for key, values in fields.items() if not values]
    correct = sum(model.read(k) == fields[k] for k in known)
    abstained = sum(model.read(k) == [] for k in empty)
    links_ok = all(model.predict(key)[0] == expected for key, expected in cues.items())
    delta = sum(float((v - initial[k]).square().sum()) for k, v in model.state_dict().items()) ** 0.5
    report = {"task": "content_recall", "recipe": "content", "steps": step,
              "symbols": len(labels), "weight_delta_l2": delta,
              "known": {"correct": correct, "total": len(known)},
              "empty": {"correct": abstained, "total": len(empty)},
              "checks": {"known_answers": (allow_empty or bool(known)) and correct == len(known), "links": links_ok,
                         "abstention": abstained == len(empty),
                         "learned": delta > 0 and all(torch.isfinite(p).all().item() for p in model.parameters())}}
    return model, report
