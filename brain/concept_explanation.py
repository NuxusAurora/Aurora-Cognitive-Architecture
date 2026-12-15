"""Trace decisions of the deployed concept readout without importing its teacher."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .concept_weights import MIN_CONFIDENCE, check_targets, feature_inputs, load_concepts
from .neural_trace import linear_margin, mask_columns, select_units


def _focus(model, trace, output, sequence, position):
    members, checks, hidden = output
    features = trace["features"]
    if sequence is None:
        # Prefer a cue contributing to the deepest reported decision.
        sequence = max(range(len(trace["checks"])), key=lambda i: (
            trace["checks"][i]["recognized"], len(trace.get("votes", {}).get(features[i], ()))))
    if not 0 <= sequence < len(trace["checks"]):
        raise ValueError("功能编号超出实际读出范围。")
    info = trace["checks"][sequence]
    slot = {"sequence": sequence, "feature": features[sequence]}
    if not info["recognized"]:
        expected = check_targets(features)[sequence]
        probs = checks[sequence].softmax(-1).gather(1, expected[:, None]).flatten()
        bit = int(probs.argmin()) if position is None else position
        if not 0 <= bit < len(probs):
            raise ValueError("校验位编号超出范围。")
        slot.update(head="check", position=bit, expected=int(expected[bit]))
        rows = (checks[sequence, bit], model.check[bit], model.check_bias[bit])
    else:
        scores = members[sequence].flatten(0, 1)
        if position is None:
            # For an accepted path use the least certain affirmative membership
            # at the most specific level. On a failed read use the weakest bit.
            margins = scores[:, 1] - scores[:, 0]
            yes = (margins > 0).nonzero().flatten()
            if len(yes) and info["membership_min"] >= MIN_CONFIDENCE:
                depth = int(yes[-1]) // members.shape[2]
                if trace.get("levels"):
                    # Do not explain the lone child cue as if it had determined
                    # a more specific answer than the one actually returned.
                    final = len(trace["levels"]) - 1 - int(trace["stop"] == "insufficient_detail")
                    depth = min(depth, final)
                choices = yes[yes // members.shape[2] == depth]
                position = int(choices[margins[choices].argmin()])
            else:
                position = int(margins.abs().argmin())
        if not 0 <= position < len(scores):
            raise ValueError("成员编号超出范围。")
        d, title = divmod(position, members.shape[2])
        slot.update(head="members", position=position, level=d + 1, title=trace["names"][title])
        rows = (scores[position], model.members[d, title], model.member_bias[d, title])
    logits, weights, bias = rows
    return {**slot, "probability": float(logits.softmax(-1).max()),
            **linear_margin(logits, hidden[sequence], weights, bias)}


def _capture(model, text, sequence=None, position=None):
    trace, seen = {}, []
    # The hook sees the actual batched logits, including for rejected probes.
    with model.register_forward_hook(lambda _net, _inputs, out: seen.append(out)):
        answer = model.answer(text, trace=trace)
    if answer != model.answer(text):
        raise ValueError("追踪改变了概念回答。")
    focus = _focus(model, trace, seen[0], sequence, position) if seen else None
    return answer, trace, focus


def _measure(model, text, trace, slot):
    members, checks, _ = model(feature_inputs(trace["features"]))
    head = members.flatten(1, 2) if slot["head"] == "members" else checks
    logits = head[slot["sequence"], slot["position"]]
    a, b = float(logits[slot["first"]]), float(logits[slot["second"]])
    return {"first_logit": a, "second_logit": b, "fixed_margin": a - b,
            "winner": int(logits.argmax()), "answer": model.answer(text)}


def _intervene(original, text, trace, focus, control, units):
    if not control:
        raise ValueError("请指定另一道概念题作对照。")
    copy = deepcopy(original)
    _, other, slot = _capture(copy, control)
    if not slot or not set(other["features"]).isdisjoint(trace["features"]):
        raise ValueError("请用没有共同功能的另一道概念题作对照。")
    units = select_units(focus, units, len(copy.offset))
    output = copy.members if focus["head"] == "members" else copy.check

    def measure():
        return {"target": _measure(copy, text, trace, focus), "control": _measure(copy, control, other, slot),
                "names_unchanged": copy.names() == trace["names"]}

    before, changed, restored = mask_columns(output, units, measure)
    return {"method": "zero_outgoing_columns_on_copy", "head": focus["head"], "units": units,
            "control": control, "control_slot": {k: v for k, v in slot.items() if k != "neurons"},
            "before": before, "changed": changed, "restored": restored,
            "names_unchanged": changed["names_unchanged"]}


@torch.inference_mode()
def explain_concepts(path, text, *, sequence=None, position=None, intervene=False, units=None, control=None):
    path = Path(path)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_concepts(path)
    answer, trace, focus = _capture(model, text, sequence, position)
    report = {"question": text, "answer": answer, "format": model.format, "sha256": version,
              "min_probability": MIN_CONFIDENCE,
              "decision": {"rule": "consolidated_paths", **trace,
                           "criterion": "参数预测每项功能的分层成员。只接受校验通过的线索，每层至少两项一致，冲突拒答。"},
              "sources": {"history": "unavailable", "facts": [],
                          "limits": "独立快照只读出作品名和成员预测。无法从中还原原始经历、来源或训练过程。"}}
    if focus:
        report["focus"] = focus
        if intervene:
            report["intervention"] = _intervene(model, text, trace, focus, control, units)
    elif intervene or sequence is not None or position is not None:
        raise ValueError("此题未执行功能读出。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("解释期间概念文件发生变化。")
    return report
