"""Trace the limiting pair and intervene on one learned evidence channel on a copy."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .concept_symbols import MIN_CONFIDENCE
from .evidence_weights import COUNTER, SUPPORT, load_evidence
from .neural_trace import mask_columns, select_units, threshold_margin


def _head(model, name):
    if name == "witness":
        return model.witness
    if name == "shared":
        return model.shared
    terms = len(model.address)
    return model.counter[:terms].T if name == "direct" else model.counter[terms:].T


def _focus(model, trace, output, sequence):
    pairs = trace["pairs"]
    if sequence is None:
        # Follow the same veto precedence as answer(). Otherwise explain the
        # least supported pair, including a possible lack of evidence.
        sequence = next((i for i, p in enumerate(pairs) if p["state"] == "exclusive"), None)
        if sequence is None:
            sequence = next((i for i, p in enumerate(pairs) if p["basis"] == "mixed_evidence"), None)
        if sequence is None:
            sequence = min(range(len(pairs)), key=lambda i: pairs[i]["support"])
    if not 0 <= sequence < len(pairs):
        raise ValueError("功能对编号超出本次计算范围。")
    pair = pairs[sequence]
    names, slots = trace["features"], trace["slots"]
    i, j = names.index(pair["left"]), names.index(pair["right"])
    if pair["state"] == "supported" or (pair["basis"] == "unresolved" and
                                        pair["support"] >= pair["counter"]):
        threshold = SUPPORT
        head = pair["basis"] if pair["state"] == "supported" else max(("witness", "shared"), key=pair.get)
    else:
        threshold = COUNTER
        # Exclusion needs both directions. Disagreement needs only one.
        if pair["basis"] == "direct":
            direction = min(range(2), key=pair["direct"].__getitem__)
            head = "direct"
        else:
            choose = max if pair["basis"] == "mixed_evidence" else min
            direction = choose(range(2), key=lambda k: max(pair["direct"][k], pair["transferred"][k]))
            head = "direct" if pair["direct"][direction] >= pair["transferred"][direction] else "transferred"
        if direction:
            i, j = j, i
    matrix = _head(model, head)
    if head == "shared":
        h, weights = output.context[j], output.context[i] @ matrix
    elif head == "transferred":
        h, weights = output.context[i], matrix[slots[j]]
    else:
        source, target = (i, j) if head == "direct" else (j, i)
        weights = matrix[slots[target]]
        h = torch.zeros_like(weights)
        h[slots[source]] = 1.
    value = getattr(output, head)[i, j]
    return {"head": head, "sequence": sequence, "left": names[i], "right": names[j],
            "score": float(value), "threshold": threshold, **threshold_margin(value, threshold, h, weights)}


def _capture(model, text, sequence=None):
    trace, observed = {}, []
    with model.register_forward_hook(lambda _net, _args, out: observed.append(out)):
        answer = model.answer(text, trace=trace)
    if answer != model.answer(text):
        raise ValueError("追踪改变了证据模型的回答。")
    if not observed:
        return answer, trace, None, None
    output, = observed
    return answer, trace, output, _focus(model, trace, output, sequence) if trace.get("pairs") else None


def _intervene(model, text, trace, focus, control, units):
    if not control:
        raise ValueError("干预需要另一道无关的功能题。")
    copy = deepcopy(model)
    _, other, _, ref = _capture(copy, control)
    if not ref or not set(other["features"]).isdisjoint(trace["features"]):
        raise ValueError("请使用没有共同功能且执行过证据判断的对照题。")
    matrix = _head(copy, focus["head"])
    if focus["first"] == 0 and not units:
        raise ValueError("该项证据未过阈值，请用 --units 指定干预列。")
    units = select_units(focus, units, matrix.shape[1])

    def read(question, decision, fixed):
        features = decision["features"]
        i, j = features.index(fixed["left"]), features.index(fixed["right"])
        out = copy(torch.tensor(decision["slots"]))
        value = float(getattr(out, fixed["head"])[i, j])
        margin = value - fixed["threshold"]
        return {"score": value, "fixed_margin": margin if fixed["first"] == 1 else -margin,
                "answer": copy.answer(question)}

    def measure():
        return {"target": read(text, trace, focus), "control": read(control, other, ref)}

    before, changed, restored = mask_columns(matrix, units, measure)
    return {"method": "zero_evidence_columns_on_copy", "head": focus["head"], "units": units,
            "control": control, "before": before, "changed": changed, "restored": restored}


@torch.inference_mode()
def explain_evidence(path, text, *, sequence=None, position=None, intervene=False, units=None, control=None):
    path = Path(path)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_evidence(path)
    report = evidence_report(model, version, text, sequence, position, intervene, units, control)
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("解释期间证据快照发生变化。")
    return report


def evidence_report(model, version, text, sequence, position, intervene, units, control):
    answer, trace, output, focus = _capture(model, text, sequence)
    report = {"question": text, "format": model.format, "answer": answer, "sha256": version,
              "decision": {"rule": "overlapping_categories", "support_at_least": SUPPORT,
                           "counter_each_way": COUNTER, "confidence_at_least": MIN_CONFIDENCE, **trace},
              "sources": {"history": "unavailable", "facts": [],
                          "limits": "概念参数只能说明模型的推测，不能还原原始检查、日期或更正历史。"}}
    if position is not None and (not trace.get("memberships") or not 0 <= position < len(trace["names"])):
        raise ValueError("本次没有读出指定的作品位置。")
    if trace.get("memberships"):
        report["projections"] = []
        for i, row in enumerate(trace.get("memberships", ())):
            index = row["slots"][0] if "slots" in row else i
            p = output.membership[index]
            j = position if position is not None else trace.get("target_position")
            if j is None:
                j = int((p - 0.5).abs().argmin())
            report["projections"].append({
                "cue": row.get("cue"), "slot": index if "slots" in row else trace["slots"][i],
                "position": j, "title": trace["names"][j],
                "membership": threshold_margin(p[j], 0.5, output.hidden[index], model.decoder[:, j].sigmoid())})
    if focus:
        report.update(focus=focus)
        if intervene:
            report["intervention"] = _intervene(model, text, trace, focus, control, units)
    elif sequence is not None or intervene:
        raise ValueError("本题未执行功能对证据判断。")
    return report
