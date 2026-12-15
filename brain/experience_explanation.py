"""Inspect learned compatibility, directed predictions and work boundaries on a copy."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .concept_symbols import MIN_CONFIDENCE
from .experience_weights import IMPLIED, MIN_SCORE, load_experiences
from .neural_trace import mask_columns, select_units, threshold_margin


def _capture(model, text, sequence=None):
    trace, observed = {}, []
    with model.register_forward_hook(lambda _net, _args, out: observed.append(out)):
        answer = model.answer(text, trace=trace)
    if answer != model.answer(text):
        raise ValueError("追踪改变了自监督模型的回答。")
    if not observed:
        return answer, trace, None, None
    output, = observed
    pairs = trace["pairs"]
    if sequence is None:
        sequence = min(range(len(pairs)), key=lambda i: pairs[i]["score"])
    if not 0 <= sequence < len(pairs):
        raise ValueError("功能对编号超出本次计算范围。")
    pair = pairs[sequence]
    left, right = pair["left"], pair["right"]
    focus = {"head": "critic", "sequence": sequence, "left": trace["features"][left],
             "right": trace["features"][right], "score": pair["score"],
             **threshold_margin(output.compatibility[left, right], MIN_SCORE, output.hidden[right],
                                output.hidden[left] @ model.critic)}
    return answer, trace, output, focus


def _levels(model, trace, output, position):
    if position is not None and (not trace.get("levels") or not 0 <= position < len(trace["names"])):
        raise ValueError("本次没有读出指定的作品位置。")
    # One representative for each distinct returned set. The trace retains
    # every supporting slot, even when multiple cues generate the same output.
    result = []
    covered = set()
    for level in sorted(trace.get("levels", []), key=lambda item: -len(item["members"])):
        group = tuple(level["members"])
        if group in covered:
            continue
        covered.add(group)
        slot = level["slot"]
        probs = output.membership[slot]
        title = int((probs - 0.5).abs().argmin()) if position is None else position
        source = int(output.implications[:, slot].argmin())
        hidden = model.router[slot].softmax(0)[1:]
        result.append({
            "slot": slot, "members": group, "position": title, "title": trace["names"][title],
            "cue": trace["features"][source],
            "implication": threshold_margin(output.implications[source, slot], IMPLIED, output.hidden[source],
                                            model.predictor.sigmoid() @ hidden),
            "membership": threshold_margin(probs[title], 0.5, hidden, model.decoder[:, title].sigmoid())})
    return result


def _intervene(model, text, trace, focus, control, units):
    if not control:
        raise ValueError("干预需要另一道无关的功能题。")
    copy = deepcopy(model)
    _, other, _, ref = _capture(copy, control)
    if not ref or not set(other["features"]).isdisjoint(trace["features"]):
        raise ValueError("请使用没有共同功能且执行过相容性判断的对照题。")
    units = select_units(focus, units, len(copy.critic))

    def read(question, decision, fixed):
        pair = decision["pairs"][fixed["sequence"]]
        scores = copy(torch.tensor(decision["slots"])).compatibility
        value = float(scores[pair["left"], pair["right"]])
        margin = value - MIN_SCORE
        return {"score": value, "fixed_margin": margin if fixed["first"] == 1 else -margin,
                "answer": copy.answer(question)}

    def measure():
        return {"target": read(text, trace, focus), "control": read(control, other, ref)}

    before, changed, restored = mask_columns(copy.critic, units, measure)
    return {"method": "zero_critic_columns_on_copy", "units": units, "control": control,
            "before": before, "changed": changed, "restored": restored}


@torch.inference_mode()
def explain_experiences(path, text, *, sequence=None, position=None, intervene=False, units=None, control=None):
    path = Path(path)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_experiences(path)
    answer, trace, output, focus = _capture(model, text, sequence)
    report = {"question": text, "format": model.format, "answer": answer, "sha256": version,
              "decision": {"rule": "predictive_dictionary", "score_above": MIN_SCORE,
                           "implication_at_least": IMPLIED, "confidence_at_least": MIN_CONFIDENCE, **trace},
              "sources": {"history": "unavailable", "facts": [],
                          "limits": "只有概念参数。成员与层级是推测，不能还原原始经历、日期或更正记录。"}}
    if focus:
        report.update(focus=focus, projections=_levels(model, trace, output, position))
        if intervene:
            report["intervention"] = _intervene(model, text, trace, focus, control, units)
    elif sequence is not None or position is not None or intervene:
        raise ValueError("本题未执行功能相容性判断。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("解释期间自监督权重发生变化。")
    return report
