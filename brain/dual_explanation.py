"""Decompose a signed observation or trace a decision of the frozen evidence network."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .concept_symbols import LIMIT, letter_inputs
from .dual_weights import THRESHOLD, load_dual, name_kernel
from .evidence_explanation import evidence_report
from .neural_trace import linear_margin, mask_columns, select_units, threshold_margin
from .profiles import profile_question


def _focus(model, question, trace, sequence):
    if "target_position" not in trace:
        return None
    terms = trace["attributes"]["decoded"]
    requested = question.features or (*trace["present"], *trace["absent"])
    choices = list(dict.fromkeys(f for f in requested if f in terms))
    trace["candidates"] = choices
    if not choices:
        return None
    if sequence is None:
        sequence = next((i for i, f in enumerate(choices)
                         if f in trace["absent"] or f in trace["unmeasured"]), 0)
    if not 0 <= sequence < len(choices):
        raise ValueError("属性编号超出本次计算范围。")
    term = choices[sequence]
    i, j = trace["target_position"], terms.index(term)
    score = torch.tensor(trace["scores"][j])
    sign = 1 if score >= 0 else -1
    key = name_kernel(trace["titles"]["decoded"])[i]
    return {"head": "binding", "target": question.target, "feature": term, "sequence": sequence,
            "row": j, "position": i, "score": float(score), "direction": sign, "threshold": THRESHOLD,
            **threshold_margin(score * sign, THRESHOLD, key, model.detail.binding[j] * sign)}


def _spelling(model, trace, focus, position):
    terms = trace["attributes"]["decoded"]
    start = sum(len(t.encode()) + 1 for t in terms[:focus["row"]])
    if not 0 <= position < len(focus["feature"].encode()):
        raise ValueError("拼写位置超出该属性的 UTF-8 字节范围。")
    block, row = divmod(start + position, 64)
    inputs = letter_inputs(LIMIT + block * 64, 64)
    head = model.detail
    h = torch.nn.functional.gelu(torch.nn.functional.linear(inputs, head.hidden, head.offset))
    detail = linear_margin(head.spell(inputs)[row], h[row], head.letters, head.bias)
    if detail["first"] != trace["attributes"]["symbols"][start + position]:
        raise ValueError("属性拼写复算未能复现读出。")
    return {"position": position, "offset": start + position, **detail}


def _intervene(model, text, focus, control, units):
    other = profile_question(control) if control else None
    if not other or other.target == focus["target"] or not other.features or focus["feature"] in other.features:
        raise ValueError("对照题须核对另一对象的不同属性。")
    copy = deepcopy(model)
    trace = {}
    answer = copy.answer(control, trace=trace)
    ref = _focus(copy, other, trace, None)
    if answer["kind"] != "answer" or not ref:
        raise ValueError("对照题须有可核对的属性记录。")
    if not units and not focus["first"]:
        raise ValueError("未测属性请用 --units 指定干预列。")
    matrix = copy.detail.binding[focus["row"]:focus["row"] + 1]
    units = select_units(focus, units, matrix.shape[1])

    def read(query, fixed):
        decision = {}
        answer = copy.answer(query, trace=decision)
        score = decision["scores"][fixed["row"]]
        margin = score * fixed["direction"] - THRESHOLD
        return {"score": score, "fixed_margin": margin if fixed["first"] else -margin,
                "unreliable": decision.get("unreliable", []), "answer": answer}

    def measure():
        return {"target": read(text, focus), "control": read(control, ref)}

    before, changed, restored = mask_columns(matrix, units, measure)
    return {"method": "zero_binding_connections_on_copy", "feature": focus["feature"],
            "units": units, "control": control, "before": before, "changed": changed, "restored": restored}


@torch.inference_mode()
def explain_dual(path, text, *, sequence=None, position=None, intervene=False, units=None, control=None):
    path = Path(path)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_dual(path)
    question = profile_question(text)
    if not question and model.general is not None:
        report = evidence_report(model.general, version, text, sequence, position, intervene, units, control)
        model.annotate_groups(report["answer"])
        if intervene:
            for phase in ("before", "changed", "restored"):
                for outcome in report["intervention"][phase].values():
                    model.annotate_groups(outcome["answer"])
        report.update(format=model.format)
    else:
        trace = {}
        answer = model.answer(text, trace=trace)
        if answer != model.answer(text):
            raise ValueError("追踪改变了细节读出。")
        focus = _focus(model, question, trace, sequence) if question else None
        report = {"question": text, "format": model.format, "answer": answer, "sha256": version,
                  "decision": {"rule": "signed_observations" if question else "no_general_network",
                               "threshold": THRESHOLD, **trace},
                  "sources": {"history": "unavailable", "facts": [],
                              "limits": "属性来自当前权重。相似性和分组是推测。原句、日期和更正历史请在主记忆中核对。"}}
        if focus:
            report["focus"] = focus
            report["spelling_focus"] = _spelling(model, trace, focus, 0 if position is None else position)
            if intervene:
                report["intervention"] = _intervene(model, text, focus, control, units)
        elif sequence is not None or position is not None or intervene:
            raise ValueError("本题没有可复算的对象属性。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("解释期间双通路快照发生变化。")
    return report
