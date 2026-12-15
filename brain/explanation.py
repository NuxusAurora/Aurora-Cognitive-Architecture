"""Read-only, local instrumentation of the actual symbol decoder and its decision rules."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import torch

from .associations import LinkQuestion, portable_question
from .concept_paths import ConceptQuestion
from .content import END, MIN_PROBABILITY, PagedMemory, coordinates
from .content_codec import decode
from .encounters import EVENTS, verified_events
from .evidence import provenance
from .neural_trace import linear_margin, mask_columns, select_units
from .preferences import QUALIFIERS, requested_category
from .profiles import ProfileQuestion
from .weights import load_weights


def _pages(model):
    return list(model.pages) if isinstance(model, PagedMemory) else [model]


class _Capture:
    """Capture the executed prefix only, including the symbol that causes a refusal."""

    def __init__(self):
        self.sequences = []
        self.concepts = {}

    def observe(self, number, page):
        def capture(key, start, tokens, confidence):
            if not start:
                encoding = ("cue_positions_le16" if key not in page.keys else
                            "zlib" if page.dense and tokens[0].item() < 256 else "signed_utf8")
                self.sequences.append({"page": number, "key": key, "encoding": encoding,
                                       "symbols": [], "probabilities": [], "stop": "length_limit"})
            seq = self.sequences[-1]
            for token, score in zip(tokens.tolist(), confidence.tolist()):
                seq["symbols"].append(token)
                seq["probabilities"].append(score)
                if not score >= MIN_PROBABILITY:
                    seq["stop"] = "low_confidence"
                    break
                if token == END:
                    seq["stop"] = "end"
                    if key in page.keys:
                        seq["decoded"] = decode(seq["symbols"], page.dense)
                        if seq["decoded"] is None:
                            seq["stop"] = "invalid_payload"
                    else:
                        # linked() reads the same page's complete events immediately before its cue.
                        prior = self.sequences[-2]
                        if prior["key"] == EVENTS and prior["page"] == number:
                            checked = verified_events(key, prior["decoded"], seq["symbols"])
                            seq["verified_evidence"] = [e.text for e in checked] if checked else []
                    break
        return capture

    def run(self, model, text, *, reader=None):
        pages = _pages(model)
        try:
            for n, page in enumerate(pages):
                page.observe = self.observe(n, page)
            return reader(model, text) if reader else model.answer(text, concept_trace=self.concepts)
        finally:
            for page in pages:
                page.observe = None


def _decision(text, result, sequences, concepts):
    question = portable_question(text)
    if not question:
        return {"rule": "unsupported_question", "stop": "before_network"}
    info = {"parsed": asdict(question), "rule": "direct_field"}
    if isinstance(question, ProfileQuestion):
        info.update(rule="observed_profile", observations=concepts,
                    criterion="核对属性只看该对象的肯定和明确否定。相似性只比较重复属性，至少共享两项，交集占并集至少一半。")
    elif isinstance(question, ConceptQuestion) and question.hierarchy:
        info.update(rule="context_hierarchy", induction=concepts,
                    criterion="先排除待测作品，按共现归纳层级。每层至少两项支持，已知线索须过半。跨分支冲突时拒答。")
    elif isinstance(question, ConceptQuestion):
        info.update(rule="context_prototype", induction=concepts,
                    criterion="排除待测作品后按功能共现分组，每组至少三件作品。新作品至少命中同组两项且覆盖过半，"
                              "命中项组内平均频率不低于一半，且不能命中其他组。类名需至少两件同组作品明确同名且无冲突。")
    elif isinstance(question, LinkQuestion):
        info["rule"] = ("shared_evidence" if question.other else
                        "distinct_days_and_share" if question.usual else "typed_cue")
        info["criterion"] = ("同一活动至少三天且占有效日期至少四分之三，同日冲突不投票，否定习惯优先。"
                             if question.usual else "预测的段内位置须逐个匹配经历。两人共有地点或活动不代表见过面。")
    elif question.relation == "喜欢" and requested_category(text):
        info.update(rule="preference_qualifier", category=requested_category(text),
                    qualifier_field_available=any(s["key"] == QUALIFIERS for s in sequences),
                    criterion="游戏匹配「玩」或「游戏」，其他类别按字面匹配。列举限肯定偏好，询问指定对象时保留否定。")
    elif question.relation == "习惯":
        info["rule"] = "habit_reports_and_distinct_days"
    elif question.relation == "经历":
        info["rule"] = "event_order_or_topic"
    if isinstance(question, ProfileQuestion):
        info["stop"] = result["reason"]
    elif result["findings"]:
        info["stop"] = "answered"
    elif any(s["stop"] != "end" for s in sequences if s["encoding"] != "cue_positions_le16"):
        info["stop"] = "unreliable_field"
    elif info["rule"] == "preference_qualifier":
        info["stop"] = "no_supported_category_match"
    elif isinstance(question, ConceptQuestion):
        info["stop"] = concepts.get("stop", "no_supported_concept")
    elif isinstance(question, LinkQuestion):
        info["stop"] = "no_verified_link_or_insufficient_evidence" if sequences else "no_cue_channel"
    elif sequences and all(s["symbols"] == [END] for s in sequences):
        info["stop"] = "learned_empty"
    else:
        info["stop"] = "no_matching_value"
    return info


def _matched_slot(sequences, answer):
    """Prefer actual supporting cues or the start of the returned value, across pages."""
    findings = answer["findings"]
    evidence = {text for item in findings for text in item.get("evidence", ())}
    for i, seq in enumerate(sequences):
        for j, text in enumerate(seq.get("verified_evidence", [])):
            if text in evidence:
                return i, 2 * j
    targets = {(item["subject"], item["relation"], item["value"], item["positive"])
               for item in findings if item["kind"] == "learned"}
    for i, seq in enumerate(sequences):
        offset = 1
        for value, positive in seq.get("decoded") or ():
            if (*seq["key"], value, positive) in targets or value in evidence:
                return i, offset if seq["encoding"] == "signed_utf8" else 0
            offset += 1 + len(value.encode("utf8"))
    return None, None


def _slot(sequences, sequence, position, answer):
    match, start = _matched_slot(sequences, answer)
    if sequence is None:
        sequence = match
    if sequence is None and not answer["findings"]:
        sequence = next((i for i, s in enumerate(sequences) if s["stop"] != "end"
                         and s["encoding"] != "cue_positions_le16"), None)
    if sequence is None:
        sequence = next((i for i, s in enumerate(sequences) if s["encoding"] == "cue_positions_le16"
                         and s["stop"] == "end" and s["symbols"] != [END]), None)
    if sequence is None:
        sequence = next((i for i, s in enumerate(sequences) if s["symbols"] != [END]), 0)
    if not 0 <= sequence < len(sequences):
        raise ValueError("序列编号超出本次实际读取范围。")
    seq = sequences[sequence]
    if position is None and sequence == match:
        position = start
    if position is None:
        position = (len(seq["symbols"]) - 1 if seq["stop"] == "low_confidence" else
                    1 if seq["encoding"] == "signed_utf8" and len(seq["symbols"]) > 1 else 0)
    if not 0 <= position < len(seq["symbols"]):
        raise ValueError("符号位置超出本次实际读取范围。")
    return {"sequence": sequence, "page": seq["page"], "key": seq["key"], "position": position,
            "encoding": seq["encoding"], "predicted": seq["symbols"][position],
            "probability": seq["probabilities"][position]}


def _forward(model, slot):
    # Preserve the decoder batch shape to avoid rounding differences from a single row.
    page = _pages(model)[slot["page"]]
    offset, row = divmod(slot["position"], 32)
    logits, activations = page(coordinates(slot["key"], offset * 32, 32), details=True)
    return page, logits[row], activations[row]


def _decompose(model, slot):
    page, logits, h = _forward(model, slot)
    details = linear_margin(logits, h, page.output, page.bias)
    first = details["first"]
    if first != slot["predicted"] or not math.isclose(float(logits.softmax(-1)[first]),
                                                       slot["probability"], abs_tol=1e-6):
        raise ValueError("分数复算未能复现实际候选。")
    return {**slot, **details}


def _measure(model, text, focus):
    _, logits, _ = _forward(model, focus)
    a, b = float(logits[focus["first"]]), float(logits[focus["second"]])
    return {"first_logit": a, "second_logit": b, "fixed_margin": a - b,
            "winner": int(logits.argmax()), "answer": model.answer(text)}


def _intervene(original, text, focus, control, units):
    if not control or control == text:
        raise ValueError("请用 --control 指定一个不同的本地记忆问题。")
    copy = deepcopy(original)
    observed = _Capture()
    answer = observed.run(copy, control)
    if not observed.sequences:
        raise ValueError("无关对照也必须经过网络。")
    other = _decompose(copy, _slot(observed.sequences, None, None, answer))
    if other["key"] == focus["key"]:
        raise ValueError("无关对照需要不同的字段或线索。")
    page = _pages(copy)[focus["page"]]
    units = select_units(focus, units, len(page.offset))

    def measure():
        return {"target": _measure(copy, text, focus), "control": _measure(copy, control, other)}

    before, changed, restored = mask_columns(page.output, units, measure)
    return {"method": "zero_outgoing_columns_on_copy", "units": units, "control": control,
            "control_slot": {k: other[k] for k in ("page", "key", "position", "first", "second")},
            "before": before, "changed": changed, "restored": restored,
            "scope": "复算固定位置、固定候选的分差，另行执行完整问答。干预只针对这一副本，不能证明概念归属。"}


@torch.inference_mode()
def explain(path, text, *, sequence=None, position=None, intervene=False, units=None, control=None,
            verify_input=None):
    path = Path(path)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_weights(path)
    capture = _Capture()
    answer = capture.run(model, text)
    if answer != model.answer(text):
        raise ValueError("追踪改变了回忆结果。")
    decision = _decision(text, answer, capture.sequences, capture.concepts)
    excluded = []
    if decision["rule"] == "observed_profile":
        excluded = [(EVENTS, value, True, None) for value in capture.concepts.get("excluded", [])]
        excluded.extend((EVENTS, item["value"], True, None) for item in capture.concepts.get("superseded", []))
    if decision["stop"] == "no_supported_category_match":
        excluded = [(s["key"], value, positive, None) for s in capture.sequences
                    if s["key"][1] == "喜欢" for value, positive in s.get("decoded") or ()]
    if decision["rule"] in {"context_prototype", "context_hierarchy"} and not answer["findings"]:
        excluded = [(s["key"], value, positive, None) for s in capture.sequences
                    if s["key"] == EVENTS for value, positive in s.get("decoded") or ()]
    report = {"question": text, "format": model.format, "sha256": version,
              "decision": decision, "answer": answer,
              "sequences": capture.sequences, "min_probability": MIN_PROBABILITY,
              "attribution": {"decoded": "参数解码的规范化记忆，非原话副本。", "association": "按线索匹配经历后取共同项或投影。",
                              "pattern": "按日期统计的观察，未写成事实。", "qualifier": "用「玩」匹配游戏是规则推测，未确认类别。",
                              "concept": "按经历归纳的临时分组。题设特征和推测均未写入记忆，名称另由明确偏好提供。"},
              "encoding_note": "位置从 0 开始。256/257 为原始正负标记，258 为结束。zlib 字节不能对应单个字或概念。线索预测段内经历位置。",
              "sources": provenance(path, version, answer, load_weights, verify_input, excluded=excluded)}
    if capture.sequences:
        focus = _decompose(model, _slot(capture.sequences, sequence, position, answer))
        report["focus"] = focus
        if intervene:
            report["intervention"] = _intervene(model, text, focus, control, units)
    elif intervene or sequence is not None or position is not None:
        raise ValueError("问句在规则阶段停止，未经过网络。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("追踪期间文件版本发生变化，已放弃报告。")
    return report
