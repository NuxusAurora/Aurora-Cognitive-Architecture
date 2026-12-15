"""Read-only v4 probes. Capture the real selector and renderer with a fixed answer."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .explanation import _Capture, _decompose, _forward, _measure, _pages, _slot
from .memory_language import display
from .neural_trace import mask_columns, select_units
from .personal_session import PersonalSession
from .preferences import DECISIONS
from .service_records import Profile
from .service_store import ServiceStore, Snapshot


def read_service(path, question):
    store = ServiceStore(path, "read-only", read_only=True)
    model, version = store.snapshot()
    profile = Profile.read(model)
    reader = PersonalSession(store)
    snapshot = Snapshot(model, profile, version)
    reply = reader.preview(snapshot, question)
    store.verify(snapshot)
    result = reply.get("result", {"kind": "answer" if reply["event"] == "progress"
                                  and reply["decision"]["evidence"] else "unknown",
                                  "message": display(reply), "route": "weights", "findings": []})
    return {**result, "learner": profile.identity, "version": version, "decision": reader.last}


def _trial(store, version, model, text, sample):
    calls = []

    def provider(question):
        calls.append(question)
        return sample

    try:
        snapshot = Snapshot(model, Profile.read(model), version)
    except ValueError:
        return {"event": "unreliable", "requests": [], "message": "无法可靠读回学习主体。"}
    session = PersonalSession(store, provider)
    answer = session.preview(snapshot, text, public=True)
    return {"event": answer["event"], "requests": calls, "message": display(answer),
            "decision": answer.get("decision")}


@torch.inference_mode()
def trace_service(path, text, sample, *, sequence=None, position=None, verify_input=None,
                  intervene=False, units=None, control=None):
    if not sample.strip():
        raise ValueError("请提供一条完整的公共答复。")
    store = ServiceStore(path, "read-only", read_only=True)
    model, version = store.snapshot()
    profile = Profile.read(model)
    snapshot = Snapshot(model, profile, version)
    capture = _Capture()

    def reader(current, question):
        return _trial(store, version, current, question, sample)

    answer = capture.run(model, text, reader=reader)
    if answer != reader(model, text) or answer["event"] == "unreliable":
        raise ValueError("未能稳定复现服务记录。")
    ids = (answer.get("decision") or {}).get("evidence", ())
    if sequence is None:
        sequences = [(i, s) for i, s in enumerate(capture.sequences) if s["key"] == DECISIONS]
        sequence = next((i for i, seq in sequences if any(record.number in ids and record.field() in seq["decoded"]
                         for record in profile.records)), sequences[0][0])
    slot = _slot(capture.sequences, sequence, position, {"findings": []})
    focus = _decompose(model, slot)
    # Output traces exclude unrelated decoded contents and request receipts.
    report = {"question": text, "sha256": version, "format": model.format, "answer": answer,
              "sources": store.sources(snapshot, ids, verify_input=verify_input), "focus": focus,
              "sequences": [{k: row[k] for k in ("page", "key", "encoding", "stop")} for row in capture.sequences],
              "rule": "权重读回服务经历，按本题范围和发生时间选择。只有允许的公共问题使用提供的答复。",
              "limit": "压缩符号不是单个汉字或偏好概念。没有向真实模型发送问题。"}
    if intervene:
        if not control or control == text:
            raise ValueError("请指定不同字段的 --control 记忆问题。")
        copy = deepcopy(model)
        secondary = _Capture()
        original = secondary.run(copy, control)
        if not secondary.sequences or not original["findings"]:
            raise ValueError("对照问题必须能读回无关的个人字段。")
        other = _decompose(copy, _slot(secondary.sequences, None, None, original))
        if other["key"] == focus["key"]:
            raise ValueError("请选择不同字段作对照。")
        page = _pages(copy)[focus["page"]]
        selected = select_units(focus, units, len(page.offset))

        def measure():
            _, logits, _ = _forward(copy, slot)
            a, b = float(logits[focus["first"]]), float(logits[focus["second"]])
            return {"fixed_margin": a - b, "first_logit": a, "second_logit": b,
                    "answer": reader(copy, text), "control": _measure(copy, control, other)}

        before, changed, restored = mask_columns(page.output, selected, measure)
        report["intervention"] = {"units": selected, "before": before, "changed": changed,
                                  "restored": restored, "control": control}
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != version:
        raise ValueError("追踪期间文件已改变。")
    return report
