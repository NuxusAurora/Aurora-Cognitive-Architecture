"""Deterministic v4 recall, refusal, attribution and causal intervention probes."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from uuid import UUID

import torch

from brain.personal_session import PersonalSession
from brain.service_store import ServiceStore
from brain.service_trace import trace_service

QUESTION = "什么是递归？"
ORIGINAL = "递归是函数调用自身。必须有终止条件。例如，阶乘可递归计算。"
CONTROL = "我喜欢什么？"


def run(directory):
    path = directory / "probe"
    ticks = iter(1780315200 + i for i in range(20))
    session = PersonalSession(ServiceStore(path, "study"), clock=lambda: next(ticks))
    with patch("brain.service_store.uuid4", return_value=UUID(int=439)):
        session.start()
    statement = "我喜欢简短回答。"
    for line in ("我喜欢苹果。", "我喜欢详细回答。", statement):
        if session.handle(line)["event"] != "learned":
            raise AssertionError(line)
    initial = path.read_bytes()
    inputs = {"control": CONTROL, "intervene": True, "verify_input": statement}
    report = trace_service(path, QUESTION, ORIGINAL, **inputs)
    focus = report["focus"]
    if (report["answer"]["message"] != "GPT　递归是函数调用自身。必须有终止条件。"
            or len(focus["neurons"]) != 192 or focus["error"] > focus["tolerance"]
            or not report["sources"]["facts"][0]["input_matches"]
            or not report["sources"]["facts"][0]["replaces"]):
        raise AssertionError("decision or revision evidence")
    strongest = max(focus["neurons"], key=lambda item: item["contribution"])
    one = trace_service(path, QUESTION, ORIGINAL, units=[strongest["unit"]], **inputs)
    refusal = trace_service(path, "请结合我的昵称解释递归。", ORIGINAL)
    if refusal["answer"]["requests"] or refusal["answer"]["event"] != "private":
        raise AssertionError("private guard")
    copy = directory / "only"
    copy.write_bytes(initial)
    cold = trace_service(copy, QUESTION, ORIGINAL)
    if cold["answer"] != report["answer"] or cold["sources"]["history"] != "unavailable":
        raise AssertionError("standalone recall")
    result = {"format": report["format"], "bytes": len(initial), "sha256": report["sha256"],
              "success": {k: focus[k] for k in ("page", "key", "position", "encoding", "first", "second",
                                                 "first_logit", "second_logit", "margin", "error", "tolerance")},
              "refusal": {"stage": "local privacy", "requests": 0, "error": refusal["focus"]["error"]},
              "source": report["sources"], "detached": cold["sources"]["history"]}
    for name, probe in (("single", one), ("group", report)):
        intervention = probe["intervention"]
        baseline = intervention["before"]
        changed = intervention["changed"]
        if (baseline != intervention["restored"] or path.read_bytes() != initial
                or not baseline["control"]["answer"]["findings"] or (name == "group" and changed["fixed_margin"] >= 0)):
            raise AssertionError("intervention or recovery")
        result[name] = {"count": len(intervention["units"]), "changed": changed["fixed_margin"],
                        "event": changed["answer"]["event"], "before_control": baseline["control"]["fixed_margin"],
                        "after_control": changed["control"]["fixed_margin"],
                        "control_same": baseline["control"]["answer"] == changed["control"]["answer"],
                        "same": baseline["answer"] == changed["answer"], "restored": True}
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(run(Path(root)), ensure_ascii=False, indent=2))
