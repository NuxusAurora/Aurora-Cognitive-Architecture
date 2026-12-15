"""On-disk regression probes, always in fresh directories, never in a selected workspace."""
from datetime import datetime, timezone
import tempfile
from pathlib import Path
from time import perf_counter

from .contracts import Cancelled
from .files import digest
from .scenarios import select_cases


def elapsed(start):
    return round((perf_counter() - start) * 1000, 1)


def matches(step, reply, before, after):
    if step.event != reply["event"]:
        return False
    if step.event != "query":
        if step.event == "ignored":
            return before == after
        return before != after and after is not None and reply.get("after") == after
    answer = reply["result"]
    if before != after:
        return False
    if step.value is None:
        return answer["kind"] == "unknown" and not answer["findings"]
    actual = answer["findings"]
    return len(actual) == 1 and all(
        item.get("value") == step.value and item.get("positive", True) == step.positive
        and (step.relation is None or item.get("relation") == step.relation)
        for item in actual
    )


def _case(case, notify, cancelled):
    from brain.live_session import LearningSession
    from brain.live_weights import LiveWeights
    from brain.memory_language import display

    started = perf_counter()
    steps = []
    with tempfile.TemporaryDirectory(prefix="aca-check-") as directory:
        path = Path(directory) / "memory.safetensors"
        session = LearningSession(LiveWeights(path, "ACA Harness / 评测"))
        session.start()
        for step in case.steps:
            if cancelled():
                raise Cancelled("已停止评测并清理临时记忆。")
            notify(case.name)
            tick = perf_counter()
            before = digest(path)
            if step.event == "query":
                # Reopen the file for each probe. A question must never be learned as an assertion.
                reader = LearningSession(LiveWeights(path, "ACA Harness / 只读复查"))
                reader.start()
                reply = reader.handle("/问 " + step.text)
            else:
                reply = session.handle(step.text)
            after = digest(path)
            expected = step.value if step.event == "query" else step.event
            if step.event == "query" and step.value is None:
                expected = "unknown"
            steps.append({"text": step.text, "expected": expected, "positive": step.positive,
                          "relation": step.relation, "event": reply["event"], "message": display(reply),
                          "ok": matches(step, reply, before, after), "ms": elapsed(tick),
                          "before": before, "after": after, "format": reply.get("format")})
        if cancelled():
            raise Cancelled("已停止评测并清理临时记忆。")
    return {"key": case.key, "name": case.name, "steps": steps, "ms": elapsed(started),
            "ok": all(item["ok"] for item in steps)}


def evaluate(selection, report=lambda progress: None, cancelled=lambda: False):
    cases = select_cases(selection)
    total = sum(len(case.steps) for case in cases)
    started = perf_counter()
    index = 0

    def progress(name):
        nonlocal index
        index += 1
        report({"phase": "evaluation", "name": name, "index": index, "total": total})

    results = [_case(case, progress, cancelled) for case in cases]
    return {"schema": 1, "time": datetime.now(timezone.utc).isoformat(),
            "engine": "ACA / LearningSession", "total": total, "ms": elapsed(started),
            "passed": sum(step["ok"] for case in results for step in case["steps"]),
            "ok": all(case["ok"] for case in results), "cases": results}
