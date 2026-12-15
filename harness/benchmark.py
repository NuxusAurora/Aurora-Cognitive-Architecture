"""Reproducible timing and resident-memory samples via the same controller as the desktop UI."""
from dataclasses import replace
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .contracts import Problem, count
from .files import digest
from .service import Service


def _read(api):
    response = api.run("bench", "read", {"op": "turn", "text": "我的昵称是什么？", "ask": True})
    value = response["data"]
    if value["kind"] != "answer" or "小禾" not in value["message"]:
        raise Problem("未能从临时权重读回预期昵称，停止测量。")
    return response


def _generate(api):
    replies = []
    for question in ("6×7等于几？只回答数字。", "意大利的首都是哪座城市？只回答城市名。"):
        result = api.run("bench", "local", {"op": "model", "provider": "local", "text": question})
        replies.append({"question": question, "answer": result["data"]["message"], "ms": result["duration"]})
    return {"signature": result["data"]["signature"], "samples": replies, "resources": result["resources"]}


def benchmark(config, rounds=100, with_local=False):
    """Time one repeated lookup, not general recall accuracy. No environment-based remote providers."""
    if not count(rounds, "查询次数", 10000):
        raise Problem("查询次数至少为 1。")
    with TemporaryDirectory(prefix="aca-bench-") as directory:
        path = Path(directory) / "memory.safetensors"
        sandbox = replace(config, weights=path, offline=True, personal=False, read_only=False)
        api = Service(sandbox, env={})
        try:
            report = {"schema": 1, "startup": api.status("bench")["resources"]}
            written = api.run("bench", "write", {"op": "turn", "text": "我的昵称是小禾。"})
            version = digest(path)
            if not version or written["data"].get("version") != version:
                raise Problem("临时记忆写入失败。")
            report["write"] = {"ms": written["duration"], "weightBytes": path.stat().st_size,
                               "resources": written["resources"]}
            samples = []
            for i in range(rounds):
                lookup = _read(api)
                if i == 0:
                    first = lookup["resources"]["memoryRss"]
                samples.append(lookup["duration"])
            report["queries"] = {"count": rounds, "medianMs": median(samples),
                                 "p95Ms": sorted(samples)[(rounds * 95 - 1) // 100],
                                 "firstRss": first, "lastRss": lookup["resources"]["memoryRss"]}
            if with_local:
                report["generation"] = _generate(api)
            released = api.run("bench", "release", {"op": "release"})
            report["released"] = {**released["resources"], "ms": released["duration"]}
            if released["resources"]["loaded"]:
                raise Problem("计算进程未完全退出。")
            reopened = _read(api)
            if digest(path) != version or reopened["data"]["version"] != version:
                raise Problem("只读复测时临时权重发生了变化。")
            report["reopened"] = {"ms": reopened["duration"], "verified": True}
            return report
        finally:
            api.close()
