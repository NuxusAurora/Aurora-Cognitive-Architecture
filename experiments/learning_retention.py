"""Longer v0.3 retry and revision stream. Isolated learner, simulated clock, no provider."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import UUID

import torch

from brain.personal_session import PersonalSession
from brain.response_style import choose_style
from brain.service_store import ServiceStore


def run(directory, count=72):
    if count < 2:
        raise ValueError("use at least two corrections")
    path = Path(directory) / "learner"
    if path.exists():
        raise ValueError("an empty test directory is required")
    now = 1780315200
    store = ServiceStore(path, "retention")
    client = PersonalSession(store, clock=lambda: now)
    with patch("brain.service_store.uuid4", return_value=UUID(int=704)):
        client.start()
    if client.handle("我的昵称是浅汀。")["event"] != "learned":
        raise AssertionError("control nickname")
    first = None
    max_ms = 0
    for i in range(count):
        now += 86400
        line = f"/请求 change-{i} 我喜欢" + ("详细回答。" if i % 2 else "简短回答。")
        if first is None:
            first = line
        start = perf_counter()
        result = client.handle(line)
        max_ms = max(max_ms, 1000 * (perf_counter() - start))
        if result["event"] != "learned" or result["events"] != [i + 2]:
            raise AssertionError((i, result))
        if (i + 1) % 12 == 0:
            print(json.dumps({"completed": i + 1, "pages": result["pages"], "bytes": path.stat().st_size}), flush=True)
    original = path.read_bytes()
    fresh = PersonalSession(ServiceStore(path, "another-client"), clock=lambda: now)
    fresh.start()
    current = fresh.store.view()
    if len(current.profile.receipts) != count or len(current.profile.select("style")) != count:
        raise AssertionError("incomplete stream")
    expected = "brief" if count % 2 else "detail"
    if choose_style(current.profile.records, "").action != expected:
        raise AssertionError("current decision")
    if not fresh.handle(first).get("duplicate") or path.read_bytes() != original:
        raise AssertionError("replayed request")
    if fresh.handle("/撤销")["event"] != "undone":
        raise AssertionError("restore")
    restored = fresh.store.view()
    if (choose_style(restored.profile.records, "").action == expected or restored.version == current.version
            or not fresh.handle(line).get("duplicate") or len(restored.profile.receipts) != count):
        raise AssertionError("stale revision or replay")
    if fresh.handle("我的昵称是什么？")["result"]["findings"][0]["value"] != "浅汀":
        raise AssertionError("unrelated field")
    now += 1
    if fresh.handle("/忘记 这项偏好")["event"] != "forgotten":
        raise AssertionError("forget")
    removed = fresh.store.view()
    if (choose_style(removed.profile.records, "").action != "default"
            or any(r.value for r in removed.profile.select("style"))
            or len(removed.profile.receipts) != count):
        raise AssertionError("old choice reappeared")
    return {"changes": count, "receipts": len(current.profile.receipts), "pages": len(current.model.pages),
            "bytes": len(original), "sha256": sha256(original).hexdigest(), "slowest_ms": round(max_ms, 1),
            "restored": True, "replay_blocked": True, "control_preserved": True, "cleared": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=72)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as root:
        print(json.dumps(run(root, args.count)))
