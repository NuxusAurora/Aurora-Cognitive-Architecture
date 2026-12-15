"""Real-clock soak: a local worker, short-lived clients, corrections, decay and process restart."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time


def pointer(state):
    with closing(sqlite3.connect((state / "cortex.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        identity, active = db.execute("SELECT identity,active FROM pointer").fetchone()
        if active is None:
            return identity, None, set(), None
        meta, digest = db.execute("SELECT metadata,digest FROM versions WHERE id=? AND accepted=1", (active,)).fetchone()
        ids = {i for group in json.loads(meta)["lineage"].values() for i in group}
        return identity, active, ids, digest


def run(args, state):
    began = time.monotonic()
    began_wall = time.time()
    command = [sys.executable, "-B", "main.py", "--state", str(state), "--model-dir", str(args.model_dir.resolve()),
               "--device", args.device]
    options = dict(cwd=Path(__file__).resolve().parents[1],
                   env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"},
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    clients = 0
    def client(*args):
        nonlocal clients
        item = subprocess.run([*command, *map(str, args)], capture_output=True, encoding="utf-8", **options)
        clients += 1
        if item.returncode:
            raise RuntimeError(f"Client {args[0]} exited {item.returncode}: {item.stderr.strip()} {item.stdout[-600:]}")
        return json.loads(item.stdout)

    logs = []
    worker = None
    worker_count = 0
    def start_worker(output):
        nonlocal worker, worker_count
        worker = subprocess.Popen([*command, "worker", "--mode", "rest", "--interval", str(args.interval)],
                                  stdout=output, stderr=subprocess.STDOUT, **options)
        worker_count += 1

    def stop_worker():
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(20)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(10)

    def alive():
        if worker is not None and worker.poll() is not None:
            raise RuntimeError(f"Background worker exited unexpectedly ({worker.returncode})")

    def wait_for_source(event):
        deadline = time.monotonic() + 100 + 2 * args.interval
        while time.monotonic() < deadline:
            alive()
            value = pointer(state)
            if event in value[2]:
                return value
            time.sleep(2)
        raise AssertionError(f"Worker did not promote episode {event}; active={pointer(state)}")

    def record(phase, detail):
        revision = pointer(state)
        entry = {"phase": phase, "elapsed_seconds": round(time.monotonic() - began, 2),
                 "active": revision[1], "trusted_ids": sorted(revision[2]), **detail}
        logs.append(entry)
        if args.progress:
            with args.progress.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def at(phase):
        due = began + args.minutes * 60 * phase / 7
        while time.monotonic() < due:
            alive()
            time.sleep(min(3., max(0., due - time.monotonic())))

    first = client("remember", "我喜欢星际争霸。", "--source", "soak/首次")["id"]
    client("fast-readout", "competitive8")
    client("consolidate", "--recipe", "typed_binding")
    subject_id = pointer(state)[0]
    initial = client("ask", "我喜欢什么游戏？")
    assert initial["identity"] == subject_id and initial["findings"][0]["sources"] == [first]
    record(0, {"new_client_answer": initial["findings"][0]["value"]})
    with (state.parent / "worker.log").open("wb") as output:
        try:
            start_worker(output)
            at(1)
            member = client("remember", "星际争霸属于即时战略游戏。", "--source", "soak/分类")["id"]
            inference = client("ask", "我可能喜欢什么类型的游戏？")
            assert any(f.get("rule") == "preference_and_membership" and f["sources"] == [first, member]
                       for f in inference["findings"])
            wait_for_source(member)
            record(1, {"two_hop_sources": [first, member]})
            at(2)
            code = client("remember", "塔岬的代号是绯砚六号。", "--source", "soak/代号")["id"]
            wait_for_source(code)
            learned = client("semantic", "塔岬的代号是什么？")
            assert learned["findings"][0]["value"] == "绯砚六号"
            record(2, {"learned_in_background": code})
            at(3)
            changed = client("remember", "我不喜欢星际争霸。", "--source", "soak/修订")["id"]
            external = client("remember", "我喜欢星际争霸。", "--origin", "external", "--source", "soak/外部")["id"]
            current = client("ask", "我还喜欢星际争霸吗？")["findings"][0]
            assert not current["positive"] and current["supersedes"] == [first] and current["unverified_conflicts"] == [external]
            checked = wait_for_source(changed)
            assert external not in checked[2] and first not in checked[2]
            record(3, {"current_source": changed, "external_excluded": external})
            at(4)
            ready = pointer(state)
            stop_worker()
            start_worker(output)
            cold = client("semantic", "我喜欢什么游戏？")
            assert pointer(state) == ready and cold["identity"] == subject_id and cold["findings"][0]["positive"] is False
            record(4, {"restarted_same_digest": ready[3]})
            at(5)
            earlier = datetime.fromtimestamp(began_wall - 120, tz=timezone.utc).isoformat()
            late = client("remember", "塔岬的代号是早霜号。", "--at", earlier, "--source", "soak/迟到")["id"]
            current = client("ask", "塔岬的代号是什么？")["findings"][0]
            assert current["value"] == "绯砚六号" and late in current["supersedes"]
            record(5, {"late_arrival": late, "current_source": code})
            at(6)
            client("weaken", code, "--factor", 0)
            fallback = client("ask", "按登记字段回答。", "--key", "塔岬", "代号")
            assert fallback["route"] == "cortex" and fallback["findings"][0]["training_sources"] == [code]
            record(6, {"explicit_key_fallback": fallback["findings"][0]["value"]})
            at(7)
            newest = client("remember", "塔岬的代号是蕨灰七号。", "--source", "soak/新代号")["id"]
            wait_for_source(newest)
            final = client("semantic", "读取已选字段。", "--key", "塔岬", "代号")
            history = client("history")
            assert final["identity"] == subject_id and final["findings"][0]["value"] == "蕨灰七号"
            assert final["findings"][0]["training_sources"] == [newest] and len(history) == 7
            record(7, {"latest_value": final["findings"][0]["value"], "preserved_episodes": len(history)})
        finally:
            stop_worker()
    return {"requested_minutes": args.minutes, "elapsed_seconds": round(time.monotonic() - began, 2),
            "device": args.device, "process_starts": {"clients": clients, "workers": worker_count},
            "identity": subject_id, "phases": logs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--minutes", type=float, default=45)
    parser.add_argument("--interval", type=float, default=12)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    if args.minutes <= 0 or args.interval <= 0:
        parser.error("minutes and interval must be positive")
    with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-soak-") as folder:
        print(json.dumps(run(args, Path(folder) / "identity"), ensure_ascii=False, indent=2))
