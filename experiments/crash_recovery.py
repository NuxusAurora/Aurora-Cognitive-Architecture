"""Terminate a disposable writer at defined SQLite boundaries and retry through the real memory API."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

import torch

from brain.backbone import FrozenBackbone
from brain.console import configure_output
from brain.consolidation import consolidate
from brain.domain import Question
from brain.runtime import open_brain, parameter_answer


STAGES = ("episode_insert", "factor_insert", "committed_before_reply", "version_insert",
          "pointer_update", "evidence_pointer_update")
INITIAL = "青岚的代号是曲木号。"
CHANGED = "青岚的代号是新杉号。"


def inspect(state):
    def db(name):
        return closing(sqlite3.connect((state / name).resolve().as_uri() + "?mode=ro", uri=True))
    with db("episodes.sqlite3") as e, db("cortex.sqlite3") as c:
        for conn in (e, c):
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or conn.execute("PRAGMA foreign_key_check").fetchone():
                raise AssertionError("SQLite failed an integrity check")
        n = e.execute("SELECT count(*) FROM episodes").fetchone()[0]
        f = e.execute("SELECT count(*) FROM synapses").fetchone()[0]
        if n != f:
            raise AssertionError("A committed episode is missing its fast connection")
        ver, generation, identity = c.execute("SELECT active,generation,identity FROM pointer").fetchone()
        digest = c.execute("SELECT digest FROM versions WHERE id=?", (ver,)).fetchone()[0]
        return {"episodes": n, "receipts": e.execute("SELECT count(*) FROM write_receipts").fetchone()[0],
                "active": ver, "generation": generation, "identity": identity, "digest": digest,
                "versions": c.execute("SELECT count(*) FROM versions").fetchone()[0]}


def mark_and_block(marker):
    marker.write_text("inside the selected write boundary", encoding="utf-8")
    while True:
        time.sleep(3)


def child(encoder, state, stage, marker):
    with open_brain(state, encoder) as (fast, store):
        if stage in ("episode_insert", "factor_insert"):
            db, table = fast.ledger.db, "episodes" if stage == "episode_insert" else "synapses"
            statement = f"AFTER INSERT ON {table}"
        elif stage in ("version_insert", "pointer_update", "evidence_pointer_update"):
            db = store.db
            statement = "AFTER INSERT ON versions" if stage == "version_insert" else "AFTER UPDATE OF active ON pointer"
        else:
            db, statement = None, None
        if db is not None:
            db.create_function("aca_block", 0, lambda: mark_and_block(marker))
            db.execute(f"CREATE TEMP TRIGGER crash_point {statement} BEGIN SELECT aca_block(); END")
        if stage in STAGES[:3]:
            fast.remember(CHANGED, source="writer", request_id="stable-request")
        else:
            consolidate(encoder, fast.ledger, store)
        if stage == "committed_before_reply":
            mark_and_block(marker)
        raise AssertionError(f"Writer did not reach {stage}")


def terminate_at(args, state, stage, marker):
    command = [sys.executable, "-B", "-m", "experiments.crash_recovery", "--device", args.device,
               "--model-dir", str(args.model_dir.resolve()), "--child", stage, "--state", str(state), "--marker", str(marker)]
    with (state.parent / f"{stage}.log").open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parents[1],
                                env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"},
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 100
            while not marker.exists():
                if proc.poll() is not None:
                    log.flush()
                    raise RuntimeError((state.parent / f"{stage}.log").read_text("utf-8", errors="replace")[-1400:])
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Writer failed to reach {stage}")
                time.sleep(0.1)
            visible = inspect(state)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=15)
    return visible


def run(args, root, encoder):
    base = root / "seed"
    with open_brain(base, encoder) as (fast, store):
        fast.remember(INITIAL, source="seed", request_id="initial")
        initial = consolidate(encoder, fast.ledger, store, recipe="typed_binding", update_mode="local")
        if initial["status"] != "promoted":
            raise AssertionError(initial)
    reports = []
    for stage in STAGES:
        state = root / stage
        shutil.copytree(base, state)
        if stage in STAGES[3:]:
            with open_brain(state, encoder) as (fast, _):
                fast.remember(INITIAL if stage == "evidence_pointer_update" else CHANGED,
                              source="writer", request_id="stable-request")
        baseline = inspect(state)
        during = terminate_at(args, state, stage, root / f"{stage}.ready")
        recovered = inspect(state)
        if during != recovered:
            raise AssertionError((stage, during, recovered))
        expected = dict(baseline)
        if stage == "committed_before_reply":
            expected.update(episodes=baseline["episodes"]+1, receipts=baseline["receipts"]+1)
        if recovered != expected:
            raise AssertionError((stage, expected, recovered))
        with open_brain(state, encoder) as (fast, store):
            if stage in STAGES[:3]:
                event = fast.remember(CHANGED, source="writer", request_id="stable-request")
                if event != 2 or fast.ledger.watermark() != 2:
                    raise AssertionError("Retry duplicated an acknowledged or unacknowledged event")
            result = consolidate(encoder, fast.ledger, store)
            answer = parameter_answer(encoder, store, "", key=Question("青岚", "代号"))["findings"][0]
            corroboration = stage == "evidence_pointer_update"
            required = "evidence_updated" if corroboration else "promoted"
            if result["status"] != required or answer["value"] != ("曲木号" if corroboration else "新杉号"):
                raise AssertionError((stage, result, answer))
        final = inspect(state)
        supporting = answer.get("support_sources", answer["training_sources"])
        if (final["identity"] != baseline["identity"] or
                (final["episodes"], final["receipts"], final["versions"], final["active"], final["generation"]) != (2, 2, 2, 2, 2)
                or answer["training_sources"] != ([1] if corroboration else [2])
                or supporting != ([1, 2] if corroboration else [2])):
            raise AssertionError((stage, final, answer))
        reports.append({"boundary": stage, "prekill_visible_equals_recovered": True, "integrity": "ok",
                        "retry_status": required, "episodes": final["episodes"], "versions": final["versions"],
                        "source_ids": supporting})
    return {"device": args.device, "terminated_test_writers": len(reports), "boundaries": reports}


if __name__ == "__main__":
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ACA_MODEL_DIR", ".models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--child", choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--state", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--marker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = FrozenBackbone(args.model_dir, args.device)
    if args.child:
        child(encoder, args.state, args.child, args.marker)
    else:
        with tempfile.TemporaryDirectory(dir=args.temp_root, prefix="aca-writer-crash-") as tmp:
            print(json.dumps(run(args, Path(tmp), encoder), ensure_ascii=False, indent=2))
