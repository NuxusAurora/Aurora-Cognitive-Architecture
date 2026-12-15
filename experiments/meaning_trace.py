"""Trace two actual decisions and intervene only on a detached synthetic learner."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
from uuid import UUID

import torch

from brain.episodic import EpisodeEncoder
from brain.explanation import _Capture, _decompose, _forward, _pages, _slot
from brain.meaning_session import MeaningSession
from brain.neural_trace import mask_columns, select_units
from brain.preferences import DECISIONS
from brain.service_store import ServiceStore
from .meaning_behavior import CORE, EXPECTED, FULL, QUESTION


TARGET = "再看补漏指南吧"
WEAK = "指南随想"
CONTROL = "电报模式"
REVISION = "/反馈 下一步 开工指针"


def teach(path):
    ticks = iter(range(1780315200, 1780315240))
    session = MeaningSession(ServiceStore(path, "teaching"), EpisodeEncoder(), clock=lambda: next(ticks))
    with patch("brain.service_store.uuid4", return_value=UUID(int=451)):
        session.start()
    for text in ("我喜欢苹果。", "我们只测了登录，重启还没测。", "/反馈 简短 电报模式",
                 "/理解 开工指针", "/同义 补漏指南", "/反馈 进度 开工指针"):
        action = session.handle(text)
        if action["event"] != ("uncertain" if text.startswith("/理解") else "learned"):
            raise AssertionError(action)

    def read():
        if session.handle("/理解 " + TARGET)["event"] != "proposal":
            raise AssertionError("missing candidate")
        return session.handle("/采用")["message"]

    prior = read()
    if session.handle(REVISION)["event"] != "learned":
        raise AssertionError("revision")
    current = read()
    sources = session.handle("/依据 " + REVISION)["sources"]
    rows = {r["id"]: r for r in sources["facts"]}
    verified = set(rows) == {2, 4, 6} and rows[6]["input_matches"] and rows[6]["replaces"] == [5]
    if (prior, current, verified) != (EXPECTED["status"], EXPECTED["next"], True):
        raise AssertionError((prior, current, rows))
    return {"before": prior, "after": current, "verified": verified, "sources": sources}


def decide(session, text):
    initial = session.handle("/理解 " + text)
    result = session.handle("/采用") if initial["event"] == "proposal" else initial
    return initial, result["message"]


def trace(session, learner, model, text):
    capture = _Capture()
    choice = {}
    original = learner.predict

    def explain(raw):
        return original(raw, trace=choice)

    # Instrument the actual prediction; leave version and digest checks enabled.
    with patch.object(learner, "predict", side_effect=explain):
        initial = capture.run(model, text, reader=lambda _, q: session.handle("/理解 " + q))
    meaning = initial["decision"]["meaning"]
    sequence = next(i for i, seq in enumerate(capture.sequences) if seq["key"] == DECISIONS)
    focus = _decompose(model, _slot(capture.sequences, sequence, None, {"findings": []}))
    repeated, answer = decide(session, text)
    if (repeated != initial or choice["margin"] != meaning["margin"]
            or any(f["error"] > f["tolerance"] for f in (choice, focus))):
        raise AssertionError("instrumentation changed a decision")
    return {"query": text, "event": initial["event"], "answer": answer, "meaning": meaning,
            "content": focus, "choice": choice, "classes": learner.actions}


def intervention(output, units, measure):
    before, changed, restored = mask_columns(output, units, measure)
    return {"units": units, "before": before, "changed": changed, "restored": restored}


@torch.inference_mode()
def inspect(store):
    model, version = store.snapshot()
    session = MeaningSession(store, EpisodeEncoder(), local_answers=lambda _: FULL)
    with patch.object(store, "snapshot", return_value=(model, version)):
        learner = session._learner(store.view())
        accepted = trace(session, learner, model, TARGET)
        detached = session.handle("/依据")["sources"]["history"]
        rejected = trace(session, learner, model, WEAK)
        if (accepted["answer"] != EXPECTED["next"] or rejected["event"] != "uncertain"
                or detached != "unavailable"):
            raise AssertionError("detached choice or provenance")
        choice = accepted["choice"]

        def measure_action():
            initial, message = decide(session, TARGET)
            scores = initial["decision"]["meaning"]["scores"]
            a, b = (scores[learner.actions[choice[key]]] for key in ("first", "second"))
            session.handle("/理解 " + CONTROL)
            control = session.handle(QUESTION)
            return {"fixed_margin": a - b, "event": initial["event"], "answer": message,
                    "control": control["message"]}

        interventions = {name: intervention(learner.head.output, [learner.events.index(event)], measure_action)
                         for name, event in (("pair", 4), ("label", 6), ("unrelated", 3))}
        focus = accepted["content"]
        page = _pages(model)[focus["page"]]

        def measure_content():
            _, logits, _ = _forward(model, focus)
            a, b = (float(logits[focus[key]]) for key in ("first", "second"))
            # Reopen the layer so a cached readout cannot stand in for decoded evidence.
            reader = MeaningSession(store, EpisodeEncoder())
            initial, message = decide(reader, TARGET)
            return {"fixed_margin": a - b, "event": initial["event"], "answer": message,
                    "control": model.answer("我喜欢什么？")["findings"]}

        units = select_units(focus, None, len(page.offset))
        interventions["content"] = intervention(page.output, units, measure_content)
        if (interventions["pair"]["changed"]["event"] != "uncertain"
                or interventions["pair"]["changed"]["control"] != CORE
                or interventions["label"]["changed"]["answer"] != EXPECTED["next"]
                or interventions["content"]["changed"]["event"] != "memory_error"):
            raise AssertionError(interventions)
    return {"sha256": version, "accepted": accepted, "rejected": rejected, "detached": detached,
            "interventions": interventions}


def run(root):
    train = root / "train" / "memory"
    evaluation = root / "eval" / "memory"
    revision = teach(train)
    original = train.read_bytes()
    evaluation.parent.mkdir()
    shutil.copyfile(train, evaluation)
    store = ServiceStore(evaluation, "detached", read_only=True)
    store.start()
    report = inspect(store)
    if (store.history.exists() or any(file.read_bytes() != original for file in (train, evaluation))
            or hashlib.sha256(original).hexdigest() != report["sha256"]):
        raise AssertionError("intervention changed the learner on disk")
    return {"revision": revision, "bytes": len(original), **report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include every hidden unit and readout weight")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        report = run(Path(directory))
    if not args.details:
        for case in ("accepted", "rejected"):
            for stage in ("content", "choice"):
                section = report[case][stage]
                section["units"] = len(section.pop("neurons"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
