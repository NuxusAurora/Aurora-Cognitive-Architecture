"""Trace successful, abstained and corrected decisions on a detached ordinary-turn copy."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
from uuid import UUID

import torch

from brain.discovery_session import DiscoverySession
from brain.episodic import EpisodeEncoder
from brain.explanation import _Capture, _decompose, _forward, _pages, _slot
from brain.neural_trace import select_units
from brain.preferences import DECISIONS
from brain.repair import Repair
from brain.service_store import ServiceStore
from .interaction_behavior import EVAL, START
from .interaction_material import BRIDGES, CHOICES, REPORT
from .meaning_behavior import EXPECTED
from .meaning_trace import intervention


INITIAL = "给条明路吧"
RESPONSE = "接下做什么呀"
ABSTAIN = "路边开花"
CONTROL = "/进度"


def teach(path):
    now = START
    session = DiscoverySession(ServiceStore(path, "ordinary-choices"), EpisodeEncoder(), clock=lambda: now)
    with patch("brain.service_store.uuid4", return_value=UUID(int=491)):
        session.start()
    if session.handle(REPORT)["event"] != "learned":
        raise AssertionError("missing progress")
    for day in range(3):
        for index, key in enumerate(("next", "brief")):
            now = START + day * 86400 + index * 12 + 1
            session.handle("/取消")
            if session.handle(BRIDGES[key][day])["event"] != "uncertain":
                raise AssertionError("visible prediction during observation")
            now += 3
            result = session.handle(CHOICES[key][0])
            if result["interaction"]["matched"] != (True if day else None):
                raise AssertionError("unverified blind prediction")
    now = EVAL
    history = session.store.view().profile
    sources = session.store.sources(session.store.view(), [2, 4, 6], verify_input=CHOICES["next"][0])
    repairs = [Repair.read(history.identity, r) for r in history.select("repair") if r.number in (2, 4, 6)]
    if not (len(sources["facts"]) == 3 and all(row["input_matches"] for row in sources["facts"])
            and [r.parent for r in repairs] == [None, 2, 4] and not history.select("meaning")):
        raise AssertionError("missing user provenance")
    if session.handle("给条明路是书名")["event"] != "proposal":
        raise AssertionError("missing falsifiable example")
    correction = session.handle("不对")
    if correction["event"] != "learned" or "objection" not in session.handle("惜字如金是书名")["decision"]:
        raise AssertionError("missing explicit counterexample")
    after = session.handle("/依据 不对")["sources"]
    if not any(r["id"] == correction["events"][0] and r["input_matches"] for r in after["facts"]):
        raise AssertionError("unverified corrective turn")
    if session.handle("/撤销")["event"] != "undone" or session.handle("惜字如金是书名")["event"] != "proposal":
        raise AssertionError("missing reversal")
    return {"support": sources, "correction": after, "verified": True}


def decide(session, text):
    initial = session.handle(text)
    reply = session.handle("/采用") if initial["event"] == "proposal" else initial
    return initial, reply["message"]


def trace(session, model, heads, text):
    capture = _Capture()
    outputs = {}

    def wrap(predict, destination):
        def wrapped(raw, *, trace=None):
            return predict(raw, trace=destination)
        return wrapped

    with ExitStack() as patches:
        for name, learner in heads.items():
            outputs[name] = {}
            patches.enter_context(patch.object(learner, "predict", wrap(learner.predict, outputs[name])))
        first = capture.run(model, text, reader=lambda _, query: session.handle(query))
    # The all-choice check runs only when the initial readout proposed a candidate.
    outputs = {name: details for name, details in outputs.items() if details}
    sequence = next(i for i, seq in enumerate(capture.sequences) if seq["key"] == DECISIONS)
    outputs["content"] = _decompose(model, _slot(capture.sequences, sequence, None, {"findings": []}))
    again, displayed = decide(session, text)
    if (again != first or any(stage["error"] > stage["tolerance"] for stage in outputs.values())):
        raise AssertionError("trace changed the answer or failed to reconstruct a margin")
    decision = first["decision"]
    return {"query": text, "event": first["event"], "display": displayed, "evidence": decision["evidence"],
            "basis": decision.get("discovery", {}).get("basis"), **outputs}


@torch.inference_mode()
def inspect(store):
    model, version = store.snapshot()
    with patch.object(store, "snapshot", return_value=(model, version)):
        session = DiscoverySession(store, EpisodeEncoder(), clock=lambda: EVAL)
        heads = {name: session._discoveries(store.view(), EVAL * 1_000_000, resolved=resolved).readout
                 for name, resolved in (("initial", False), ("response", True))}
        heads["competition"] = session._discoveries(store.view(), EVAL * 1_000_000).competition
        result = {name: trace(session, model, heads, text)
                  for name, text in (("initial", INITIAL), ("response", RESPONSE), ("abstain", ABSTAIN))}
        decide(session, INITIAL)
        result["history"] = session.handle("/依据")["sources"]["history"]
        if (any(result[key]["display"] != EXPECTED["next"] for key in ("initial", "response"))
                or result["abstain"]["event"] != "uncertain" or result["history"] != "unavailable"):
            raise AssertionError("detached decisions changed")

        def measure(key):
            learner = heads[key]
            example = result["initial" if key == "competition" else key]
            focus = example[key]
            query = session.encoder.encode([example["query"]])
            values = learner.head.scores(query)[0]
            first, displayed = decide(session, example["query"])
            return {"margin": float(values[focus["first"]] - values[focus["second"]]),
                    "event": first["event"], "answer": displayed, "control": session.handle(CONTROL)["message"]}

        effects = {}
        for name, key, events in (("link", "initial", [6]), ("response", "response", [2, 4, 6]),
                                  ("competition", "competition", [2, 4, 6]),
                                  ("unrelated", "initial", [3])):
            learner = heads[key]
            columns = [learner.events.index(n) for n in events]
            effects[name] = intervention(learner.head.output, columns, lambda: measure(key))
        focus = result["initial"]["content"]
        page = _pages(model)[focus["page"]]

        def measure_read():
            _, logits, _ = _forward(model, focus)
            reader = DiscoverySession(store, EpisodeEncoder(), clock=lambda: EVAL)
            initial, answer = decide(reader, INITIAL)
            return {"margin": float(logits[focus["first"]] - logits[focus["second"]]),
                    "event": initial["event"], "answer": answer, "control": reader.handle(CONTROL)["message"]}

        effects["content"] = intervention(page.output, select_units(focus, None, len(page.offset)), measure_read)
        result["interventions"] = effects
        result["classes"] = heads["initial"].actions
        result["competition_classes"] = heads["competition"].actions
    return result


def run(root):
    training = root / "train" / "memory"
    portable = root / "eval" / "memory"
    history = teach(training)
    original = training.read_bytes()
    portable.parent.mkdir()
    shutil.copyfile(training, portable)
    store = ServiceStore(portable, "detached", read_only=True)
    store.start()
    result = inspect(store)
    if store.history.exists() or any(path.read_bytes() != original for path in (portable, training)):
        raise AssertionError("intervention reached the disk")
    return {"sha256": hashlib.sha256(original).hexdigest(), "unchanged": True, **history, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        report = run(Path(folder))
    if not args.details:
        for case in ("initial", "response", "abstain"):
            for layer in ("initial", "response", "content", "competition"):
                if layer not in report[case]:
                    continue
                item = report[case][layer]
                item["units"] = len(item.pop("neurons"))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
