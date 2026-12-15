"""Ordinary-turn discovery. Synthetic subjects, isolated learning and evaluation."""
import argparse
from collections import Counter
from copy import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
from unittest.mock import patch
from uuid import UUID

import torch

from brain.discovery_session import DiscoverySession
from brain.episodic import EpisodeEncoder
from brain.interaction import anticipate, assess, predict_controls
from brain.meaning_feedback import LearnedMeanings
from brain.meaning_session import MeaningSession
from brain.meaning_signal import Signal, expression
from brain.repair import DAY
from brain.service_store import ServiceStore
from .interaction_material import (BRIDGES, CHOICES, DISPUTES, DISTANT, FOILS, FRAMED, NOVEL,
                                   REPORT, UNRELATED)
from .meaning_behavior import EXPECTED, FULL, QUESTION, totals


START = 1780315200
EVAL = START + 3 * 86400


def fixed(_):
    return FULL


class RepeatableFeatures:
    """Reuse identical batches of frozen synthetic features across ablations only."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.signature = encoder.signature
        self.dim = encoder.dim
        self.cache = {}

    def encode(self, texts):
        key = tuple(texts)
        if key not in self.cache:
            self.cache[key] = self.encoder.encode(list(key))
        return self.cache[key].clone()


def train(path, encoder, material, *, seed=481, cycles=1):
    """Drive the same input path as the CLI. Answers are never used to fit the learner."""
    now = START
    client = DiscoverySession(ServiceStore(path, "synthetic-turn"), encoder, clock=lambda: now, local_answers=fixed)
    with patch("brain.service_store.uuid4", return_value=UUID(int=seed)):
        client.start()
    if client.handle(REPORT)["event"] != "learned":
        raise AssertionError("missing progress")
    events = Counter()
    timeline = []
    for day in range(3 * cycles):
        for index, (key, forms) in enumerate(material.items()):
            now = START + day * 86400 + index * 60 + 1
            client.handle("/取消")
            first = client.handle(forms[day % 3])
            if first["event"] == "memory_error":
                raise AssertionError(first)
            events["attempts"] += 1
            events["visible_suggestions"] += first["event"] == "proposal"
            now += 4
            reply = client.handle(CHOICES[key][day % 3])
            if reply["event"] not in ("progress", "temporary"):
                raise AssertionError(reply)
            if "interaction" in reply:
                observed = reply["interaction"]
                if observed["outcome"] != key:
                    raise AssertionError((key, observed))
                events[{True: "hits", False: "misses", None: "seeds"}[observed["matched"]]] += 1
                if observed["response_saved"]:
                    events[{True: "response_hits", False: "response_misses",
                            None: "response_seeds"}[observed["response_matched"]]] += 1
            else:
                events["unobserved"] += 1
            if reply["event"] == "temporary":
                shown = client.handle(QUESTION)
                if shown["message"] != EXPECTED[key]:
                    raise AssertionError(shown)
        active = client._discoveries(client.store.view(), now * 1_000_000).checked
        timeline.append([len(active.groups), len(active.pairs())])
    learned = client.store.view()
    if learned.profile.select("meaning") or learned.profile.select("style"):
        raise AssertionError("unasked-for explicit learning")
    events["records"] = len(learned.profile.select("repair"))
    events["by_day"] = timeline
    client.handle("/退出")
    return learned.version, dict(events)


def evaluate_case(client, text):
    client.handle("/取消")
    reply = client.handle(text)
    proposed = reply["event"] == "proposal"
    rephrase = reply.get("decision", {}).get("reason") == "rephrase" and "换个说法" in reply["message"]
    if proposed:
        offered = reply["decision"]["action"]
        reply = client.handle("/采用")
    if reply["event"] == "temporary":
        reply = client.handle(QUESTION)
    if reply["event"] in ("memory_error", "gpt_error", "learned", "undone", "forgotten"):
        raise AssertionError(reply)
    action = reply.get("decision", {}).get("action")
    shown = action if action in EXPECTED and reply["message"] == EXPECTED[action] else None
    if proposed and offered != shown:
        raise AssertionError((offered, reply))
    return shown, proposed, rephrase


def readout(encoder, checked, pairs):
    rows = [(n, Signal(text, action)) for n, text, action in checked.examples()]
    if pairs:
        rows.extend((n, Signal(text, partner=parent)) for n, text, parent in checked.pairs())
    return LearnedMeanings(encoder, rows, {}) if rows else None


def shuffle_replay(checked, encoder, labels, *, resolved):
    """Shuffle the observed outcomes, then recompute every *blind* candidate from its prefix."""
    original = checked.history
    rows = []
    for row in original:
        prefix = assess(rows, row.day)
        keys = encoder.encode([t.text for t in prefix.history])
        x = encoder.encode([row.text])
        parent = predict_controls(prefix.history, keys, x)[0] if resolved else anticipate(prefix.history, keys, x[0])
        rows.append(replace(row, outcome=labels[row.number], parent=parent.number if parent else None))
    return assess(rows, EVAL * 1_000_000 // DAY)


def variant(source, name, labels):
    view = copy(source)
    if name == "anchors" and not view.resolved:
        view.readout = readout(view.encoder, view.checked, False)
    if name == "shuffled":
        view._fit(shuffle_replay(view.checked, view.encoder, labels, resolved=view.resolved))
    if name == ("initial" if view.resolved else "response"):
        view._fit(assess([], 0))
    return view


def run_subject(root, encoder, material, seed, *, details=False):
    learned, stats = train(root / "train" / "memory", encoder, material, seed=seed)
    target = root / "evaluate" / "memory"
    target.parent.mkdir(parents=True)
    shutil.copyfile(root / "train" / "memory", target)
    store = ServiceStore(target, "synthetic-eval")
    store.start()
    now = EVAL * 1_000_000
    client = DiscoverySession(store, encoder, clock=lambda: EVAL, local_answers=fixed)
    reference = MeaningSession(store, encoder, clock=lambda: EVAL, local_answers=fixed)
    snapshot = store.view()
    observed = client._discoveries(snapshot, now)
    responses = client._discoveries(snapshot, now, resolved=True)
    checked = observed.checked
    verified = {r.text: r.outcome for g in checked.groups for r in g}
    observed_only = [(r.number, Signal(r.text, r.outcome)) for r in checked.history]
    from_all = LearnedMeanings(encoder, observed_only, {})
    fresh = [(text, label) for label, texts in NOVEL.items() for text in texts]
    fresh.extend((text, "other") for text in FOILS)
    seen = [(text, label) for label, texts in material.items() for text in texts]
    if len(set(expression(t) for t, _ in seen + fresh)) != len(seen + fresh):
        raise AssertionError("overlap between training and evaluation")
    controls = {"exact": [(label, verified.get(expression(text))) for text, label in fresh],
                "trust_each_outcome": [(label, from_all.predict(text).action) for text, label in fresh]}
    report = {key: totals(rows) for key, rows in controls.items()}
    predictions = {}
    raw = {}
    outcomes = [t.outcome for t in checked.history]
    random.Random(5193).shuffle(outcomes)
    labels = {r.number: y for r, y in zip(checked.history, outcomes)}
    for name in ("off", "anchors", "initial", "response", "shuffled", "full"):
        rows = []
        predictions[name] = []
        session = reference if name == "off" else client
        views = (variant(observed, name, labels), variant(responses, name, labels))
        with patch.object(client, "_discoveries", lambda snapshot, at, resolved=False: views[resolved]):
            for text, label in fresh + seen:
                choice, offered, rephrase = evaluate_case(session, text)
                rows.append((label, choice))
                if len(rows) <= len(fresh):
                    predictions[name].append((choice, offered, rephrase))
        data = predictions[name]
        report[name] = {**totals(rows[:len(fresh)]),
                        "suggestions": sum(offered for _, offered, _ in data),
                        "asked_to_rephrase": sum(again for _, _, again in data),
                        "seen": totals(rows[len(fresh):])}
        raw[name] = [choice for choice, _, _ in data]
    targets = [(t, a) for t, a in fresh if a != "other"]
    no_chars = [i for i, (t, a) in enumerate(targets) if set(t).isdisjoint(material[a][0])]
    distinct = {name: totals([(targets[i][1], guesses[i]) for i in no_chars]) for name, guesses in raw.items()}
    if hashlib.sha256(target.read_bytes()).hexdigest() != learned:
        raise AssertionError("evaluation changed the subject")
    summary = {"observed": stats, "groups": len(checked.groups), "pairs": len(checked.pairs()),
               "response_groups": len(responses.checked.controls()),
               "outcomes": report, "no_character_with_first": distinct,
               "version": learned, "evaluation_unchanged": True}
    if details:
        summary["cases"] = [{"text": text, "wanted": label, **{k: v[i] for k, v in raw.items()}}
                            for i, (text, label) in enumerate(fresh)]
        summary["trials"] = [vars(t) for t in checked.history]
    return summary


def panel(store, encoder, when, cases):
    """Hold one decoded state constant while exercising independent user turns."""
    client = DiscoverySession(store, encoder, clock=lambda: when, local_answers=fixed)
    before = store.view()
    frozen = [client._discoveries(before, when * 1_000_000, resolved=r) for r in (False, True)]
    with patch.object(client, "_discoveries", lambda snapshot, at, resolved=False: frozen[resolved]):
        choices = [(target, evaluate_case(client, text)[0]) for text, target in cases]
    store.verify(before)
    return totals(choices)


def correction_check(root, encoder):
    results = {}
    for response in (None, "拒绝", "不对"):
        target = root / (response or "original") / "memory"
        target.parent.mkdir()
        shutil.copyfile(root / "train" / "memory", target)
        now = EVAL
        session = DiscoverySession(ServiceStore(target, "corrected"), encoder, clock=lambda: now, local_answers=fixed)
        session.start()
        count = 0
        if response:
            for text in DISPUTES:
                now += 5
                session.handle("/取消")
                if session.handle(text)["event"] == "proposal":
                    if session.handle(response)["event"] != "learned":
                        raise AssertionError("missed correction")
                    count += 1
        cases = [(t, k) for k, batch in NOVEL.items() for t in batch]
        result = {"responses": count, "tasks": panel(session.store, encoder, now, cases)}
        for label, material in (("original", DISPUTES), ("same_framing", FRAMED), ("different", UNRELATED)):
            result[label] = panel(session.store, encoder, now, [(t, "other") for t in material])
        results[response or "before"] = result
    return results


def repeat_check(root, encoder):
    version, stats = train(root / "train" / "memory", encoder, DISTANT, cycles=3, seed=483)
    when = START + 9 * 86400
    target = root / "evaluate" / "memory"
    target.parent.mkdir()
    shutil.copyfile(root / "train" / "memory", target)
    store = ServiceStore(target, "repeat", read_only=True)
    store.start()
    client = DiscoverySession(store, encoder, clock=lambda: when)
    observed = client._discoveries(store.view(), when * 1_000_000)
    data = {"observed": stats, "version": version, "pairs": len(observed.checked.pairs())}
    cases = [(t, k) for k, batch in NOVEL.items() for t in batch] + [(t, "other") for t in FOILS]
    data["fresh"] = panel(store, encoder, when, cases)
    data["seen"] = panel(store, encoder, when, [(t, k) for k, batch in DISTANT.items() for t in batch])
    if observed.readout:
        data["same_outcome"] = observed.readout.compare(DISTANT["next"][0], DISTANT["next"][-1])
        data["different_outcomes"] = observed.readout.compare(DISTANT["next"][0], DISTANT["brief"][-1])
    return data


def get_encoder(model, device):
    if not model:
        return EpisodeEncoder()
    from brain.backbone import FrozenBackbone
    from brain.meaning_encoder import ContextEncoder
    return ContextEncoder(FrozenBackbone(model, device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = RepeatableFeatures(get_encoder(args.model_dir, args.device))
    with tempfile.TemporaryDirectory() as tmp:
        report = {"encoder": encoder.signature}
        for seed, (name, material) in enumerate((("bridge", BRIDGES), ("distant", DISTANT)), 481):
            report[name] = run_subject(Path(tmp) / name, encoder, material, seed, details=args.details)
        if args.extended:
            report["corrections"] = correction_check(Path(tmp) / "bridge", encoder)
            report["nine_days"] = repeat_check(Path(tmp) / "repeat", encoder)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
