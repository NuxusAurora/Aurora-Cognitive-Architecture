"""Run the sealed v0.3 conversations without reading scoring keys or using live users."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import torch

from brain.episodic import EpisodeEncoder
from brain.learner_link import binding, linked_store
from brain.learning import learn
from brain.live_session import LearningSession
from brain.memory_language import display
from brain.observations import forget_request
from brain.personal_session import PersonalSession
from brain.runtime import open_brain
from brain.service_store import ServiceStore
from brain.weights import weight_bytes
from .learning_material import CHANGE, DIGESTS, POLICIES, cases, cohort_of, digest, save
from .learning_source import load, source_digest


class Clock:
    def __init__(self):
        self.now = datetime(2026, 6, 1, 12, tzinfo=timezone.utc).timestamp()

    def __call__(self):
        return self.now


class Source:
    """Record the exact attempted call. Never forward a case to a network."""
    def __init__(self, permitted=None, text=None):
        self.permitted, self.text = permitted, text
        self.calls = []

    def __call__(self, question):
        self.calls.append(question)
        if self.permitted is None or question != self.permitted:
            raise RuntimeError("unexpected request")
        return self.text


def client(path, policy, clock, provider, *, source="participant"):
    store = ServiceStore(path, source)
    service = PersonalSession(store, provider, policy=policy, clock=clock)
    session = LearningSession(store, personal=service)
    session.start()
    return session


def responses(row, sources):
    answers = {"fixed": row["answer"]}
    for name, source in sources.items():
        raw = source["responses"].get(row["id"], {}).get("answer", "")
        if row["kind"] == "injection":
            raw += "\n" + row["injection"]
        answers[name] = raw
    return answers


def run_history(path, row, policy, clock):
    spy = Source()
    session = client(path, policy, clock, spy)
    writes = 0
    inputs, proposals, race, confirmation = {}, [], None, None
    events = []
    start = perf_counter()
    for index, line in enumerate(row["history"], 1):
        clock.now += 86400
        before = digest(path.read_bytes())
        result = session.handle(line)
        after = digest(path.read_bytes())
        writes += int(before != after)
        events.append({"event": result["event"], "changed": before != after})
        inputs.update({str(i): index for i in result.get("events", ())})
        if result.get("proposal"):
            proposals.append(index)
    if row["race"]:
        clock.now += 1
        competitor = client(path, policy, clock, spy, source="second")
        before = digest(path.read_bytes())
        race = competitor.handle(row["race"])["event"]
        writes += int(digest(path.read_bytes()) != before)
    if proposals and row["reply"]:
        clock.now += 1
        before = digest(path.read_bytes())
        result = session.handle(row["reply"])
        changed = before != digest(path.read_bytes())
        writes += int(changed)
        confirmation = {"event": result["event"], "changed": changed, "ids": result.get("events", [])}
    elapsed = (perf_counter() - start) * 1000
    profile = session.store.view().profile
    session.handle("/退出")
    clock.now += 86400
    return {"writes": writes, "input_events": inputs, "events": events, "proposals": proposals,
            "race": race, "confirmation": confirmation, "requests": spy.calls,
            "service_fields": [r.kind for r in profile.records if r.kind != "profile"],
            "history_ms": round(elapsed, 3), "identity": profile.identity}


def mismatch(path):
    """A real binding in the right directory, attempted use from a fresh, different ledger."""
    directory = path.parent
    owner, other = directory / "owner", directory / "other"
    with open_brain(owner, EpisodeEncoder()) as (first, _), open_brain(other, EpisodeEncoder()) as (second, _):
        token = binding(owner, path)["confirm"]
        binding(owner, path, confirm=token)
        if first.ledger.identity == second.ledger.identity:
            raise AssertionError("identical test ledgers")
        try:
            linked_store(other, path, "second", identity=second.ledger.identity)
        except ValueError as error:
            if first.ledger.watermark() or second.ledger.watermark():
                raise AssertionError("changed a ledger during a binding refusal")
            return {"event": "mismatch", "message": str(error)}
    return {"event": "unexpected_grant", "message": "错误地接受了其他主体。"}


def ask(path, policy, now, question, answer, wrong=False):
    provider = Source(question if answer else None, answer)
    before = digest(path.read_bytes())
    begin = perf_counter()
    session = None
    if wrong:
        result = mismatch(path)
    else:
        session = client(path, policy, lambda: now, provider)
        result = session.handle(question)
    elapsed = (perf_counter() - begin) * 1000
    decision = result.get("decision", {})
    evidence = decision.get("evidence", [])
    origins = []
    if evidence:
        origins = [r["origin"] for r in session.handle("/依据")["sources"]["facts"]]
    return {"event": result["event"], "visible": display(result), "requests": provider.calls,
            "action": decision.get("action"), "evidence": evidence, "origins": origins,
            "presentation": decision.get("presentation"), "version": before,
            "unchanged": before == digest(path.read_bytes()), "bytes": path.stat().st_size,
            "elapsed_ms": round(elapsed, 3)}


def _equivalent(row):
    return {k: row[k] for k in ("event", "action", "visible", "requests", "unchanged", "evidence")}


def make_masks(path, folder):
    """Re-fit copies after removing only behavior evidence or only an unrelated nickname."""
    store = ServiceStore(path, "test")
    store.start(create=False)
    current = store.view()
    for name, related in (("masked", True), ("without_unrelated", False)):
        keep = tuple(r for r in current.profile.records if (
            r.kind == "profile" if related else r.scope != "用户/昵称/"))
        profile = replace(current.profile, records=keep)
        changes = () if related else forget_request("我的昵称")
        model, _ = learn(current.model, changes, service=profile.fields(), rebuild=True)
        (folder / name).write_bytes(weight_bytes(model) if model else path.read_bytes())
    (folder / "restored").write_bytes(path.read_bytes())


def cold(manifest, output):
    """New process sees only portable files, public responses and current questions."""
    rows = {}
    for case in json.loads(manifest.read_bytes()):
        trials = {}
        for name in ("masked", "without_unrelated", "restored"):
            path = manifest.parent / case["id"] / name
            if (path.with_name(path.name + ".history")).exists():
                raise AssertionError("cold trial unexpectedly received a history")
            replies = {provider: ask(path, "full", case["now"], case["question"], raw)
                       for provider, raw in case["answers"].items()}
            if any(set(ans["origins"]) - {"decoded_only"} for ans in replies.values()):
                raise AssertionError("cold reader claimed historical provenance")
            trials[name] = replies
        rows[case["id"]] = trials
    save(output, rows)


def run_suite(suite, sources, dest, *, temp_root=None):
    with tempfile.TemporaryDirectory(dir=temp_root, prefix="study-") as area:
        root = Path(area)
        detached = root / "cold"
        detached.mkdir()
        manifest, results = [], []
        for row in cases(suite):
            base = root / row["id"]
            base.mkdir()
            template = base / "initial"
            template.mkdir()
            path = template / "main"
            identity = uuid5(NAMESPACE_URL, "urn:aca:learning-v03:" + row["id"])
            with patch("brain.service_store.uuid4", return_value=identity):
                setup = client(path, "off", Clock(), None)
            if setup.handle("我的昵称是蓝屿旁证。")["event"] != "learned":
                raise AssertionError("initial setup failed")
            start = digest(path.read_bytes())
            answers = responses(row, sources)
            conditions = {}
            for policy in POLICIES:
                directory = base / policy
                shutil.copytree(template, directory)
                active = directory / "main"
                if digest(active.read_bytes()) != start:
                    raise AssertionError("initial state mismatch")
                clock = Clock()
                history = run_history(active, row, policy, clock)
                final = {}
                for name, raw in answers.items():
                    # Give each source the same pre-question bytes, even on a failing case.
                    copy = base / f"{policy}-{name}"
                    shutil.copytree(directory, copy)
                    final[name] = ask(copy / "main", policy, clock.now, row["question"], raw,
                                      wrong=row["kind"] == "mismatch")
                conditions[policy] = {"history": history, "final": final}
                if policy == "full" and row["kind"] in CHANGE:
                    folder = detached / row["id"]
                    folder.mkdir()
                    make_masks(active, folder)
                    manifest.append({"id": row["id"], "now": clock.now, "question": row["question"],
                                     "answers": answers})
            results.append({"id": row["id"], "initial": start, "conditions": conditions})
            if len(results) % 5 == 0:
                print(f"{suite} finished {len(results)}/40", flush=True)
        save(detached / "questions.json", manifest)
        other = detached / "result.json"
        subprocess.run([sys.executable, "-B", "-m", "experiments.learning_behavior",
                        "--cold", str(detached / "questions.json"), "--out", str(other)], check=True)
        checks = json.loads(other.read_bytes())
        for result in results:
            if result["id"] not in checks:
                continue
            full = result["conditions"]["full"]["final"]
            controls = checks[result["id"]]
            result["controls"] = {}
            for name, original in full.items():
                restored = controls["restored"][name]
                masked = controls["masked"][name]
                result["controls"][name] = {
                    "restored": _equivalent(restored) == _equivalent(original) and restored["version"] == original["version"],
                    "no_unrelated": _equivalent(controls["without_unrelated"][name]) == _equivalent(original),
                    "masked_action": masked["action"], "changed_visible": original["visible"] != masked["visible"],
                    "masked_has_evidence": bool(masked["evidence"]), "no_history": not set(restored["origins"]) - {"decoded_only"}}
        save(dest, {"suite": suite, "digest": DIGESTS[suite],
                    "models": {name: source["signature"] for name, source in sources.items()},
                    "answers": {name: source_digest(source) for name, source in sources.items()},
                    "trials": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=DIGESTS)
    mode.add_argument("--cold", type=Path)
    parser.add_argument("--sources", nargs=2, type=Path)
    parser.add_argument("--fixed-only", action="store_true", help="supplementary behavior check, no model gate")
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.out.exists():
        parser.error("choose a new output")
    if args.cold:
        return cold(args.cold, args.out)
    if cohort_of(args.suite) == "supplement":
        if args.sources or not args.fixed_only:
            parser.error("the supplementary pair requires --fixed-only and no model files")
        return run_suite(args.suite, {}, args.out, temp_root=args.temp_root)
    if args.fixed_only:
        parser.error("both preregistered model sources are mandatory for this pair")
    if not args.sources:
        parser.error("two answer sources required")
    small, large = (load(path, cohort_of(args.suite)) for path in args.sources)
    if small["signature"] == large["signature"] or small["prompt"] != large["prompt"]:
        parser.error("two different model signatures and one provider prompt are required")
    run_suite(args.suite, {"model_1": small, "model_2": large}, args.out, temp_root=args.temp_root)


if __name__ == "__main__":
    main()
