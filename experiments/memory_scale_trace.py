"""Check the same decoder, decisions and counterexamples at each experimental width."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from brain.console import configure_output
from brain.content_training import fit_fields
from brain.episodic import EpisodeEncoder
from brain.evidence import provenance
from brain.explanation import _Capture, _decision, _decompose, _intervene, _slot
from brain.learning import recover
from brain.meaning_feedback import LearnedMeanings, active_signals
from brain.preferences import DENSE_KEYS
from brain.service_records import Profile
from brain.weights import load_weights
from .interpretability import check, learn, probe, values
from .meaning_behavior import teach, totals
from .meaning_material import FOILS, NOVEL
from .memory_scale import STEPS, SUPPORTED_WIDTHS, WIDTHS, read_trial, transfer, trial_bytes


PREFERENCE = "我喜欢什么？"
GAME = "我喜欢玩什么游戏？"
NICK = "我的昵称是什么？"
LINK = "小林和阿宁有什么共同点？"
EVENTS = ["我和小林在西湖跑步", "我和阿宁在西湖散步"]
SEEN = ["星岚一号", "星岚二号", "星岚三号"]
NEW = "星岚四号"


def taught_choices(model):
    """Hold character features fixed and rebuild the readout only from decoded v4 records."""
    signals, conflicts = active_signals(Profile.read(model))
    head = LearnedMeanings(EpisodeEncoder(), signals, conflicts)
    cases = [(text, key) for key, group in NOVEL.items() for text in group] + [(t, "other") for t in FOILS]
    decisions = [head.predict(text) for text, _ in cases]
    rows = [(target, prediction.action) for (_, target), prediction in zip(cases, decisions, strict=True)]
    evidence = [(text, p.action, p.reason, p.scores) for (text, _), p in zip(cases, decisions, strict=True)]
    return {"signals": len(signals), "choices": totals(rows),
            "scores_sha256": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()}


def material(root):
    """Verify the canonical input and its journal before varying the size of the reader."""
    train = root / "original"
    learn(train / "apple", "我喜欢苹果")
    learn(train / "explicit", "我喜欢玩星际争霸")
    source_version = teach(train / "taught")
    learn(train / "history", "我喜欢苹果", *EVENTS, "我的昵称是小月", "不对，是小海。")
    learn(train / "seen", *("我喜欢玩" + title for title in SEEN))
    for name, line in (("with", "我喜欢玩" + NEW), ("without", "我喜欢" + NEW), ("foil", "我喜欢玩沙子")):
        shutil.copyfile(train / "seen", train / name)
        learn(train / name, line)
    reference = root / "reference"
    shutil.copytree(train, reference)
    path = reference / "history"
    revision = probe(path, NICK, ["小海"], verify_input="不对，是小海。")
    fact, = revision["sources"]["facts"]
    check(fact["input_matches"] and fact["verified_previous_values"] == [("小月", True)], "missing correction")
    facts = probe(path, LINK, ["西湖"])["sources"]["facts"]
    check([f["value"] for f in facts] == EVENTS and all(f["origin"] == "local_record" for f in facts)
          and facts[0]["revision"]["after"] == facts[1]["revision"]["before"], "unverified link")
    backup = train / "history.history" / f"undo-{revision['sha256']}.safetensors"
    check(hashlib.sha256(backup.read_bytes()).hexdigest() == fact["revision"]["before"], "previous snapshot")
    fields = {}
    for name in ("apple", "explicit", "before", "history", "seen", "with", "without", "foil"):
        decoded = recover(load_weights(backup if name == "before" else train / name))
        fields[name] = {k: decoded.get(k, []) for k in DENSE_KEYS}
    fields["taught"] = recover(load_weights(train / "taught"))
    return fields, {"revision": fact, "events": facts, "taught_sha256": source_version,
                    "taught": taught_choices(load_weights(reference / "taught"))}


@torch.inference_mode()
def trace(model, question, expected):
    capture = _Capture()
    answer = capture.run(model, question)
    check(answer == model.answer(question) and values(answer) == expected, (question, answer))
    focus = _decompose(model, _slot(capture.sequences, None, None, answer))
    check(len(focus["neurons"]) == len(model.offset) and focus["error"] <= focus["tolerance"], "margin")
    return {"question": question, "answer": answer, "sequences": capture.sequences,
            "decision": _decision(question, answer, capture.sequences, capture.concepts), "focus": focus}


def run(width, fields, *, details=False):
    readers, steps, paths = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix="aca-width-trace-") as directory:
        for name, expected in fields.items():
            previous = readers["before"] if name == "history" else None
            candidate, report = fit_fields(expected, STEPS, previous=previous, hidden_size=width, dense=True)
            if not all(report["checks"].values()):
                return {"width": width, "failed_at": name, "fit": report, "verified": False}
            steps[name] = report["steps"]
            root = Path(directory) / name
            root.mkdir()
            paths[name] = transfer(root, trial_bytes(candidate))
            readers[name] = read_trial(paths[name].read_bytes(), width, service=name == "taught")
            check(recover(readers[name]) == expected, name)
        model = readers["history"]
        traces = {
            "apple": trace(readers["apple"], PREFERENCE, ["苹果"]),
            "rejected": trace(readers["apple"], GAME, []),
            "explicit": trace(readers["explicit"], GAME, ["星际争霸"]),
            "previous": trace(readers["before"], NICK, ["小月"]),
            "revised": trace(model, NICK, ["小海"]),
            "linked": trace(model, LINK, ["西湖"]),
        }
        check(traces["rejected"]["decision"]["stop"] == "no_supported_category_match", "category")
        link = traces["linked"]["answer"]
        check(link["findings"][0]["evidence"] == EVENTS, "link sources")
        version = hashlib.sha256(paths["history"].read_bytes()).hexdigest()
        sources = provenance(paths["history"], version, link, load_weights)
        check(sources["history"] == "unavailable" and
              all(f["origin"] == "decoded_only" for f in sources["facts"]), "invented journal")
        with torch.inference_mode():
            focus = traces["revised"]["focus"]
            trials = {name: _intervene(model, NICK, focus, PREFERENCE, units)
                      for name, units in (("unit0", [0]), ("positive", None))}
        for trial in trials.values():
            check(trial["before"] == trial["restored"] and
                  values(trial["before"]["control"]["answer"]) == ["苹果"], "intervention")
        for name, path in paths.items():
            data = path.read_bytes()
            check(data == (path.parents[1] / "train" / path.name).read_bytes()
                  and data == trial_bytes(readers[name]), "changed weights")
        results = {name: values(readers[name].answer(GAME)) for name in ("seen", "with", "without", "foil")}
        results["before_observation"] = values(readers["seen"].answer(f"我还喜欢{NEW}吗？"))
        for name in ("with", "without"):
            check(values(readers[name].answer(PREFERENCE)) == [*SEEN, NEW], "preference lost")
        if not details:
            for row in traces.values():
                row["units"] = len(row["focus"].pop("neurons"))
                row.pop("sequences")
        return {"width": width, "verified": True, "steps": steps, "sha256": version, "traces": traces,
                "interventions": trials, "detached": sources, "categories": results,
                "taught": taught_choices(readers["taught"])}


def main():
    configure_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", choices=SUPPORTED_WIDTHS, type=int, default=WIDTHS)
    parser.add_argument("--details", action="store_true", help="Include all symbols and hidden units")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="aca-scale-source-") as folder:
        fields, sources = material(Path(folder))
    print(json.dumps({"reference": sources}, ensure_ascii=False, allow_nan=False), flush=True)
    for width in args.widths:
        report = run(width, fields, details=args.details)
        if report["verified"]:
            check(report["taught"] == sources["taught"], "changed choices despite identical decoded inputs")
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
