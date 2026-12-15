"""Inspect observed Zoo attributes in both readers. No type labels or test credit."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch

from brain.dual_explanation import explain_dual
from brain.explanation import explain
from brain.memory_language import display
from brain.weights import load_weights
from .concept_cold import cold_answers
from .concept_transfer import check
from .experience_external import _DIGEST
from .experience_learning import fit


ATTRIBUTES = ("毛发", "羽毛", "产卵", "哺乳", "飞行", "水生", "捕食", "牙齿",
              "脊椎", "呼吸", "毒性", "鳍", "腿数", "尾巴", "家养", "猫大小标记")
PROFILE = "鸭嘴兽整体像什么？"
PAIR = "鸭嘴兽既产卵又哺乳吗？"
CONTROL = "《水貂》有毛发吗？"


def zoo_observations(raw):
    """Give duplicate names distinct IDs. Booleans are measured, not inferred from silence."""
    check(sha256(raw).hexdigest() == _DIGEST, "unexpected Zoo source")
    records = [line.split(",") for line in raw.decode("ascii").splitlines()]
    copies = Counter(row[0] for row in records)
    profiles, checks = {}, {}
    for index, (name, *values, _) in enumerate(records):
        title = {"platypus": "鸭嘴兽", "mink": "水貂"}.get(name, name)
        if copies[name] > 1:
            title += str(index)
        yes, no = set(), set()
        for term, value in zip(ATTRIBUTES, values, strict=True):
            if term == "腿数":
                yes.add(term + value)
            else:
                (yes if value == "1" else no).add(term)
        profiles[title], checks[title] = yes, no
    check(len(profiles) == len(records), "duplicate title")
    return profiles, checks


def demo(root, data):
    rows, checks = zoo_observations(data)
    report, snapshot = fit(root, 24301, rows, checks=checks, corroborate=True, details=True)
    check(snapshot is not None, report)
    memory = root / "train" / "memory"
    source = load_weights(memory)
    queries = (PROFILE, PAIR, "《水貂》有产卵吗？", "《鸭嘴兽》有感电吗？")
    answers = cold_answers(snapshot, queries, details=True)
    for question, result in zip(queries, answers):
        live = source.answer(question)
        check(live["reason"] == result["reason"], "different decisions")
        clean = [{**item, "evidence": []} for item in live["findings"]]
        check(clean == result["findings"], "different observations or similarity")
    profile, pair, negative, unknown = answers
    check(pair["reason"] == "observed" and negative["reason"] == "checked_absent"
          and unknown["reason"] == "unmeasured", "measurement polarity")
    detail, nearest = profile["findings"]
    check(set(detail["present"]) == rows["鸭嘴兽"] and set(detail["absent"]) == checks["鸭嘴兽"],
          "incomplete recall")
    evidence = explain(memory, PAIR)
    check(evidence["sources"]["facts"] and all(f["origin"] == "local_record" for f in evidence["sources"]["facts"]),
          "missing attribution")
    audit = explain_dual(snapshot, PAIR, intervene=True, control=CONTROL)
    trial = audit["intervention"]
    check(trial["before"] == trial["restored"] and trial["before"]["control"] == trial["changed"]["control"],
          "failed intervention control")
    check(trial["changed"]["target"]["answer"]["reason"] == "unreliable_detail",
          "a damaged readout must not be treated as a measured absence")
    return {"report": report, "neighbors": nearest, "groups": profile.get("learned_groups", []),
            "dialogue": [{"question": q, "answer": display({"event": "query", "result": result})}
                         for q, result in zip(queries, answers)],
            "source_history": evidence["sources"]["history"], "snapshot_history": audit["sources"]["history"],
            "intervention": {"units": trial["units"], "feature": trial["feature"],
                             "control": CONTROL, "control_stable": True,
                             "target": [[trial[k]["target"]["fixed_margin"], trial[k]["target"]["answer"]["reason"]]
                                        for k in ("before", "changed", "restored")]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="UCI Zoo 原始 zoo.data")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        result = demo(Path(tmp), args.file.read_bytes())
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
