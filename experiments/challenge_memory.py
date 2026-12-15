"""Exercise falsification with real files in offline, isolated interpreters."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import tempfile

import torch

from brain.encounters import EVENTS
from brain.explanation import explain
from brain.weights import load_weights
from .active_memory import CONTROL, FIRST, _ablate, _cli, _isolated, _learn, _verify_source
from .concept_cold import cold_answers, isolated_fit
from .concept_transfer import check, train
from .dual_platypus import PAIR, zoo_observations


CHAT = ("chat", "--learn", "--offline", "--jsonl", "--source", "本人")
REVIEW = ("explore", "--challenge", "--budget", "1")
SCENE = ("我喜欢苹果。" + "。".join(f"我观察到《{n}》有存档、联机、语音" for n in "甲乙丙")
         + "。我观察到《海岸》有存档、语音。我观察到《海岸》没有联机、分屏")
CHECKS = [FIRST, "《海岸》有分屏吗？", "《海岸》有存档、语音吗？", "《海岸》有私有项吗？", "《甲》有联机吗？"]


def _cold(root, data, first):
    questions = [*CHECKS, CONTROL]
    expected = [first, "checked_absent", "observed", "unmeasured", "observed"]
    path = _isolated(root, data)
    _, turns = _cli(path, "chat", "--offline", "--jsonl", lines=(*questions, "/退出"))
    check([r["result"]["reason"] for r in turns[:-1]] == expected, turns)
    check(turns[-1]["result"]["findings"][0]["value"] == "苹果", "unrelated preference changed")
    sources = explain(path, FIRST)["sources"]
    check(sources["history"] == "unavailable" and sources["facts"][0]["origin"] == "decoded_only", sources)
    check(path.read_bytes() == data and list(root.iterdir()) == [path], "cold reader mutated state")
    return expected


def _dialogue(root, initial, plan, positive):
    path = _isolated(root / "person", initial)
    reply = "/复核 有" if positive else "/复核 没有"
    head, (why, turn) = _cli(path, *CHAT, "--challenge", "--budget", "1", lines=("/为什么", reply, "/退出"))
    check(head["inquiry"] == why["inquiry"] and head["inquiry"]["basis"] == plan["basis"], "changed proposal")
    result = turn["recheck"]
    action, criterion = ("corrected", "consistent") if positive else ("confirmed", "counterexample")
    check((result["action"], result["rule_result"]) == (action, criterion), result)
    check(turn["inquiry_stop"] == "budget", "budget")
    _verify_source(path, FIRST, reply=reply)
    trace = explain(path, FIRST)
    check("分屏" in trace["sources"]["excluded"][0]["value"], "superseded record lost")
    after = _cold(root / "read", path.read_bytes(), "observed" if positive else "checked_absent")
    check(not _cli(path, *REVIEW)["steps"], "reviewed claim challenged again")
    _cli(path, *CHAT, lines=("/撤销", "/退出"))
    check(path.read_bytes() == initial, "manual undo")
    return {"reply": reply, "action": action, "rule_result": criterion, "after": after,
            "source_verified": True, "restored": True}


def _references(root, initial, plan):
    def source(name, text):
        return _isolated(root / name, _learn(root / "sources" / name, text))

    a = source("first", "我观察到《海岸》有联机、私有项")
    b = source("second", "我观察到《海岸》有联机、分屏")
    c = source("third", "我观察到《海岸》没有联机")
    originals = {p: p.read_bytes() for p in (a, b, c)}
    path = _isolated(root / "auto", initial)
    args = (*REVIEW, "--reviewed", a, "--source", "复查簿", "--witness-source", "第二簿", "--witness")
    blocked = _cli(path, *args, c, "--apply")
    check(blocked["steps"][0]["outcome"] == "source_disagreement" and blocked["acquired"] == 0, blocked)
    preview = _cli(path, *args, b)
    check(preview["steps"][0]["would"] == "corrected" and preview["before"] == preview["after"], preview)
    check(path.read_bytes() == initial and list(path.parent.iterdir()) == [path], "preview wrote data")
    applied = _cli(path, *args, b, "--apply")
    for run in (blocked, preview, applied):
        check(run["steps"][0]["basis"] == plan["basis"] and run["readings"] == 2, "source leaked into selection")
    check(applied["acquired"] == applied["corrected"] == 1, applied)
    _verify_source(path, FIRST, reference=originals[a])
    fact, = explain(path, FIRST)["sources"]["facts"]
    check(fact["revision"]["witness"]["sha256"] == sha256(originals[b]).hexdigest(), fact)
    expected = _cold(root / "read-auto", path.read_bytes(), "observed")
    copy = _isolated(root / "fit", path.read_bytes())
    dual = root / "dual" / "memory"
    fit = isolated_fit(copy, dual, evidence=True, corroborate=True, details=True)
    check(fit["status"] == "published", fit)
    check([r["reason"] for r in cold_answers(dual, CHECKS, details=True)] == expected, "stale detail network")
    _cli(path, *CHAT, lines=("/撤销", "/退出"))
    check(path.read_bytes() == initial and all(p.read_bytes() == raw for p, raw in originals.items()), "version lost")
    return {"blocked": blocked["steps"][0]["outcome"], "source_digests_verified": 2,
            "after": expected, "dual_agrees": True, "restored": True}


def dialogue(root):
    initial = _learn(root / "training" / "main", SCENE)
    without = _learn(root / "training" / "other", SCENE.replace("《海岸》有存档、语音", "《海岸》有独有项"))
    path = _isolated(root / "initial", initial)
    no_cue = _cli(_isolated(root / "without", without), *REVIEW)
    check(not no_cue["steps"], no_cue)
    plan, = _cli(path, *REVIEW)["steps"]
    check(plan["question"] == FIRST and plan["basis"]["recorded"] is False, plan)
    trials = [_ablate(path, units, challenge=True, expected="checked_absent") for units in ([0], None)]
    check(trials[1]["target_reason"][1] == trials[1]["proposals"][1] == "unreliable_field", trials)
    report = {"initial_format": load_weights(path).format, "plan": plan, "no_cue": no_cue["stop"],
              "interventions": trials}
    for positive, name in ((True, "correction"), (False, "exception")):
        folder = root / name
        folder.mkdir()
        report[name] = _dialogue(folder, initial, plan, positive)
    report["reference"] = _references(root, initial, plan)
    return report


def choose_object(root):
    """Two unmeasured objects, one unbroken law. Swap the opposing cue between objects."""
    trials = []
    for probe, other in (("候选2", "候选1"), ("候选1", "候选2")):
        lines = []
        for i, name in enumerate([*(f"示例{k}" for k in range(8)), "候选1", "候选2"]):
            # Four of four with saves support online play. Only one of four with solo play does.
            online = (i < 4 or i == 7) if i < 8 else None
            values = (i < 4 or i >= 8, online, 4 <= i <= 7 or name == probe)
            prefix = f"我复核了《{name}》确认" if i >= 7 else f"我观察到《{name}》"
            for feature, present in zip(("存档", "联机", "单机"), values):
                if present is not None:
                    lines.append(prefix + ("有" if present else "没有") + feature)
        data = _learn(root / "training" / probe, "。".join(lines))
        path = _isolated(root / probe, data)
        initial = load_weights(path)
        check(all(initial.answer(f"《{n}》有联机吗？")["reason"] == "unmeasured"
                  for n in (probe, other)), "a hidden sign was exposed")
        header, (why, turn) = _cli(path, *CHAT, "--challenge", "--budget", "1",
                                    lines=("/为什么", "/复核 没有", "/退出"))
        first = header["inquiry"]
        basis = first["basis"]
        check(first["question"] == f"《{probe}》有联机吗？" and first == why["inquiry"], first)
        check(basis["rules"][0]["cue"] == "存档" and basis["opposition"]["cue"] == "单机"
              and basis["alternatives"][0]["target"] == other and "单机" in why["message"], basis)
        check(turn["recheck"]["rule_checks"][0]["refuted"], turn)
        copy = _isolated(root / ("read-" + probe), path.read_bytes())
        final = load_weights(copy)
        check(final.answer(first["question"])["reason"] == "checked_absent", "lost counterexample")
        check(final.answer(f"《{other}》有联机吗？")["reason"] == "unmeasured", "untested case imputed")
        next_step, = _cli(copy, *REVIEW)["steps"]
        remaining = [r["cue"] for r in next_step["basis"]["rules"]]
        check(next_step["target"] == other and remaining == ["单机"], next_step)
        _cli(path, *CHAT, lines=("/撤销", "/退出"))
        check(path.read_bytes() == data, "choice undo")
        trials.append({"selected": first["question"], "alternative": other, "why": why["message"],
                       "other_unmeasured": True, "surviving_cues": remaining, "restored": True})
    return trials


def transfer(root):
    """Hand three physical stage-ten answers straight to the next independent interpreter."""
    lines = []
    groups = ("ABCD", "EFG", "HI")
    for n, bits in enumerate(list(product((False, True), repeat=3)) * 4):
        for sign, word in ((True, "有"), (False, "没有")):
            terms = (["同行"] if sign else []) + [f for xs, bit in zip(groups, bits) if bit == sign for f in xs]
            if terms:
                lines.append(f"我观察到《例{n}》{word}{'、'.join(terms)}")
    lines.append("我观察到《目标》有同行")
    data = _learn(root / "training" / "memory", "。".join(lines))
    path = _isolated(root / "live", data)
    header, turns = _cli(path, *CHAT, "--active", "--budget", "3", lines=("有", "没有", "有", "/退出"))
    asked = [r["inquiry"] for r in (header, *turns[:-1])]
    check(all(q["feature"] in expected and q["target"] == "目标" for q, expected in zip(asked, groups)), asked)
    before = path.read_bytes()
    moved = _isolated(root / "next", before)
    opened, (reply,) = _cli(moved, *CHAT, "--challenge", "--budget", "1", lines=("/复核 没有", "/退出"))
    selected = opened["inquiry"]
    check(selected["question"] == asked[0]["question"] and selected["basis"]["impact"], selected)
    check(reply["recheck"]["action"] == "corrected", reply)
    final = load_weights(_isolated(root / "read", moved.read_bytes()))
    results = [final.answer(step["question"])["reason"] for step in asked]
    check(results == ["checked_absent", "checked_absent", "observed"], results)
    unknown = set("".join(groups)).difference(q["feature"] for q in asked)
    check(all(final.answer(f"《目标》有{f}吗？")["reason"] == "unmeasured" for f in unknown), "imputed consequence")
    _cli(moved, *CHAT, lines=("/撤销", "/退出"))
    check(moved.read_bytes() == path.read_bytes() == before, "failed to restore previous answers")
    return {"format": final.format, "asked": [q["question"] for q in asked], "selected": selected["question"],
            "impact": selected["basis"]["impact"], "results": results, "unmeasured": len(unknown), "restored": True}


def platypus(root, raw):
    """Same leave-one-animal-out diagnosis as stage ten. No attribute in the search request."""
    rows, checks = zoo_observations(raw)
    target = "鸭嘴兽"
    rows = {n: {f for f in row if not f.startswith("腿数")} for n, row in rows.items()}
    yes, no = rows[target], checks[target]
    check({"产卵", "哺乳"} <= yes and len(yes | no) == 15, "input changed")
    rows[target], checks[target] = {"哺乳"}, set()
    initial = root / "train" / "memory"
    model = train(initial, random.Random(24301), rows, checks=checks)
    check(model.answer(PAIR)["reason"] == "unmeasured", "hidden observation leaked")
    source = _learn(root / "training-reference" / "other",
                    f"我观察到《{target}》有{'、'.join(sorted(yes))}。我观察到《{target}》没有{'、'.join(sorted(no))}")
    reference = _isolated(root / "reference", source)
    person = _isolated(root / "test", initial.read_bytes())
    free = _cli(person, *REVIEW)["steps"][0]
    outcome = _cli(person, *REVIEW, "--target", target, "--reviewed", reference, "--source", "Zoo", "--apply")
    row, = outcome["steps"]
    rule = row["basis"]["rules"][0]
    check(row["feature"] == "产卵" and rule["cue"] == "哺乳" and len(rule["support"]) == 40
          and not rule["predicts"] and row["verdict"] == "refuted", row)
    after = load_weights(_isolated(root / "after", person.read_bytes()))
    check(after.answer(PAIR)["reason"] == "observed", "counterexample lost")
    check(all(after.answer(f"《{target}》有{f}吗？")["reason"] == "unmeasured" for f in yes | no
              if f not in ("产卵", "哺乳")), "unrequested measurement learned")
    # Add a fresh probe with the same single cue. The old implication may no longer be asserted.
    new = _isolated(root / "new", person.read_bytes())
    _cli(new, *CHAT, lines=("我观察到《另一只》有哺乳", "/退出"))
    next_plan = _cli(new, *REVIEW, "--target", "另一只")
    check(not any(s["feature"] == "产卵" for s in next_plan["steps"]), "rule survived refutation")
    _cli(person, *CHAT, lines=("/撤销", "/退出"))
    check(person.read_bytes() == initial.read_bytes() and reference.read_bytes() == source, "version changed")
    return {"format": model.format, "free": free["question"], "target_only": row["question"],
            "peers": len(rule["support"]), "prior": rule["predicts"], "outcome": row["outcome"],
            "verdict": row["verdict"], "pair_after": after.answer(PAIR)["reason"], "unmeasured": 13,
            "next": [r["question"] for r in next_plan["steps"]], "restored": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--zoo", type=Path, help="复核 UCI Zoo 中鸭嘴兽的例外")
    routes.add_argument("--transfer", action="store_true", help="第十阶段得到三答后迁移到新进程复核")
    routes.add_argument("--choice", action="store_true", help="交换两个候选的相反线索，看第一问是否跟着变化")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        if args.zoo:
            report = platypus(root, args.zoo.read_bytes())
        elif args.choice:
            report = choose_object(root)
        else:
            report = transfer(root) if args.transfer else dialogue(root)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
