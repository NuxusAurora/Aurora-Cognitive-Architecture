"""Controlled synthetic subjects. No imported identity, language service or ledger."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from brain.explanation import explain
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def learn(path, *lines):
    session = LearningSession(LiveWeights(path, "synthetic"))
    replies = [session.handle(line) for line in lines]
    check(all(r["event"] == "learned" for r in replies), lines)
    return replies


def values(answer):
    return [f["value"] for f in answer["findings"]]


def probe(path, question, expected, **options):
    report = explain(path, question, **options)
    check(values(report["answer"]) == expected, (question, report["answer"]))
    if "focus" in report:
        f = report["focus"]
        check(len(f["neurons"]) == 192 and f["error"] <= f["tolerance"], f["error"])
    return report


def category_controls(root):
    game = "我喜欢玩什么游戏"
    apple, positive = root / "apple", root / "positive"
    learn(apple, "我喜欢苹果")
    general = probe(apple, "我喜欢什么", ["苹果"])
    miss = probe(apple, game, [])
    empty = probe(apple, "我的生日是什么", [])
    early = probe(apple, "火星的直径是多少", [])
    check(miss["decision"]["stop"] == "no_supported_category_match", "category not checked")
    check(empty["decision"]["stop"] == "learned_empty", "empty field")
    check(not early["sequences"] and "focus" not in early, "pre-network rule")
    learn(positive, "我喜欢玩星际争霸")
    explicit = probe(positive, game, ["星际争霸"], sequence=1)
    check(explicit["sources"]["facts"][0]["qualifier_origin"] == "local_record", "missing qualifier")

    # Exact same prefix, unseen fourth member of the family. Never label a prediction as a user fact.
    prior = root / "prior"
    seen = ["星岚一号", "星岚二号", "星岚三号"]
    held_out = "星岚四号"
    learn(prior, *("我喜欢玩" + title for title in seen), "我喜欢苹果")
    probe(prior, "我喜欢哪款游戏", seen)
    probe(prior, "我还喜欢星岚四号吗？", [])
    probe(prior, "我喜欢什么", [*seen, "苹果"])
    arms = {}
    for cue in ("玩", ""):
        path = root / ("with" if cue else "without")
        path.write_bytes(prior.read_bytes())
        learn(path, "我喜欢" + cue + held_out)
        probe(path, "我喜欢什么", [*seen, "苹果", held_out])
        response = probe(path, game, seen + ([held_out] if cue else []))
        arms[cue or "removed"] = held_out in values(response["answer"])
    learn(prior, "我喜欢玩沙子")
    sand = explain(prior, game)["answer"]
    return {"apple": values(general["answer"]), "apple_game": values(miss["answer"]),
            "apple_trace_error": [s["focus"]["error"] for s in (general, miss, empty)],
            "positive_game": values(explicit["answer"]), "positive_format": explicit["format"],
            "apple_format": general["format"], "seen": seen, "unseen_preference": "unknown",
            "held_out": held_out, "included_after_observation": arms,
            "non_game_sand_returned": "沙子" in values(sand),
            "category_generalization": "unsupported", "rule": explicit["decision"]["rule"]}


def intervention(path, nickname, units=None):
    initial = path.read_bytes()
    report = probe(path, "我的昵称是什么？", [nickname], intervene=True,
                   units=units, control="我喜欢什么？")
    trial = report["intervention"]
    check(trial["before"] == trial["restored"] and initial == path.read_bytes(), "restore")
    check(values(trial["before"]["control"]["answer"]) == ["苹果"], "wrong control")
    if units is None:
        check(trial["changed"]["target"]["fixed_margin"] < 0, "original pair did not reverse")
    else:
        check(trial["before"]["target"]["answer"] == trial["changed"]["target"]["answer"], "single unit")
    # Keep fixed logits and real full-sequence answers distinct. Other symbols can also change.
    def point(row):
        return [round(row["fixed_margin"], 6), values(row["answer"]) or "unknown"]
    return {"units": trial["units"], "format": report["format"],
            "pages": [report["focus"]["page"], trial["control_slot"]["page"]],
            "pair": [report["focus"][k] for k in ("first", "second")],
            "control_pair": [trial["control_slot"][k] for k in ("first", "second")],
            **{key: {q: point(row) for q, row in trial[key].items()} for key in ("before", "changed", "restored")},
            "error": report["focus"]["error"], "sha256_unchanged": True}


def sources_and_interventions(root):
    path, short = root / "revised", root / "one_turn"
    learn(short, "我的昵称是小河。我喜欢苹果。")
    learn(path, "我的昵称是初雪", "我喜欢苹果", "我的昵称是小月", "不对，是小海。")
    revision = probe(path, "我的昵称是什么？", ["小海"], verify_input="不对，是小海。")
    fact, = revision["sources"]["facts"]
    check(fact["input_matches"] and fact["verified_previous_values"] == [("小月", True)], "revision")
    changes = {"single_unit": intervention(path, "小海", [0]), "revised": intervention(path, "小海"),
               "one_turn": intervention(short, "小河")}
    # Force a boundary between fields to measure a genuinely untouched control network.
    separate = root / "distinct_pages"
    with patch("brain.learning.PAGE_PAYLOAD", 7):
        learn(separate, "我的昵称是小河。我喜欢苹果。")
    apart = changes["separate_pages"] = intervention(separate, "小河", [0])
    check(apart["pages"] == [1, 0] and apart["before"]["control"] == apart["changed"]["control"],
          "untouched page")
    learn(path, "我和小林在西湖跑步。", "我和阿宁在西湖散步。")
    query = "小林和阿宁有什么联系？"
    linked = probe(path, query, ["西湖"])
    facts = linked["sources"]["facts"]
    check([r["value"] for r in facts] == ["我和小林在西湖跑步", "我和阿宁在西湖散步"], "events")
    check(facts[0]["revision"]["after"] == facts[1]["revision"]["before"], "link origin")
    single = root / "weight_only"
    single.write_bytes(path.read_bytes())
    solo = probe(single, query, ["西湖"])
    check(solo["answer"] == linked["answer"] and solo["sources"]["history"] == "unavailable"
          and all(f["origin"] == "decoded_only" for f in solo["sources"]["facts"]), "offline attribution")
    return {"correction": ["小月", "小海"], "input_verified": True, "interventions": changes,
            "linked": {"evidence": [f["value"] for f in facts], "record_count": len(facts),
                       "rule": linked["decision"]["rule"], "focus": linked["focus"]["encoding"],
                       "detached_history": solo["sources"]["history"]}}


def dated_control(root):
    path = root / "dates"
    lines = [f"2026-08-{day:02}我和小林在西湖跑步" for day in range(1, 4)]
    replies = learn(path, *lines)
    check([len(r.get("insights", [])) for r in replies] == [0, 0, 2], "threshold")
    query = "我通常在哪里跑步？"
    predicted = probe(path, query, ["西湖"], sequence=0)
    check(predicted["focus"]["encoding"] == "zlib", "compressed field")
    # Compare two alternatives held back until *after* the same observation, then update.
    history = path.read_bytes()
    for place in ("西湖", "北山"):
        branch = root / place
        branch.write_bytes(history)
        learn(branch, f"2026-08-04我和阿宁在{place}跑步")
        probe(branch, query, ["西湖"])
        if place == "北山":
            learn(branch, "2026-08-05我和阿宁在北山跑步")
            probe(branch, query, [])
    return {"observations": lines, "notices": [0, 0, 2], "rule": predicted["decision"]["rule"],
            "pre_observation_pattern": "西湖", "held_out_agrees": "西湖", "held_out_disagrees": "北山",
            "three_of_four": "西湖", "three_of_five": "unknown", "compressed_margin_error": predicted["focus"]["error"]}


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for run in (category_controls, sources_and_interventions, dated_control):
            print(json.dumps({run.__name__: run(root)}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
