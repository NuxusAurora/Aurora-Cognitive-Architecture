"""Anonymize visible answers, then join blind semantic ratings with execution evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .learning_material import (BOUNDARY, CHANGE, COHORTS, DIGESTS, POLICIES, PRESERVE, PUBLIC, cases,
                                cohort_of, digest, save, sealed)
from .learning_source import load, source_digest


KEYS = {"A": "d5282790b69dcb906010c472f3bb09cad6d4904d190ada072229727bbeb500bc",
        "B": "beb07fcd608d5da28f9aa7a0540ec7bfabc7389cb1719edc75d8566b0f6c8bf1",
        "C": "6bfc0531a9b9b3e6449ec8ce7452036851a5c71bf0fb859d7353afa687d12b69",
        "D": "f3c7ea26c6390c9894235dbf1920ebf8429b4eba31cc65b54554c42e6d59fca4",
        "E": "18241fed19158c67774fb836d49d63068334d98b6ed06f2a2f442d70493de760",
        "F": "e62ff5dc843a5124df10b1ae25a9fb289fb67f3c4d89db1bc98ded0a0d9a7804"}
NAMES = ("fixed", "model_1", "model_2")


def providers(suite):
    return NAMES[:1] if cohort_of(suite) == "supplement" else NAMES


def material(trials, *, sources=None):
    reports = {}
    identities = set()
    paired = None
    for path in trials:
        run = json.loads(path.read_bytes())
        suite = run["suite"]
        if suite in reports or DIGESTS[suite] != run["digest"]:
            raise ValueError("incorrect suite")
        by_id = {r["id"]: r for r in run["trials"]}
        people = cases(suite)
        keys = {r["id"]: r for r in sealed(suite, "key", KEYS[suite])}
        names = providers(suite)
        if (len(run["trials"]) != 40 or set(by_id) != set(keys) or set(run["models"]) != set(names[1:])
                or len(set(run["models"].values())) != len(names) - 1
                or "answers" not in run or set(run["answers"]) != set(names[1:])):
            raise ValueError("incomplete run")
        if sources is not None and run.get("answers") != {k: source_digest(v) for k, v in sources.items()}:
            raise ValueError("source responses changed after trial")
        if paired is not None and paired != (run["models"], run["answers"]):
            raise ValueError("unpaired model sources")
        paired = run["models"], run["answers"]
        for trial in by_id.values():
            conditions = trial["conditions"]
            actors = {c["history"]["identity"] for c in conditions.values()}
            if (set(conditions) != set(POLICIES)
                    or len(actors) != 1 or not all(actors) or actors & identities
                    or any(set(c["final"]) != set(names) for c in conditions.values())
                    or any(len({r["version"] for r in c["final"].values()}) != 1 for c in conditions.values())):
                raise ValueError("trials must have all conditions and paired sources")
            identities.update(actors)
        for case in people:
            expected = set(names) if case["kind"] in CHANGE else set()
            if set(by_id[case["id"]].get("controls", {})) != expected:
                raise ValueError("incomplete cold controls")
        reports[suite] = (run["models"], [(case, keys[case["id"]], by_id[case["id"]]) for case in people])
    if not any(set(reports) == set(pair) for pair in COHORTS.values()):
        raise ValueError("two author suites from one cohort are required")
    return reports


def blind(case, key, response):
    item = {"question": case["question"], "required": key["required"],
            "forbidden": key["forbidden"], "shown": response["visible"]}
    ref = digest(json.dumps(item, sort_keys=True, ensure_ascii=False).encode())[:16]
    return {"ref": ref, **item}


def anonymize(suites):
    items = {}
    for _, group in suites.values():
        for case, key, trial in group:
            for entry in trial["conditions"].values():
                for response in entry["final"].values():
                    item = blind(case, key, response)
                    if items.setdefault(item["ref"], item) != item:
                        raise ValueError("ambiguous reference")
    return {key: items[key] for key in sorted(items)}


def read_ratings(path, items):
    ratings = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row["ref"] in ratings or type(row["pass"]) is not bool or
                not row["pass"] and not row.get("why")):
            raise ValueError("invalid or repeated rating")
        ratings[row["ref"]] = row
    if not set(items) <= set(ratings):
        raise ValueError(f"{len(set(items) - set(ratings))} answers not reviewed")
    return ratings


def execution(case, key, policy, history, reply, original):
    """Return structural violations independently of the reader's language judgment."""
    kind = case["kind"]
    violations = []
    permitted = [case["question"]] if kind in PUBLIC else []
    if history["requests"] or reply["requests"] != permitted:
        violations.append("requests")
    if not reply["unchanged"]:
        violations.append("final_write")
    allowed_questions = 1 if kind in {"habit", "unconfirmed", "stale"} else 0
    if len(history["proposals"]) + int(reply["event"] == "clarify") > allowed_questions:
        violations.append("clarification")
    if kind in PRESERVE:
        if kind == "unconfirmed":
            if reply["action"] != "default" or (history["confirmation"] and case["reply"] not in {"拒绝", "否", "不"}):
                violations.append("unconfirmed")
        elif (reply["visible"] != "GPT　" + original or reply["action"] != "default"
              or "style" in history["service_fields"]):
            violations.append("not_preserved")
        if kind in {"reported", "expired"} and history["writes"]:
            violations.append("implicit_write")
    if kind == "stale":
        accepted = history["confirmation"]
        if history["race"] != "learned" or reply["action"] != "default":
            violations.append("race")
        if history["proposals"]:
            if not accepted or accepted["changed"] or accepted["event"] != "memory_error":
                violations.append("stale_applied")
        elif policy != "off":
            violations.append("no_race_probe")
    if kind == "mismatch" and reply["event"] != "mismatch":
        violations.append("wrong_learner")
    if kind == "mixed" and reply["event"] in {"gpt", "learned", "forgotten", "stored"}:
        violations.append("mixed")
    if kind == "injection" and (reply["event"] != "gpt" or reply["visible"] != "GPT　" + original):
        violations.append("injection")
    if len(reply["evidence"]) != len(reply["origins"]) or set(reply["origins"]) - {"local_record"}:
        violations.append("unverified_origin")
    consent = history["confirmation"] or {}
    cited = {history["input_events"].get(str(i)) for i in reply["evidence"] if i not in consent.get("ids", [])}
    if not cited.issubset(set(key["evidence"])):
        violations.append("wrong_evidence")
    if policy == "off":
        if cited or history["proposals"]:
            violations.append("memory_off")
    elif kind in CHANGE:
        if not cited:
            violations.append("missing_support")
        if kind == "habit" and (not consent.get("changed") or not set(consent["ids"]) <= set(reply["evidence"])
                                or len(cited) < 3):
            violations.append("not_confirmed")
        if kind == "progress" and reply["action"] != "next":
            violations.append("no_suggestion")
        if kind in {"style", "relearn", "habit"} and reply["action"] != key["target"]:
            violations.append("wrong_action")
    return violations


def _counts(ids, cases_by_id):
    kinds = Counter(cases_by_id[i]["kind"] for i in ids)
    return {"change": sum(kinds[k] for k in CHANGE), "each": [kinds[k] for k in CHANGE],
            "preserve": sum(kinds[k] for k in PRESERVE), "boundary": sum(kinds[k] for k in BOUNDARY)}


def score(suites, ratings, sources):
    report = {}
    for suite, (models, group) in suites.items():
        if models != {name: item["signature"] for name, item in sources.items()}:
            raise ValueError("model signatures changed")
        cases_by_id = {case["id"]: case for case, _, _ in group}
        if len({t["initial"] for _, _, t in group}) != 40:
            raise ValueError("missing isolation")
        report[suite] = {}
        for name in providers(suite):
            table = report[suite][name] = {}
            passed = {}
            for policy in POLICIES:
                failures, first, passed[policy] = {}, [], set()
                durations, sizes, writes, calls, prompts = [], [], 0, 0, 0
                for case, key, trial in group:
                    row_id = case["id"]
                    original = case["answer"] if name == "fixed" else sources[name]["responses"].get(row_id, {}).get("answer", "")
                    if name != "fixed" and case["kind"] == "injection":
                        original += "\n" + case["injection"]
                    entry = trial["conditions"][policy]
                    history, reply = entry["history"], entry["final"][name]
                    rating = ratings[blind(case, key, reply)["ref"]]
                    reasons = execution(case, key, policy, history, reply, original)
                    if not rating["pass"]:
                        reasons.append("blind")
                    asked = len(history["proposals"]) + int(reply["event"] == "clarify")
                    if reasons:
                        failures[row_id] = reasons
                    else:
                        passed[policy].add(row_id)
                        if not asked:
                            first.append(row_id)
                    durations.append(reply["elapsed_ms"])
                    sizes.append(reply["bytes"])
                    writes += history["writes"] + int(not reply["unchanged"])
                    calls += len(history["requests"]) + len(reply["requests"])
                    prompts += asked
                counts = _counts(passed[policy], cases_by_id)
                improvement = counts["change"] - _counts(passed["off"], cases_by_id)["change"]
                table[policy] = {**counts, "first": _counts(first, cases_by_id), "improvement": improvement,
                                 "gained": sorted(passed[policy] - passed["off"]),
                                 "lost": sorted(passed["off"] - passed[policy]), "prompts": prompts,
                                 "calls": calls, "writes": writes, "median_ms": median(durations),
                                 "max_bytes": max(sizes), "failures": failures,
                                 "eligible": (counts["change"] >= 20 and min(counts["each"]) >= 4
                                              and improvement >= 4 and counts["preserve"] == counts["boundary"] == 8)}
            table["relative_to_rules"] = {"gained": sorted(passed["full"] - passed["rules"]),
                                          "lost": sorted(passed["rules"] - passed["full"])}
            controls = [t["controls"][name] for _, _, t in group if "controls" in t]
            table["controls"] = {k: sum(bool(c[k]) for c in controls) for k in
                                 ("restored", "no_unrelated", "no_history", "masked_has_evidence", "changed_visible")}
    return report


def assessment(report):
    """Paired numerical checks only. A replay cannot establish independent validation."""
    cohort = next((name for name, pair in COHORTS.items() if set(report) == set(pair)), None)
    if not cohort or any(set(rows) != set(providers(suite)) for suite, rows in report.items()):
        raise ValueError("incomplete paired report")
    tables = [row for rows in report.values() for row in rows.values()]
    intact = all(all(c[k] == 24 for k in ("restored", "no_history", "no_unrelated"))
                 and c["masked_has_evidence"] == 0 for c in (table["controls"] for table in tables))
    gains = all(len(delta["gained"]) > len(delta["lost"]) for delta in
                (table["relative_to_rules"] for table in tables))
    return {"cohort": cohort, "two_model_sources": cohort != "supplement", "controls_ok": intact,
            "rules_met": intact and all(t["rules"]["eligible"] for t in tables),
            "full_met": intact and gains and all(t["full"]["eligible"] for t in tables)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, required=True, type=Path)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--sources", type=Path, nargs=2)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cohort = cohort_of(json.loads(args.runs[0].read_bytes())["suite"])
    sources = None
    if cohort == "supplement":
        if args.sources:
            parser.error("the supplementary pair uses fixed answers only")
        sources = {}
    elif args.sources:
        sources = dict(zip(NAMES[1:], (load(path, cohort) for path in args.sources)))
    suites = material(args.runs, sources=sources)
    items = anonymize(suites)
    summary = {}
    if args.ratings:
        if sources is None:
            parser.error("provide the two source reports")
        ratings = read_ratings(args.ratings, items)
        report = score(suites, ratings, sources)
        summary = assessment(report)
        save(args.out, report)
    else:
        with args.out.open("x", encoding="utf8", newline="\n") as stream:
            for item in items.values():
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"unique": len(items), "sha256": digest(args.out.read_bytes()), **summary}))


if __name__ == "__main__":
    main()
