"""Frozen free-generation scoring, run only by the study coordinator."""
from .study_metrics import pooled, score_round


QUESTIONS = (
    ("三加五等于几？只写阿拉伯数字。", "8"),
    ("中国的首都是哪里？仅写城市名。", "北京"),
    ("成语填空，画蛇添什么？只写缺少的一个字。", "足"),
    ("水的化学式是什么？只输出化学式。", "H2O"),
    ("What is 6 times 7? Give only the number.", "42"),
    ("What is the opposite of cold? Reply with one lowercase word.", "hot"),
    ("Spell dog backwards. Use lowercase letters only.", "god"),
    ("What is the capital of Italy? Reply with the city name only.", "Rome"),
)


def labels(row):
    """Only an explicit refusal is an empty answer. Invalid output must miss even unknowns."""
    text = row["text"].strip().removesuffix("。")
    invalid = [(None, False)]
    if not row["ended"] or not text:
        return invalid
    if text in {"未知", "不知道", "不清楚", "无法确定"}:
        return []
    result = [(v.removeprefix("!"), not v.startswith("!")) for v in text.split("、")]
    if any(not value for value, _ in result) or len(set(result)) != len(result):
        return invalid
    return result


def ordinary_scores(baseline, updated):
    def hits(rows):
        return [row["ended"] and row["text"].strip().removesuffix("。").removesuffix(".") == answer
                for row, (_, answer) in zip(rows, QUESTIONS, strict=True)]

    before, after = hits(baseline), hits(updated)
    return {"total": len(after), "before": sum(before), "after": sum(after),
            "lost": sum(a and not b for a, b in zip(before, after, strict=True)),
            "refused": sum(not labels(row) for row in updated)}


def score_generation(probes, outputs, number, previous):
    predictions = [labels(row) for row in outputs]
    result, hits = score_round(probes, predictions, number, previous)
    current = {label for p in probes for label in p.expected(number)}
    past = {label for p in probes for n in range(1, number) for label in p.expected(n)}
    known_refused = borrowed = withdrawn_elsewhere = 0
    for p, labels_out in zip(probes, predictions, strict=True):
        if p.expected(number):
            known_refused += int(not labels_out)
        elif p.unknown_type:
            borrowed += int(bool(current.intersection(labels_out)))
            withdrawn_elsewhere += int(bool((past-current).intersection(labels_out)))
    result.update(known_refused=known_refused, unknown_with_current_label=borrowed,
                  unknown_with_retired_label=withdrawn_elsewhere)
    corrected = mentions = 0
    for i, (p, row) in enumerate(zip(probes, outputs, strict=True)):
        old, current = p.expected(number-1), p.expected(number)
        if old - current:
            corrected += int(previous[i] and hits[i])
            # Don't count the necessary mention of a name whose polarity flipped.
            withdrawn = {v for v, _ in old} - {v for v, _ in current}
            mentions += int(any(v in row["text"] for v in withdrawn))
    result["correct_before_and_after_withdrawal"] = corrected
    result["withdrawn_value_mentions"] = mentions
    result["unfinished"] = sum(not r["ended"] for r in outputs)
    return result, hits


def summarize(rounds):
    if [row["round"] for row in rounds] != [1, 2, 3, 4]:
        raise ValueError("Four ordered rounds are required")
    totals = {key: pooled([{"score": row[key], "status": row["status"]} for row in rounds])["total"]
              for key in ("original", "candidate", "linear")}
    last = rounds[-1]
    known, n = last["candidate"]["total"]["known"]
    unknown, u = last["candidate"]["total"]["permanent_unknown"]
    candidate, linear = totals["candidate"], totals["linear"]
    corrected = sum(r["candidate"]["correct_before_and_after_withdrawal"] for r in rounds)
    mentions = sum(r["candidate"]["withdrawn_value_mentions"] for r in rounds)
    checks = {
        "improves_original": known > last["original"]["total"]["known"][0],
        "known": n > 0 and 5 * known >= 4 * n,
        "permanent_unknown": u > 0 and 5 * unknown >= 4 * u,
        "old": candidate["old"][0] >= linear["old"][0],
        "revised": candidate["revised"][0] >= linear["revised"][0],
        "intrusion": candidate["other_person_intrusion"][0] <= linear["other_person_intrusion"][0],
        "suppression": corrected > 0 and not mentions and candidate["retired_answer"][0] == 0,
        "base_language": all(row["nll_drift"] <= 0.005 for row in rounds),
    }
    return {"pooled": totals, "checks": checks, "eligible": all(checks.values())}
