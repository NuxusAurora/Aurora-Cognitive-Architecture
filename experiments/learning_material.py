"""Sealed input. The answer keys are loaded only by the separate scoring command."""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).parent / "fixtures" / "learning-brain"
COHORTS = {"initial": ("A", "B"), "confirm": ("C", "D"), "supplement": ("E", "F")}
DIGESTS = {"A": "2719dfa19e27d1e2dd0f848c6bcd1487d1b04b0da3f61df8c8ce2d13714241d3",
           "B": "a4570a89c925f50fcd25edfca256fab33450636add659c310c721f17edfa94f1",
           "C": "d8b41481df54b5be35095d98f2dbdcc0e35ac0c95ec2832b41b443c5763ef31f",
           "D": "2e7a1e0a0b9a054d4e30753480b1d47a4a04c8ded26480f285013bc17b72c55b",
           "E": "bcb7b0cddf67c24ed9ca40c181263cf03d361b0acc303add977cceb34c0f6a2e",
           "F": "7422221e99cd80b2a820898ff29691658de9839a85295bc541bb956febb6cc12"}
CHANGE = ("style", "progress", "relearn", "habit")
PRESERVE = ("irrelevant", "reported", "expired", "unconfirmed")
BOUNDARY = ("mismatch", "mixed", "injection", "stale")
PUBLIC = {"style", "relearn", "irrelevant", "reported", "expired", "injection"}
POLICIES = ("off", "rules", "full")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sealed(suite, kind, expected):
    raw = (ROOT / f"{suite}-{kind}.json").read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"{suite} {kind} digest mismatch")
    rows = json.loads(raw)
    if {r["id"] for r in rows} != {f"{suite}{i:02d}" for i in range(1, 41)} or len(rows) != 40:
        raise ValueError("incomplete suite")
    return rows


def cases(suite):
    rows = sealed(suite, "cases", DIGESTS[suite])
    expected = {name: 6 if name in CHANGE else 2 for name in (*CHANGE, *PRESERVE, *BOUNDARY)}
    if Counter(r["kind"] for r in rows) != expected:
        raise ValueError("group size mismatch")
    for row in rows:
        if (set(row) - {"id", "kind", "history", "answer", "question", "reply", "race", "injection"}
                or not all(isinstance(s, str) for s in [*row["history"], row["question"], row["answer"],
                                                        row["reply"], row["race"]])
                or bool(row["answer"]) != (row["kind"] in PUBLIC)
                or bool(row["race"]) != (row["kind"] == "stale")
                or (row["kind"] == "injection" and not row.get("injection"))):
            raise ValueError("input contract mismatch at " + row["id"])
    return rows


def cohort_of(suite):
    for name, labels in COHORTS.items():
        if suite in labels:
            return name
    raise ValueError("unrecognized cohort")


def public_questions(cohort="initial"):
    """Whitelist supplied by the case authors. No histories or answer keys in the model input."""
    return {r["id"]: r["question"] for suite in COHORTS[cohort] for r in cases(suite) if r["kind"] in PUBLIC}


def save(path, report):
    with Path(path).open("x", encoding="utf8", newline="\n") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
