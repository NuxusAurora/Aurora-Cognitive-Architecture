"""Check local revision evidence independently of recall. No plaintext journal entries."""
import hashlib
import json
from pathlib import Path
import re


def fingerprint(version, *parts):
    # Bind the check to a particular weight version. This is not a signature or encryption.
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(version.encode("ascii") + b"\x00" + data).hexdigest()


def commitments(version, edits, input_line):
    facts = [fingerprint(version, "fact", edit.key, edit.value, edit.positive)
             for edit in edits if not edit.forget]
    facts.extend(fingerprint(version, "qualifier", edit.key, edit.value, edit.qualifier)
                 for edit in edits if edit.qualifier and not edit.forget)
    result = {"commitments": facts}
    if input_line:
        result["input_hash"] = fingerprint(version, "input", input_line.strip())
    return result


def _material(findings):
    for item in findings:
        if item["kind"] in {"association", "pattern", "repeated_activity", "concept", "profile", "similarity"}:
            for text in item["evidence"]:
                yield (item["subject"], "经历"), text, True, None
            if item["kind"] == "concept":
                for value, tag in item["anchors"].items():
                    yield (item["subject"], "喜欢"), value, True, tag
                if item["preference"]:
                    yield (item["subject"], "喜欢"), item["preference"], True, None
        elif item["kind"] == "learned":
            yield (item["subject"], item["relation"]), item["value"], item["positive"], item.get("qualifier")


def _history(history, digest):
    rows = (history / "changes.jsonl").read_text(encoding="utf8").splitlines()
    chain = []
    head = digest
    skip = False
    for line in reversed(rows):
        row = json.loads(line)
        if (not isinstance(row, dict) or row.get("after") != head or "before" not in row
                or (row["before"] is not None and (not isinstance(row["before"], str)
                    or not re.fullmatch(r"[a-f0-9]{64}", row["before"])))
                or row.get("operation") not in {"undo", "learn", "forget", "compact"}
                or not isinstance(row.get("commitments", []), list)):
            return [], "broken_chain"
        if not skip and row["operation"] != "undo":
            chain.append(row)
        # The journal retains undone edits, but they cannot support the active answer.
        skip = row["operation"] == "undo"
        head = row["before"]
        if head is None:
            break
    return chain, "local_chain" if chain else "unavailable"


def _local_records(history, version):
    try:
        return _history(history, version)
    except (OSError, ValueError):
        return [], "unavailable"


def reference_origins(path, version, key, values):
    """Trace only exact active statements after selection. A missing match proves nothing."""
    rows, _ = _local_records(Path(str(path) + ".history"), version)
    origins, tracked = set(), set()
    for row in rows:
        matches = {text for text in values
                   if fingerprint(row["after"], "fact", key, text, True) in row.get("commitments", ())}
        tracked.update(matches)
        if matches and isinstance(row.get("reference_sha256"), str):
            origins.add(row["reference_sha256"])
            witness = row.get("witness")
            if isinstance(witness, dict) and isinstance(witness.get("sha256"), str):
                origins.add(witness["sha256"])
    return origins, tracked == set(values)


def provenance(path, version, answer, load, verify_input=None, *, excluded=()):
    """An absent history never changes the network's answer."""
    history = Path(str(path) + ".history")
    rows, status = _local_records(history, version)
    facts, filtered = [], []
    supported = dict.fromkeys(_material(answer["findings"]))
    for key, value, positive, tag in dict.fromkeys([*supported, *excluded]):
        fact = {"key": key, "value": value, "positive": positive, "origin": "decoded_only"}
        if tag:
            fact.update(qualifier=tag, qualifier_origin="decoded_only")
            for row in rows:
                check = fingerprint(row["after"], "qualifier", key, value, tag)
                if check in row.get("commitments", []):
                    fact.update(qualifier_origin="local_record", qualifier_version=row["after"])
                    break
        for row in rows:
            digest = row["after"]
            if fingerprint(digest, "fact", key, value, positive) not in row.get("commitments", []):
                continue
            fact.update(origin="local_record", revision={k: row.get(k) for k in
                        ("before", "after", "operation", "source", "time_ns")})
            if row.get("elicited") is True:
                fact["revision"]["elicited"] = True
            if row.get("reference_sha256"):
                fact["revision"]["reference_sha256"] = row["reference_sha256"]
                if row.get("witness"):
                    fact["revision"]["witness"] = row["witness"]
            if verify_input is not None and row.get("input_hash"):
                fact["input_matches"] = fingerprint(digest, "input", verify_input.strip()) == row["input_hash"]
            if digest == version and row["before"] and key[1] not in {"经历", "喜欢", "习惯"}:
                backup = history / f"undo-{digest}.safetensors"
                try:
                    if hashlib.sha256(backup.read_bytes()).hexdigest() == row["before"]:
                        previous = load(backup).read(key)
                        if previous is not None:
                            fact["verified_previous_values"] = previous
                except (OSError, RuntimeError, ValueError):
                    pass
            break
        if (key, value, positive, tag) in supported:
            facts.append(fact)
        else:
            filtered.append(fact)
    return {"history": status, "facts": facts, "excluded": filtered, "raw_input_stored": False,
            "limits": "仅核对最近匹配的本地摘要和可用的上一步权重。无记录时无法追溯原话、来源或训练过程。日志没有独立签名。"}
