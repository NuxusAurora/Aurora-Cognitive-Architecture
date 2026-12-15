"""Bounded, read-only summaries. The journal is never a source of answers."""
from datetime import datetime, timezone
from hashlib import sha256
import json


def digest(path):
    if path.is_symlink():
        raise ValueError("请直接选择实际的权重文件。")
    if not path.exists():
        return None
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            checksum.update(block)
    return checksum.hexdigest()


def history(path, version, limit=24):
    """Follow only a contiguous tail anchored at the observed file digest."""
    if not version:
        return []
    folder = path.with_name(path.name + ".history")
    journal = folder / "changes.jsonl"
    if folder.is_symlink() or journal.is_symlink():
        return []
    rows = []
    try:
        with journal.open("rb") as reader:
            offset = max(0, reader.seek(0, 2) - 262144)
            reader.seek(offset)
            lines = reader.read(262144).splitlines()
        for line in reversed(lines[1 if offset else 0:]):
            item = json.loads(line)
            if not isinstance(item, dict) or item.get("after") != version:
                break
            source = item.get("source")
            if not isinstance(source, str) or not isinstance(item.get("before"), (str, type(None))):
                break
            when = datetime.fromtimestamp(item["time_ns"] / 1e9, timezone.utc)
            rows.append({"time": when.isoformat(), "source": source[:80],
                         "operation": "initial" if item.get("initial") else item["operation"],
                         "version": version, "format": item.get("format"),
                         "fields": [k[1] for k in item.get("fields", []) if isinstance(k, list) and len(k) == 2][:16]})
            version = item["before"]
            if len(rows) == limit or version is None:
                break
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        pass
    return rows
