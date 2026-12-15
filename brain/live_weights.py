"""Transactional updates to one portable weight file. The journal is never a replay source."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import time

from .evidence import commitments
from .learning import blank_model, learn, recover
from .weights import load_weights, staged_bytes, weight_bytes


@contextmanager
def _writer(directory):
    """OS locks are released even if a writer crashes. Readers only open the active file."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "write.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _digest(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


class LiveWeights:
    """One writer at a time, including across chat processes sharing a destination."""

    def __init__(self, path, source):
        if not source.strip():
            raise ValueError("学习会话需要来源名称。")
        self.path = Path(path).absolute()
        self.source = source.strip()
        self.history = self.path.with_name(self.path.name + ".history")
        self.journal = self.history / "changes.jsonl"

    def read(self):
        if self.path.is_symlink():
            raise ValueError("请直接指定实际的权重文件。")
        return load_weights(self.path) if self.path.exists() else None

    def snapshot(self):
        """Bind a pending question to the bytes it was inferred from. No reader-side writes."""
        if self.path.is_symlink():
            raise ValueError("请直接指定实际的权重文件。")
        before = self._current_bytes()
        model = self.read()
        if self._current_bytes() != before or (model is None) != (before is None):
            raise ValueError("读取时记忆已变化，请重新求证。")
        return model, _digest(before)

    def _current_bytes(self):
        return self.path.read_bytes() if self.path.exists() else None

    def _backup(self, digest):
        return self.history / f"undo-{digest}.safetensors"

    def update(self, edits, *, expected=None, compact=False, input_line=None, elicited=False,
               reference_sha256=None, witness=None, validate=None):
        if compact and edits:
            raise ValueError("压缩时不能同时修改记忆。")
        if elicited and (not expected or len(edits) != 1 or edits[0].forget or not input_line):
            raise ValueError("求证答复需要原问题版本和一条明确回答。")
        if reference_sha256 is not None and (not expected or not re.fullmatch("[0-9a-f]{64}", reference_sha256)
                or input_line or elicited or not validate or not edits or any(edit.forget for edit in edits)):
            raise ValueError("参考记忆更新需要完整的来源版本和复验。")
        if witness is not None:
            if (not reference_sha256 or not isinstance(witness, dict) or set(witness) != {"sha256", "source"}
                    or not isinstance(witness["source"], str) or not witness["source"].strip()
                    or not isinstance(witness["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", witness["sha256"])
                    or witness["sha256"] in {reference_sha256, expected}):
                raise ValueError("交叉复核需要两份不同的参考及完整的来源版本。")
        with _writer(self.history):
            old = self._current_bytes()
            if expected is not None and _digest(old) != expected:
                if reference_sha256:
                    raise ValueError("求证期间当前记忆已变化，未保存本轮结果。")
                if elicited:
                    raise ValueError("提问后记忆已变化，未保存短答。请重新求证。")
                raise ValueError("上一条记忆已发生变化，请完整说明要更正的字段。")
            current = self.read()
            candidate, report = learn(current, edits, compact=compact)
            if candidate is None:
                return None
            data = weight_bytes(candidate)
            operation = "forget" if any(edit.forget for edit in edits) else "learn"
            if compact:
                if len(data) >= len(old):
                    return None
                operation = "compact"
                report.update(old_bytes=len(old), new_bytes=len(data))
            # Personal evidence belongs only in the local reply, never in the journal.
            insights = report.pop("insights", [])
            if not compact:
                report.update(commitments(_digest(data), edits, input_line))
            if elicited:
                report["elicited"] = True
            if reference_sha256:
                report["reference_sha256"] = reference_sha256
            if witness:
                report["witness"] = dict(witness)
            entry = self._publish(old, data, operation, report, validate=validate)
            return {**entry, "insights": insights} if insights else entry

    def undo(self):
        with _writer(self.history):
            old = self._current_bytes()
            if old is None or not self.journal.is_file():
                raise ValueError("没有可撤销的本地更新。")
            if self.read().format == "aca-content-v4":
                raise ValueError("请在 --personalize 会话内撤销学习主体更新。")
            with self.journal.open("rb") as log:
                last = None
                for line in log:
                    if line.strip():
                        last = line
            record = json.loads(last) if last else {}
            if (not isinstance(record, dict) or "before" not in record or "fields" not in record
                    or record.get("after") != _digest(old) or record.get("operation") not in {"learn", "forget", "compact"}):
                raise ValueError("没有与当前权重匹配的可撤销更新。")
            if record["before"] is None:
                # Revert the first write to a verified empty network, not a missing file.
                data = weight_bytes(blank_model())
            else:
                data = self._backup(record["after"]).read_bytes()
                if _digest(data) != record["before"]:
                    raise ValueError("回滚权重校验失败，已取消撤销。")
            return self._publish(old, data, "undo", {"fields": record["fields"]})

    def _stage(self, data, *, backup=False):
        return staged_bytes(self.history if backup else self.path.parent, data)

    def _publish(self, old, data, operation, report, *, validate=None, prepare=None):
        before, after = _digest(old), _digest(data)
        entry = {"time_ns": time.time_ns(), "source": self.source,
                 "before": before, "after": after, "operation": operation, **report}
        with self._stage(data) as pending:
            if pending.read_bytes() != data:
                raise ValueError("写入校验失败，保留原权重。")
            verified = load_weights(pending)
            recover(verified)
            if validate:
                validate(verified)
            entry["format"] = verified.format
            if self.path.is_symlink() or self._current_bytes() != old:
                raise ValueError("学习期间权重已被其他程序更改，请再试一次。")
            line = (json.dumps(entry, ensure_ascii=False) + "\n").encode()
            if prepare:
                prepare(before, after, line)
            backup = self._backup(after) if old is not None and operation != "undo" else None
            if backup is not None:
                with self._stage(old, backup=True) as snapshot:
                    os.replace(snapshot, backup)
            try:
                with self.journal.open("a+b") as log:
                    start = log.tell()
                    try:
                        log.write(line)
                        log.flush()
                        os.fsync(log.fileno())
                        os.replace(pending, self.path)
                    except BaseException:
                        log.truncate(start)
                        raise
            except BaseException:
                if backup is not None:
                    backup.unlink(missing_ok=True)
                raise
        if before:
            # Retain a single rollback step. Never delete the active file on cleanup failure.
            try:
                self._backup(before).unlink(missing_ok=True)
            except OSError:
                entry["cleanup_pending"] = True
        return entry
