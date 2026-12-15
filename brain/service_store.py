"""One CAS writer for v4. The disk journal can verify an answer, never supply one."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import re
from uuid import uuid4

from .evidence import commitments, fingerprint, _local_records
from .learning import learn, recover
from .live_weights import LiveWeights, _digest, _writer
from .preferences import DECISIONS
from .service_records import Profile, SCOPES, profile_changes
from .weights import load_weights, staged_bytes, weight_bytes


@dataclass(frozen=True)
class Snapshot:
    model: object
    profile: Profile
    version: str


class ServiceStore(LiveWeights):
    """A pinned learner and, optionally, a verified external identity lease."""

    def __init__(self, path, source, *, lease=None, read_only=False):
        super().__init__(path, source)
        self.identity = None
        self.lease = lease
        self.read_only = read_only
        self.marker = self.history / "publishing.json"

    def _stage(self, data, *, backup=False):
        # Reserved private namespace. A killed process cannot leave anonymous
        # candidates next to the portable weight file.
        return staged_bytes(self.history, data, prefix=".aca-stage-")

    def _prepare(self, before, after, line):
        # One commit point: the replacement of the main weight file. If killed while
        # appending, recover only the exact prepared suffix, never an unrelated log.
        start = self.journal.stat().st_size if self.journal.exists() else 0
        data = json.dumps([before, after, start, line.decode()], ensure_ascii=False).encode()
        with self._stage(data) as temp:
            temp.replace(self.marker)

    def _repair(self, version):
        if not self.marker.exists():
            return
        try:
            before, after, start, line = json.loads(self.marker.read_bytes())
            record = json.loads(line)
        except (TypeError, ValueError) as exc:
            raise ValueError("未完成的写入记录不完整，已停止恢复。") from exc
        if (type(start) is not int or start < 0 or not isinstance(record, dict)
                or not isinstance(line, str) or not line.endswith("\n") or line.count("\n") != 1
                or record.get("format") != "aca-content-v4" or record.get("operation") not in ("learn", "forget", "undo")
                or "before" not in record or record["before"] != before or record.get("after") != after
                or not isinstance(after, str) or not re.fullmatch("[a-f0-9]{64}", after)
                or before is not None and (not isinstance(before, str) or not re.fullmatch("[a-f0-9]{64}", before))
                or before == after or version not in (before, after)):
            raise ValueError("未完成的写入与当前版本不符，已停止恢复。")
        if self.journal.exists():
            with self.journal.open("r+b") as log:
                if log.seek(0, 2) < start:
                    raise ValueError("更新历史不完整。")
                log.seek(start)
                tail = log.read()
                if not line.encode().startswith(tail) or (version == after and tail != line.encode()):
                    raise ValueError("更新历史与候选不匹配。")
                if version == before:
                    log.truncate(start)
        elif start or version == after:
            raise ValueError("更新历史不完整。")
        if version == before:
            self._backup(after).unlink(missing_ok=True)
        elif before:
            self._backup(before).unlink(missing_ok=True)
        self.marker.unlink()

    def _head(self):
        if not self.journal.exists():
            return {}
        with self.journal.open("rb") as log:
            last = None
            for last in log:
                pass
        record = json.loads(last) if last is not None else {}
        if not isinstance(record, dict):
            raise ValueError("学习历史格式不完整。")
        return record

    def _check(self, profile):
        if self.identity is not None and profile.identity != self.identity:
            raise ValueError("学习主体已更换，请重新打开会话。")
        if self.lease:
            self.lease.check(self, profile.identity)

    @contextmanager
    def locked(self):
        if self.read_only:
            raise ValueError("此学习主体只读。")
        if any(p.is_symlink() for p in (self.path, self.history, self.journal, self.marker, self.history / "write.lock")):
            raise ValueError("请直接指定学习主体实际路径。")
        with _writer(self.history):
            old = self._current_bytes()
            version = _digest(old)
            self._repair(version)
            head = self._head()
            if head and (head.get("format") != "aca-content-v4" or head.get("after") != version):
                raise ValueError("学习权重与此处的写入历史不匹配。请用只读入口核对。")
            for file in self.history.glob(".aca-stage-*"):
                if re.fullmatch(r"\.aca-stage-[a-z0-9_]{8}", file.name) and file.is_file() and not file.is_symlink():
                    file.unlink()
            yield old

    def start(self, *, create=True):
        if self.read_only:
            model, _ = self.snapshot()
            profile = Profile.read(model)
            self._check(profile)
            self.identity = profile.identity
            return self.identity
        if not create and not self.path.is_file():
            raise ValueError("找不到已创建的学习主体。")
        with self.locked() as old:
            if old is None:
                if (not create or self.lease or self.identity or self.journal.exists() and self.journal.stat().st_size
                        or (self.history / "binding.json").exists()):
                    raise ValueError("原主体缺失，未自动创建或重置。")
                profile = Profile(uuid4().hex)
                model, report = learn(None, (), service=profile.fields())
                self._commit(None, model, profile, "learn", {**report, "initial": True})
            else:
                profile = Profile.read(self.read())
            self._check(profile)
            self.identity = profile.identity
            return self.identity

    def view(self):
        if not self.identity:
            raise ValueError("请先打开学习主体。")
        model, digest = self.snapshot()
        profile = Profile.read(model)
        self._check(profile)
        return Snapshot(model, profile, digest)

    def verify(self, snapshot):
        self._check(snapshot.profile)
        if self.path.is_symlink() or _digest(self._current_bytes()) != snapshot.version:
            raise ValueError("记忆已变化，未使用过期的答复。")

    def _commit(self, old, candidate, profile, operation, report, *, edits=(), text=None, added=()):
        data = weight_bytes(candidate)
        version = _digest(data)
        info = dict(report)
        insights = info.pop("insights", [])
        info.update(commitments(version, edits, text))
        info["commitments"].extend(fingerprint(version, "record", *row.field()) for row in added)
        info["events"] = [row.number for row in added]
        info["learner"] = profile.identity

        def validate(verified):
            if Profile.read(verified) != profile or recover(verified) != recover(candidate):
                raise ValueError("候选重载后内容不一致。")
            self._check(profile)

        try:
            entry = self._publish(old, data, operation, info, validate=validate, prepare=self._prepare)
        finally:
            self._repair(_digest(self._current_bytes()))
        if insights:
            entry["insights"] = insights
        return entry

    def submit(self, snapshot, text, now, *, changes=(), edits=(), occurred=None, request_id=None,
               resolve_conflict=False):
        """Commit at an exact version, including when several clients opened an empty learner."""
        if not (changes or edits):
            raise ValueError("没有可保存的个人陈述。")
        if self.lease:
            requested = {"habits" if c.kind in {"choice", "habit"} else c.kind for c in changes}
            if edits:
                requested.add("profile")
            if not requested.issubset(self.lease.scopes):
                raise ValueError("该内容不在授权的共享范围内。")
        receipt = None
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
                raise ValueError("需要非空的请求编号。")
            receipt = (fingerprint(snapshot.profile.identity, "request", request_id),
                       fingerprint(snapshot.profile.identity, "payload", text.strip()))
        with self.locked() as old:
            version = _digest(old)
            if snapshot.profile.identity != self.identity:
                raise ValueError("不能跨主体提交。")
            current = snapshot if version == snapshot.version else self.view()
            self._check(current.profile)
            if receipt:
                known = dict(current.profile.receipts).get(receipt[0])
                if known is not None:
                    if known != receipt[1]:
                        raise ValueError("请求编号已经用于其他内容。")
                    return {"duplicate": True, "before": version, "after": version}
            self.verify(snapshot)
            for change in changes:
                if change.kind == "meaning" and not change.forget:
                    from .meaning_signal import Signal
                    Signal.read(current.profile.identity, change)
                if change.kind == "repair" and not change.forget:
                    from .repair import validate_repair
                    validate_repair(current.profile, change, occurred, now)
            # An exact removal of a non-current value must not erase the
            # provenance stamp for the value we actually hold.
            if any(e.forget for e in edits):
                fields = recover(current.model)
                edits = tuple(e for e in edits if not e.forget or any(
                    not e.value or e.value == value for value, _ in fields[e.key]))
            updates = (*changes, *profile_changes(current.profile.identity, edits))
            profile = current.profile.apply(updates, occurred, now, self.source,
                                            receipt=receipt, resolve_conflict=resolve_conflict)
            no_effect = not edits and profile.records == current.profile.records
            if no_effect and not receipt:
                return None
            added = [r for r in profile.records if r.number > current.profile.sequence]
            if profile.sequence == current.profile.sequence:
                profile = replace(profile, sequence=profile.sequence + 1)
            forget = not no_effect and (any(c.forget for c in changes) or any(e.forget for e in edits))
            model, report = learn(current.model, edits, service=profile.fields(), rebuild=forget)
            if no_effect:
                # A request with an ID is consumed even if nothing matched. A
                # retry after a later assertion cannot remove the new record.
                report["receipt_only"] = True
            if edits and not changes and not any(edit.key in report["fields"] for edit in edits) and not receipt:
                return None
            return self._commit(old, model, profile, "forget" if forget else "learn", report,
                                edits=edits, text=text, added=added)

    def restore(self, snapshot):
        """Restore behavior, while advancing the serial and retaining retry receipts (no ABA)."""
        if self.lease:
            if set(self.lease.scopes) != set(SCOPES):
                raise ValueError("部分绑定不能回滚完整学习主体。")
        with self.locked() as old:
            self.verify(snapshot)
            if not self.journal.exists():
                raise ValueError("没有匹配的本地历史，不能撤销。")
            last = self._head()
            if (last.get("operation") not in {"learn", "forget"} or last.get("initial")
                    or last.get("after") != snapshot.version or last.get("learner") != self.identity):
                raise ValueError("没有可撤销的本地更新。")
            backup = self._backup(snapshot.version)
            if not backup.is_file() or _digest(backup.read_bytes()) != last.get("before"):
                raise ValueError("撤销文件校验失败。")
            prior = load_weights(backup)
            previous = Profile.read(prior)
            self._check(previous)
            if self.lease and any(previous.select(kind) != snapshot.profile.select(kind)
                                  for kind in ("meaning", "repair")):
                raise ValueError("表达反馈与互动记录未共享，请从独立学习会话撤销。")
            profile = replace(previous, sequence=snapshot.profile.sequence + 1, receipts=snapshot.profile.receipts)
            candidate, report = learn(prior, (), service=profile.fields())
            return self._commit(old, candidate, profile, "undo", {**report, "fields": last["fields"]})

    def sources(self, snapshot, numbers, *, verify_input=None):
        """Verify selected records after answering. A portable copy must not claim a timeline."""
        rows, status = _local_records(self.history, snapshot.version)
        facts = []
        for record in snapshot.profile.records:
            if record.number not in numbers:
                continue
            fact = {"id": record.number, "origin": "decoded_only", "occurred_us": record.occurred,
                    "recorded_us": record.recorded, "scope": record.scope, "positive": record.positive,
                    "kind": record.kind, "actor": "user", "confirmed": bool(record.kind == "habit" and record.evidence),
                    "replaces": list(record.replaces), "evidence": list(record.evidence)}
            for row in rows:
                if (row.get("learner") == snapshot.profile.identity and row.get("source") == record.source
                        and fingerprint(row["after"], "record", *record.field()) in row.get("commitments", [])):
                    fact.update(origin="local_record", source=record.source, version=row["after"])
                    if verify_input is not None:
                        fact["input_matches"] = fingerprint(row["after"], "input", verify_input.strip()) == row.get("input_hash")
                    break
            facts.append(fact)
        return {"history": status, "facts": facts, "field": DECISIONS}
