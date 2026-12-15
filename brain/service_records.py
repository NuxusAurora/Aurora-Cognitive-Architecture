"""Immutable user decisions. Only the learned fields are an input to selection."""
from dataclasses import dataclass, replace
import json
import re

from .preferences import DECISIONS, LEARNER, RECEIPTS, SERVICE_KEYS
from .evidence import fingerprint


SCOPES = ("style", "progress", "habits", "profile")
KINDS = {"style", "progress", "choice", "habit", "profile", "meaning", "repair"}
OPTIONS = {"summary": "改动摘要", "failures": "失败项"}
STYLES = {"brief": "简短回答", "detail": "详细回答"}


def _pack(parts):
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class Change:
    kind: str
    scope: str
    value: str
    positive: bool = True
    forget: bool = False
    evidence: tuple = ()


def profile_slot(identity, key, value):
    # The existing fields remain the sole source of personal values. A digest
    # ties a revision to its actual decoded value without retaining a second copy.
    slot = "/".join(key) + "/"
    if value and key[1] in {"经历", "喜欢", "习惯"}:
        slot += fingerprint(identity, "slot", key, value)
    return slot


def profile_changes(identity, edits):
    return tuple(Change("profile", profile_slot(identity, edit.key, edit.value),
                        "" if edit.forget else fingerprint(identity, "content", edit.key, edit.value, edit.positive),
                        edit.positive, edit.forget) for edit in edits)


@dataclass(frozen=True)
class Record:
    number: int
    kind: str
    scope: str
    value: str
    positive: bool
    occurred: int | None
    recorded: int
    source: str
    replaces: tuple = ()
    evidence: tuple = ()

    def __post_init__(self):
        if (type(self.number) is not int or self.number < 1 or self.kind not in KINDS
                or not isinstance(self.scope, str) or len(self.scope) > 80
                or not isinstance(self.value, str) or not isinstance(self.source, str) or not self.source.strip()
                or type(self.positive) is not bool or type(self.recorded) is not int
                or (self.occurred is not None and type(self.occurred) is not int)
                or any(type(n) is not int or not 0 < n < self.number for n in self.replaces + self.evidence)
                or (self.kind == "style" and self.value not in (*STYLES, ""))
                or (self.kind == "meaning" and (not re.fullmatch("[0-9a-f]{64}", self.scope)
                                                or self.evidence or self.positive != bool(self.value)))
                or (self.kind == "repair" and (not re.fullmatch("[0-9a-f]{64}", self.scope)
                                               or self.recorded != self.occurred or self.recorded < 0
                                               or len(self.evidence) > (2 if self.positive else int(bool(self.value)))))
                or (self.kind in {"choice", "habit"} and self.scope not in OPTIONS)
                or (not self.value and self.positive)):
            raise ValueError("无效的服务经历。")

    def field(self):
        return _pack([self.number, self.kind, self.scope, self.value, self.occurred,
                      self.recorded, self.source, self.replaces, self.evidence]), self.positive

    @classmethod
    def decode(cls, text, positive):
        number, kind, scope, value, occurred, recorded, source, replaces, evidence = json.loads(text)
        return cls(number, kind, scope, value, positive, occurred, recorded, source, tuple(replaces), tuple(evidence))


def latest(rows):
    """Never break a time tie by insertion order. An explicit resolution can supersede a tie."""
    rows = tuple(rows)
    replaced = {n for row in rows for n in row.replaces}
    active = [row for row in rows if row.number not in replaced]
    last = max((row.occurred for row in active if row.occurred is not None), default=None)
    return tuple(row for row in active if row.occurred in (None, last))


def resolve(rows):
    candidates = latest(rows)
    conflict = len({(r.value, r.positive) for r in candidates}) > 1
    return (None if conflict or not candidates else candidates[-1]), conflict


@dataclass(frozen=True)
class Profile:
    identity: str
    sequence: int = 0
    records: tuple = ()
    receipts: tuple = ()

    def fields(self):
        return {LEARNER: [(f"{self.identity}/{self.sequence}", True)],
                DECISIONS: [record.field() for record in self.records],
                RECEIPTS: [(key + "/" + value, True) for key, value in self.receipts]}

    @classmethod
    def read(cls, model):
        if model is None or model.keys != SERVICE_KEYS:
            raise ValueError("请使用新的学习主体。旧权重仍可用原命令单独打开。")
        try:
            (header, valid), = model.read(LEARNER)
            identity, sequence = header.split("/")
            if not valid or not re.fullmatch("[0-9a-f]{32}", identity) or not sequence.isdecimal():
                raise ValueError
            records = tuple(Record.decode(*pair) for pair in model.read(DECISIONS))
            receipts = []
            for item, positive in model.read(RECEIPTS):
                if not positive or not re.fullmatch("[0-9a-f]{64}/[0-9a-f]{64}", item):
                    raise ValueError
                receipts.append(tuple(item.split("/")))
            ids = [record.number for record in records]
            if ids != sorted(set(ids)) or (ids and ids[-1] > int(sequence)) or len(dict(receipts)) != len(receipts):
                raise ValueError
            return cls(identity, int(sequence), records, tuple(receipts))
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("学习主体字段不完整，已停止读写。") from exc

    def select(self, kind, scope=None):
        return tuple(r for r in self.records if r.kind == kind and (scope is None or r.scope == scope))

    def profile_evidence(self, findings):
        result = []
        for item in findings:
            if item["kind"] != "learned":
                continue
            key, value, sign = (item["subject"], item["relation"]), item["value"], item["positive"]
            scope = profile_slot(self.identity, key, value)
            digest = fingerprint(self.identity, "content", key, value, sign)
            matches = [r.number for r in self.select("profile", scope) if r.value == digest]
            if matches:
                result.append(matches[-1])
        return tuple(result)

    def apply(self, changes, occurred, now, source, *, receipt=None, resolve_conflict=False):
        """Times are UTC microseconds. A removal leaves a cutoff, never the deleted content."""
        records = list(self.records)
        serial = self.sequence
        for change in changes:
            same = [r for r in records if (r.kind, r.scope) == (change.kind, change.scope)]
            if change.kind == "profile":
                if change.forget and change.scope.endswith("/"):
                    same = [r for r in records if r.kind == change.kind and r.scope.startswith(change.scope)]
                header = change.scope.rsplit("/", 1)[0] + "/"
                cutoffs = [r for r in records if r.kind == "profile" and r.scope == header and not r.value]
                if occurred is None or any(r.occurred > occurred for r in [*same, *cutoffs]):
                    raise ValueError("普通个人字段不接受时间不明或更早的改写。请核对当前记录。")
                if (not change.forget and any(r.occurred == occurred and r.value != change.value
                                              for r in [*same, *cutoffs])):
                    raise ValueError("同一时刻的个人字段有冲突，未改写原值。")
            prior = latest(same)
            if change.forget:
                choices = [r for r in records if change.kind == "habit"
                           and r.kind == "choice" and r.scope == change.scope]
                if not any(r.value for r in same) and not choices:
                    continue
                if occurred is None or any(r.occurred is not None and r.occurred > occurred for r in same + choices):
                    raise ValueError("不能用时间不明或迟到的指令移除当前记录。")
                if change.value and any(r.value and r.value != change.value for r in prior):
                    raise ValueError("当前生效的内容与遗忘请求不一致，请核对范围。")
                records = [r for r in records if r not in same and r not in choices]
            revisions = ()
            if change.kind not in {"choice", "repair"} and not (change.kind == "profile" and "/经历/" in change.scope):
                revisions = tuple(r.number for r in prior if resolve_conflict or (
                    occurred is not None and r.occurred is not None and r.occurred < occurred))
            if change.kind == "habit":
                # A briefing has only one first section. A new positive decision
                # replaces prior orders. Rejecting an unrelated option does not.
                if change.forget:
                    # An earlier decision may have arrived *after* the now
                    # erased one. Preserve its superseded ID, never the value.
                    cutoff = max((r.occurred for r in same if r.positive and r.occurred is not None), default=None)
                    older = {r.number for r in records if r.kind == "habit" and r.positive
                             and cutoff is not None and r.occurred is not None and r.occurred <= cutoff}
                    revisions = tuple(sorted(older.union(revisions, *(r.replaces for r in same))))
                elif change.positive and any(r.kind == "habit" and not r.value and (
                        occurred is None or r.occurred is None or occurred <= r.occurred) for r in records):
                    raise ValueError("无法核验已经遗忘的简报顺序。请明确说明现在的选择。")
                if change.positive and not change.forget and occurred is not None:
                    revisions += tuple(r.number for r in records if r.kind == "habit" and r.positive
                                       and r.scope != change.scope and r.occurred is not None
                                       and r.occurred < occurred)
            serial += 1
            records.append(Record(serial, change.kind, change.scope, "" if change.forget else change.value,
                                  change.positive and not change.forget, occurred, now, source,
                                  revisions, change.evidence))
        receipts = self.receipts + ((receipt,) if receipt else ())
        return replace(self, records=tuple(records), sequence=serial, receipts=receipts)
