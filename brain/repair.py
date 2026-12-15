"""Subject-private observations of a failed interpretation and the next user choice."""
from dataclasses import dataclass, replace
import json

from .evidence import fingerprint
from .interaction import Trial, WINDOW, assess
from .meaning_signal import ACTIONS, expression
from .service_records import Change


DAY = 86_400_000_000  # UTC microseconds
OUTCOMES = frozenset(ACTIONS) - {"other"}


@dataclass(frozen=True)
class Repair:
    text: str
    action: str
    encoder: str
    parent: int | None = None
    response: str = ""
    response_parent: int | None = None

    def change(self, identity):
        term = expression(self.text)
        response = expression(self.response) if self.response else ""
        sources = [n for n in (self.parent, self.response_parent) if n is not None]
        if (self.action not in OUTCOMES | {"reject", "mistake"} or not isinstance(self.encoder, str)
                or self.action == "mistake" and len(sources) != 1
                or self.action == "reject" and sources
                or self.action not in OUTCOMES and response
                or response == term or self.response_parent is not None and not response and self.action != "mistake"
                or not self.encoder.isascii() or not self.encoder.isprintable() or not 1 <= len(self.encoder) <= 192
                or any(type(n) is not int or n < 1 for n in sources)):
            raise ValueError("无法记录这次互动。")
        scope = fingerprint(identity, "repair-v1", term)
        parts = [term, self.action, self.encoder]
        if response or self.response_parent is not None:
            scope = fingerprint(identity, "repair-v2", term, response)
            parts.extend((self.parent, response, self.response_parent))
        value = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
        return Change("repair", scope, value, positive=self.action in OUTCOMES,
                      evidence=tuple(dict.fromkeys(sources)))

    @classmethod
    def read(cls, identity, row):
        try:
            parts = json.loads(row.value)
            if len(parts) == 3:
                parent, = row.evidence or (None,)
                item = cls(*parts, parent)
            else:
                item = cls(*parts)
            expected = item.change(identity)
            if (row.kind, row.scope, row.value, row.positive, row.evidence) != (
                    expected.kind, expected.scope, expected.value, expected.positive, expected.evidence):
                raise ValueError
            return item
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("无法核验互动来源，已停止学习。") from exc


def validate_repair(profile, change, occurred, now):
    """Check at the writer, against the same version as the pending prediction."""
    item = Repair.read(profile.identity, change)
    if type(now) is not int or occurred != now or now < 0:
        raise ValueError("互动需要当前时间，不支持补录。")
    found = item.parent is None
    response_found = item.response_parent is None
    for row in profile.select("repair"):
        if row.recorded > now:
            raise ValueError("互动时间倒退，未记录。")
        if not row.value:
            continue
        previous = Repair.read(profile.identity, row)
        age = now // DAY - row.recorded // DAY
        if (previous.text == item.text and (not row.positive or
                not age and previous.action == item.action and previous.encoder == item.encoder)):
            raise ValueError("相同的选择已记录或被拒绝。")
        if (row.positive and 0 <= age < WINDOW
                and (age > 0 or item.action == "mistake")
                and previous.encoder == item.encoder):
            found |= row.number == item.parent
            response_found |= row.number == item.response_parent and bool(previous.response)
    if not (found and response_found):
        raise ValueError("找不到可用的先前预测依据。")


def assessments(profile, encoder, today, *, excluded=(), confirmed=None, resolved=False):
    trials = []
    refused = set()
    for row in profile.select("repair"):
        if not row.value:
            continue
        item = Repair.read(profile.identity, row)
        if not row.positive:
            refused.add(item.text)
        elif item.encoder == encoder:
            text, parent = (item.response, item.response_parent) if resolved else (item.text, item.parent)
            if not text or confirmed and confirmed.get(text, item.action) != item.action:
                continue
            trials.append(Trial(row.number, row.recorded // DAY, text, item.action, parent))
    checked = assess(trials, today, excluded=refused.union(excluded))
    return replace(checked, conflicts=checked.conflicts.union(refused))


def objections(profile, encoder, today, excluded, *, resolved=False):
    """Only an explicit mistake with its original reference can affect another cue."""
    for row in profile.select("repair"):
        if not row.positive and row.value and 0 <= today - row.recorded // DAY < WINDOW:
            item = Repair.read(profile.identity, row)
            reference = item.response_parent if resolved else item.parent
            if reference and item.action == "mistake" and item.encoder == encoder and item.text not in excluded:
                yield row.number, item.text, reference
