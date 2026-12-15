"""Canonical subject-bound format for demonstrations and undirected expression pairs."""

from dataclasses import dataclass
import json
import unicodedata

from .domain import clean
from .evidence import fingerprint
from .service_records import Change


ACTIONS = {"status": "进度", "next": "下一步", "brief": "简短", "detail": "详细", "other": "无关"}


def expression(text):
    """Keep negation, word order and internal punctuation. No vocabulary of paraphrases."""
    line = clean(unicodedata.normalize("NFKC", text).casefold())
    if (not line or len(line) > 120 or line.startswith("/")
            or any(unicodedata.category(ch).startswith("C") for ch in line)):
        raise ValueError("请给出不超过 120 字的单句表达，不能使用命令。")
    return line


@dataclass(frozen=True)
class Signal:
    text: str
    action: str = ""
    partner: str = ""

    def change(self, identity):
        a = expression(self.text)
        if self.partner and not self.action:
            terms = sorted((a, expression(self.partner)))
            if terms[0] == terms[1]:
                raise ValueError("这两句已经是相同表达。")
        elif self.action in ACTIONS and not self.partner:
            terms = [a]
        else:
            raise ValueError("请选择一个受支持的反馈或提供另一种说法。")
        scope = fingerprint(identity, "meaning-v1", *terms)
        value = json.dumps([self.action, *terms], ensure_ascii=False, separators=(",", ":"))
        return Change("meaning", scope, value)

    @classmethod
    def read(cls, identity, record):
        try:
            action, *terms = json.loads(record.value)
            if not all(isinstance(v, str) for v in [action, *terms]) or len(terms) not in (1, 2):
                raise ValueError
            item = cls(terms[0], action, terms[1] if len(terms) == 2 else "")
            change = item.change(identity)
            if (record.kind != "meaning" or not record.positive or record.evidence
                    or record.value != change.value or record.scope != change.scope):
                raise ValueError
            return item
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("无法核验表达反馈，已停止学习。") from exc
