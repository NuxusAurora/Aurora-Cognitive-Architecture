"""Conservative, opt-in Chinese question resolution. No values or episode access."""
from dataclasses import dataclass
import re

from .domain import Question, clean, entity, parse_question
from .intent import FIELD_WORDS, relation_keys, subject_key


@dataclass(frozen=True)
class Clarification:
    """Preserve the known parts of one question, including a named preference object."""
    subject: str | None = None
    relation: str | None = None
    target: str = ""

    def complete(self, text, subjects, relations):
        """Only a complete known name or field can fill the missing slot."""
        item = clean(text)
        if self.relation:
            name = entity(item)
            if name not in subjects:
                replacement = re.fullmatch(r"(?:换成|改成|换作|改为)(.+)", item)
                if not replacement:
                    return None
                name = entity(replacement[1])
                if name not in subjects:
                    name = entity(replacement[1].removesuffix("吧"))
            if name in subjects:
                return Question(name, self.relation, self.target)
        if self.subject:
            fields = {r for r in relations if item == r or item in FIELD_WORDS.get(r, ())}
            if len(fields) == 1:
                return Question(self.subject, fields.pop())
        return None


_QUOTE = re.compile(r'[「“"]([^」”"]+)[」”"]')
_REPORT = re.compile(r"询问|打听|确认|了解|想知道|问的是|求证|查|问|(?:说|转述)[，,：:]")
_ALTERNATIVES = re.compile(r"或(?!反感|好感|不喜欢)|还是(?!喜欢|讨厌|不喜欢)|可能是|未定|没定|待定|二选一|如果|假如|倘若")
_PRONOUN = re.compile(r"他|她|谁|这位|那位|这个人|那个人|那人|对方|此人|接班人")
_ATTRIBUTION = re.compile(r"(?:问|提|托|转述)的$|等(?:着)?(?:回复|回话|回信|答复)$")
_REPEAT = re.compile(r"(?:请|麻烦)?(?:念|说|读|写)(?:一下|出来|一遍)")
_AFTER_NAME = re.compile(r"(?=呢$|出任务|出勤|喊哪|喊什|上班|坐班|打卡|报到|接通|执勤|值守)")

# A topic such as a radio or going to work doesn't by itself determine the field.
_CODE = re.compile(r"代号|呼号|代称|别称|行动编号|暗号|化名|花名|(?<!识)别名|识别名称|联络称谓")
_COMMUNICATION = re.compile(r"对讲|频道|电台|无线电|呼叫|通讯|联络|通联|专线|对外|出勤|出任务|真名|本名")
_NAMING = re.compile(r"称呼|称谓|名字|怎么叫|叫什|叫啥|喊|识别名|哪几个字")
_STATION = re.compile(r"驻地|驻点|常驻|驻守|驻扎|驻在|基地|营区|岗点|岗亭|工作地点|工作地址|办公地点"
                      r"|工作(?:的地方|位置)|(?:哪里|哪儿|何处|什么地方)工作")
_DUTY = re.compile(r"上班|坐班|当班|值班|办公|执勤|值守|交班|换班")
_PLACE = re.compile(r"哪里|哪儿|何处|位置|地点|地方|哪一?处|哪站|哪边|在哪$")
_OTHER_ATTRIBUTE = re.compile(r"电话|号码|工号|生日|籍贯|年龄|时间|几点|日期|多少|几[个名]人|颜色|邮编|人数")
_POLAR = re.compile(r"(?:喜不喜欢|喜欢不喜欢|爱不爱玩|喜欢还是讨厌|讨厌还是喜欢|(?:是否|是不是)(?:还)?喜欢"
                    r"|(?:爱玩|讨厌|偏爱|喜爱)(?=.+吗$))"
                    r"(.+?)(?:吗|呢)?$")
_INTEREST = re.compile(r"对(.+?)(?:感兴趣|有兴趣|有没有兴趣|感不感兴趣)(?:吗|呢)?$")


def is_preference_question(text):
    """A binary choice is a question even when the sender omits punctuation."""
    return bool(_POLAR.search(clean(text)))


def _preference_focus(line, parsed):
    """Keep the object out of name matching, even when it has its own category record."""
    match = _POLAR.search(line) or _INTEREST.search(line)
    if match:
        focus, target = entity(line[:match.start()]), match[1]
    elif parsed and parsed.relation == "喜欢":
        focus, target = parsed.subject, parsed.target
    else:
        return line, ""
    if target.startswith(("什么", "哪些", "哪个", "哪种", "哪款", "哪一", "和不喜欢", "或不喜欢")):
        target = ""
    return focus, clean(target)


def _fields(text, relations):
    explicit = {r for r in relations if r in text}
    if _OTHER_ATTRIBUTE.search(text):
        return {r for r in explicit if _OTHER_ATTRIBUTE.search(r)}
    # A general preference list cannot answer a question scoped to an unrelated category.
    scope = re.search(r"(?:喜欢|偏爱|讨厌)的([^，、]{1,10}?)(?:是|有|叫|在)", text)
    if scope and scope[1] not in {"游戏", "桌游", "作品", "东西", "事物"}:
        return set()
    # Reuse preference aliases without making bare location or device words sufficient.
    if "喜欢" in relations:
        explicit.update(relation_keys(text, ("喜欢",)))
        if "胃口" in text and re.search(r"游戏|桌游|作品", text):
            explicit.add("喜欢")
    if _CODE.search(text) or (_COMMUNICATION.search(text) and _NAMING.search(text)):
        explicit.add("代号")
    if _STATION.search(text) or (_DUTY.search(text) and _PLACE.search(text)):
        explicit.add("驻地")
    return explicit


def _clause(text, subjects):
    """A reporter may be known even when the person being asked about is not."""
    quotes = list(_QUOTE.finditer(text))
    if len(quotes) > 1:
        return None
    if quotes and re.search(r"问|述|说|写", text[:quotes[0].start()]):
        if re.search(r"[?？]", text[quotes[0].end():]):
            return None
        text = quotes[0][1]
    line = clean(text)
    parts = re.split(r"[?？]", line)
    if len(parts) > 1:
        if len(parts) != 2 or not (_ATTRIBUTION.search(parts[-1]) or _REPEAT.fullmatch(parts[-1])):
            return None
        return parts[0]
    if _ALTERNATIVES.search(line):
        return line
    before, _, after = line.rpartition("，")
    if before and _ATTRIBUTION.search(after):
        return before
    # Drop each reporting clause, stopping once we reach the requested field.
    # Otherwise a known intermediary may answer for a stranger in the inner question.
    start = 0
    for marker in _REPORT.finditer(line):
        prefix = line[start:marker.start()]
        if _fields(prefix, ("喜欢",)):
            break
        if any(s in prefix for s in subjects):
            start = marker.end()
    if start:
        return line[start:].lstrip("，,：: ")
    # Repeating a name in the final question identifies the target of an introduction.
    if before and any(s in before and s in after for s in subjects) and not _fields(before, ()):
        return after
    return line


def resolve_question(text, subjects, relations) -> Question | Clarification | None:
    """Select a key, request clarification, or abstain on an unsupported question."""
    line = _clause(text, subjects)
    if line is None:
        return Clarification()
    parsed = parse_question(line)
    fields = _fields(line, relations)
    if (parsed and parsed.subject in subjects and (parsed.association or parsed.relation == "类别")
            and not fields - {parsed.relation, "类别"}):
        return parsed

    field = next(iter(fields)) if len(fields) == 1 else None
    if field == "喜欢":
        line, target = _preference_focus(line, parsed)
    else:
        target = ""
    # Do not choose the only familiar member of a list containing unseen names.
    if (_ALTERNATIVES.search(line) and len(fields) <= 1) or any(
        re.search(r"(?:和|与|跟|、)" + re.escape(s) + "|" + re.escape(s) + r"(?:和|与|跟|、)", line)
        for s in subjects if s in line
    ):
        return Clarification(relation=field, target=target)
    named = _AFTER_NAME.sub(" ", line)
    subject = subject_key(named, subjects)
    if subject is None and named.startswith("当") and re.search(r"(?:值守|执勤|值班|上班)时", named):
        subject = subject_key(named[1:], subjects)
    # A failed boundary on a longer name must not expose a shorter name embedded in it.
    if subject and any(subject != s and subject in s and s in line for s in subjects):
        return None
    if subject is None:
        # A topic particle can introduce a short follow-up, but must never turn
        # a longer unfamiliar name into a direct fact about a known person.
        if line.startswith("那") and line.endswith("呢") and line[1:-1] in subjects:
            return Clarification(subject=line[1:-1])
        if (_PRONOUN.search(line) or sum(s in line for s in subjects) > 1
                or (field and line.startswith(("代号", "呼号", "驻地", "工作地点")))):
            return Clarification(relation=field, target=target)
        return None
    if len(fields) > 1 or (not fields and re.search(r"资料|介绍|情况|呢$", line)
                           and not _OTHER_ATTRIBUTE.search(line)):
        return Clarification(subject=subject)
    if field is not None:
        return Question(subject, field, target)
    return None
