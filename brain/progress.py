"""One verifiable next check from the user's reported test progress. No execution."""
from dataclasses import dataclass
import json
import re

from .domain import clean
from .service_records import Change, latest, resolve


_ITEM = r"[A-Za-z0-9\u4e00-\u9fff·_+./（）()\-]{1,32}?"
_TEST = r"(?:测试|测|验证|核验|检查|复测|跑|试)"
_FINISHED = r"(?:我们|我)?(?:刚才|刚|已(?:经)?|也|才|只|完成|做|都|目前|现在|后来|刚好|又|刚刚|倒是){0,5}"
_NOT = r"(?:还|仍|也|尚|暂时|目前|一直)*(?:没有|没|未)(?:有|做|进行|开始|来得及|完成)?"
_PREFIX = re.compile(r"^(?:在|对于)?(?:项目[：:]?)?[《「]?(" + _ITEM + r")[》」]?(?:这个)?项目(?:中|里|上|的)?[：:，, ]*")
_PENDING = (
    rf"({_ITEM})(?:的)?(?:测试)?{_NOT}{_TEST}(?:试|过|完|到)?",
    rf"{_NOT}{_TEST}(?:过|到)?({_ITEM})",
    rf"({_ITEM})(?:的)?(?:测试)?(?:还|仍)?待(?:测试|测|验证|检查|复测)",
)
_DONE = (
    rf"{_FINISHED}{_TEST}(?:试)?(?:了|过|完了?|完毕|好了?|结束了?)(?:一下)?({_ITEM})",
    rf"({_ITEM})(?:的)?{_FINISHED}{_TEST}(?:试)?(?:了|过了?|完了?|好了?|结束了?|完成了?|完毕了?|做完了?)",
    rf"({_ITEM})(?:的)?(?:我们|我)?(?:也|刚|都)?已(?:经)?{_TEST}(?:过|完|好)?",
    rf"{_FINISHED}(?:完成|做完|做|结束)了?({_ITEM})(?:的)?(?:测试|验证|检查|复测)",
    rf"({_ITEM})(?:的)?(?:测试|验证|复测){_FINISHED}(?:结束|完成|做完|跑完|完毕)了?",
)
_RESULT = re.compile(r"^(?:但|不过|可是|而|我(?:们)?|现在|目前|暂时|还|仍|正在|尚|这次|测试|最终|具体|实际|它的)*"
                     r"(?:(?:结果|报告|结论|数据|反馈|输出|成绩)(?:还|仍|尚|暂时|目前|依然|都|一直|并)*"
                     r"(?:(?:没有?|未|待)(?:出来?|回[来复传]?|发布|公布|返回|确认|收到|拿到|上报|给出|生成|确定)"
                     r"|未知|不(?:知道|清楚|确定)|(?:在|要|需要|得|正在)?等(?:待|一等|一下|一会儿?)?)|"
                     r"(?:等|等着|等待|得等|在等|要等|没有?(?:看到|拿到|收到|出|给出|看|得到|等到))"
                     r"(?:测试|验证|复测|最终|最后的?)?(?:结果|报告|结论|反馈|数据|输出)(?:出来)?了?)$")
_UNCERTAIN = re.compile(r"[?？“”「」\"'\n]|如果|假如|假设|也许|可能|听说|别人|朋友|同事|他|她|让你|别记|不要记|比如|未必|不确定|似乎|模拟|打算|计划|好像|预计|据说|密码|密钥|验证码|或者|还没确定|转述|说过|请你|不要保存")
_QUERY = re.compile(
    r"进度|测到哪|测试到哪|做到哪|上次.*(?:测|核对)|下一步|接下来|下一项|先(?:来|去|做|要|该|应|应该|需要|得|再|优先|从)*"
    r"(?:查|核|测|验|做|处理|检查|确认|看|跟进|跑|安排|补)|优先|还(?:没|欠|差|缺|需要|要)|待测|未测|"
    r"该(?:核对|检查|测|验证)|哪.*(?:核对|核查|核实|测|检查|确认)|核对哪|还有什么没")
_STATUS = re.compile(r"进度|测到哪|测试到哪|做到哪|目前.*情况|上次.*(?:做了|完成了|测了|测过)")


@dataclass(frozen=True)
class Progress:
    done: str
    item: str
    result_pending: bool

    def pack(self):
        return json.dumps([self.done, self.item, self.result_pending], ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def read(cls, value):
        try:
            done, item, pending = json.loads(value)
            if not (isinstance(done, str) and isinstance(item, str) and item and type(pending) is bool):
                raise ValueError
            return cls(done, item, pending)
        except (TypeError, ValueError) as exc:
            raise ValueError("进度记录无法核验。") from exc


def progress_terms(profile):
    """Project and test names stay out of ordinary queries and passive observations."""
    for row in profile.select("progress"):
        yield row.scope
        if row.value:
            progress = Progress.read(row.value)
            yield progress.done
            yield progress.item


def project(line):
    line = re.sub(r"^(?:我们|我|上次我们|今天我们|我们在|这次我们)(?=.{1,24}项目)", "", line)
    match = _PREFIX.match(line) or re.match(r"^项目[《「]?(" + _ITEM + r")[》」]?[：:，, ]+", line)
    return (match[1], line[match.end():]) if match else ("", line)


def _item(part, patterns):
    stripped = re.sub(r"^(?:我们|我|目前|上次|今天|昨天|现在|到现在|暂时|仅仅|但是|可是|不过|但|而|也|至于|其实|刚刚|已经|只把|把)+", "", part)
    for pattern in patterns:
        match = re.fullmatch(pattern, stripped)
        if match:
            name = re.sub(r"^(?:了|过)|(?:的测试|的验证|这项|这一项|这一块|功能测试|了)$", "", match[1])
            if name and not re.search(r"没|未|结果|想|准备|要测|测试了|我们|请|计划|待测|做过|或者", name):
                return name
    return ""


def progress_change(text, records):
    line = clean(text)
    if not line or len(line) > 180 or _UNCERTAIN.search(text):
        return None
    name, body = project(line)
    pieces = [part.replace(" ", "") for part in re.split("[，,；;。]", body) if part.strip()]
    if len(pieces) != 2:
        return None
    for finished, untested in (pieces, reversed(pieces)):
        done, pending = _item(finished, _DONE), _item(untested, _PENDING)
        if done and pending and done != pending:
            return Change("progress", name, Progress(done, pending, False).pack())
    done = _item(pieces[0], _DONE)
    if not done or not _RESULT.fullmatch(pieces[1]):
        return None
    candidates = [r for r in records if r.kind == "progress" and r.value]
    if not name:
        matches = {r.scope for r in candidates if Progress.read(r.value).item == done}
        if len(matches) > 1:
            raise ValueError("有多个项目涉及这项测试，请写明项目。")
        if matches:
            name, = matches
    previous, conflict = resolve(r for r in candidates if r.scope == name)
    prior = Progress.read(previous.value) if previous and not conflict else None
    related = prior and prior.item == done
    return Change("progress", name, Progress(prior.done if related else "", done, True).pack(),
                  evidence=(previous.number,) if related else ())


def progress_question(text):
    line = clean(text)
    if (not _QUERY.search(line) or re.search(r"^什么是|请解释|^解释|的原理|是什么概念", line)
            or re.search(r"同事|他[的们]|她|他们|别人|朋友|假如|假设|如果|根据.*喜欢", line)):
        return None
    if not (re.search(r"什么|哪|怎么|如何|多少|进度|接下来|下一步|还有|谁|吗|呢|[？?]", text)
            or text.startswith(("/进度", "/下一步"))):
        return None
    return "status" if _STATUS.search(line) and not re.search(r"下一步|接下来|优先|先|下一项", line) else "next"


def active_projects(records):
    projects = {r.scope for r in records if r.kind == "progress"}
    return {p for p in projects if any(r.value for r in latest(
        row for row in records if row.kind == "progress" and row.scope == p))}


def forget_progress(text, records):
    match = re.fullmatch(r"(?:我们?的)?(?:(.{1,32}?)项目的?)?(?:测试)?进度(?:记录)?", clean(text))
    if not match:
        return None
    name = match[1]
    if name is None:
        projects = active_projects(records)
        if len(projects) > 1:
            raise ValueError("请指定要忘记的项目，例如 /忘记 晨光项目的进度。")
        name = next(iter(projects), "")
    return Change("progress", "" if name == "未命名" else name, "", forget=True)


def requested_project(text, projects):
    """A named but unknown project is never a request for the only known one."""
    line = clean(text)
    asked, _ = project(line)
    if asked in projects and asked:
        return asked
    line = re.sub(r"^(?:按照|根据|结合|关于|按|照|请查一下|查看|看看)", "", line)
    asked, _ = project(line)
    if asked:
        return asked
    short = re.match(r"^(" + _ITEM + r")的(?:测试)?进度", line)
    if short and short[1] not in {"我", "我们", "现在", "上次", "上回", "之前", "目前", "今天", "最新", "当前"}:
        return short[1]
    return None


def progress_answer(records, text, kind, *, named=None):
    projects = active_projects(records)
    if named is None:
        named = requested_project(text, projects)
    selected = [named] if named is not None else sorted(projects)
    if len(selected) > 1:
        return "clarify", "请指定项目：" + "、".join(name or "未命名" for name in selected), ()
    row, conflict = resolve(r for r in records if r.kind == "progress" and r.scope in selected)
    if not row or conflict or not row.positive:
        message = "现有进度记录有冲突，请先核实。" if conflict else "没有足够的进度记录，无法确定下一项。"
        return "unknown", message, ()
    progress = Progress.read(row.value)
    prefix = f"{row.scope}项目，" if row.scope else ""
    if kind == "next":
        message = (f"先核对{progress.item}的测试结果，尚未确认是否通过。" if progress.result_pending
                   else f"先测试{progress.item}，这项还没测。")
    else:
        message = f"已测{progress.done}。" if progress.done else ""
        message += (f"{progress.item}已测，结果还没出来。" if progress.result_pending
                    else f"{progress.item}还没测。")
    # The earlier report supports the completed item in a status recap. A
    # recommendation to check a result uses the latest direct report alone.
    return kind, prefix + message, (row.number,) if kind == "next" else (*row.evidence, row.number)
