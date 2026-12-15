"""Bounded Chinese statements, single-use overrides and local answer presentation."""
from dataclasses import dataclass
import re

from .domain import clean
from .service_records import Change, latest, resolve


_BRIEF = (r"简短|简洁|精简|简明|简练|简要|言简意赅|短一些|短一?点|短些|短回答|短回复|简答|简略|简述|精炼|"
          r"简回答|简洁明了|短答|简说|简版|简约|扼要|简单点|一句话|直奔主题|长话短说|少说|言简|"
          r"只(?:要|给|说|讲|看)(?:我)?(?:结论|重点|要点|答案|结果)")
_DETAIL = r"详细|详尽|细致|展开|详解|详答|详实|具体一?点|细一?点|细一些|讲细|说细|仔细|长回答|长答|长文|多讲|多说|说得细|讲得细|解释得细|完整解释|详细版|有例子|带例子"
_ANSWER = r"答复|回答|回复|解答|解释|说明|讲解|作答|答题|答疑|答法|篇幅|详略|结论|答案|风格|答得|答的|答话|简答|短答|详答|讲得|说得"
_SUBJECT = r"架构|编程|代码|算法|数学|历史|科学|英语|语文|物理|设计|技术|写作|数据库|测试"
_SENSITIVE = re.compile(
    r"转述|说过|同事|家人|朋友|同学|同伴|同桌|同组|他说|她说|别人|说我|告诉我|假如|如果|假设|可能|好像|听说|似乎|也许|不确定|并非|不是|"
    r"他|她|老板|经理|客户|老师|妈妈|爸爸|妹妹|哥哥|姐姐|弟弟|推荐|有人|转发|对方|自称|冒充|引用|同意吗|不是我|据说|帮.+转|说自己|让我|想象|不代表|假装|条件是|不是真的|反对|不一定|好像|示例|假话|比如|并不|绝非|没说|要是|可能|或许|猜|觉得|或是|或者|还是要看|根据|声明中|只是假设|例子是|"
    r"别记|不要记|不用记|不必记|不要保存|开玩笑|举个例子|打比方|密码|密钥|验证码|扮演|模拟|"
    r"(?:别|不要|不用|不必|不想|不希望|不应|不能|没有|没让|勿).{0,8}(?:忘|撤|取消|删除|去掉|清除|收回|恢复默认)|"
    r"(?:你|您)(?:的|总是|更|以后|平时|一直|不|现在|也|还是|一般|比较)*(?:喜欢|偏好|偏爱|习惯|倾向)|"
    r"[:：]//|[「」“”『』\"‘’'\n?？]|什么|怎么|如何|是否|吗$|呢$|没让|未要求|不要再记|并没有|想象")
_ONCE = re.compile(r"(?:只限|只要|仅限|仅|就)?(?:这(?:一)?[次轮题回条]|本[次轮回题]|这道题|接下来这题|下一(?:个)?[题轮问条])|临时|暂时|赶时间")
_TOPIC = re.compile(r"(?:只)?(?:在)?(?:讨论|谈到?|聊到?|说到|遇到|讲到?|涉及|关于)?(?:软件|系统)?(?:" + _SUBJECT +
                    r")(?:问题|方面|话题|相关)?(?:的?时候|时|上|里|中|方面)(?:例外)?")
_COMMIT = re.compile(
    r"^(?:(?:请|帮我|给我|要|我|你|更正一下|更正|改为|改成|重新|现在|从现在起|从今(?:天|日)?起|"
    r"希望|想要|需要|比较|一向|偏好|喜欢|偏爱|更|习惯|通常|一般|平时|平常|日常|默认|以后|今后|往后|每次|一直|"
    r"回答|答复|回复|解答|讲解|解释|我的|请记住|记住|讨论|谈|聊|说|讲|遇到|关于|在|涉及|"
    r"不再|不喜欢|不要|不想要|撤销|撤回|收回|取消|忘记|去掉|改回|改用|再|恢复|还是|一律|统一|只要|对于|"
    r"只|当|但|不过|唯独|除了|除外|对|问|看|把)|" + _SUBJECT + r")")
_PERSISTENT = re.compile(
    r"我(?:现在|平时|平常|一般|一向|一直|还是|已经|比较|更|也|又|重新|仍然|最|都|通常|希望|更加|很|不再|不|的)*(?:喜欢|偏好|偏爱|习惯|倾向)"
    r"|以后|今后|默认|平时|平常|日常|一般|通常|从今|从现在|往后|每次|长期|恢复|重新|改成|改为|改回|一律|不再|偏好"
    r"|我(?:希望|需要|想要)(?:你的?|得到|收到)?(?:每次|回答|答复|解答|回复)")
_REMOVE = re.compile(r"忘记|忘掉|撤销|撤回|收回|取消|去掉|清除|删除|恢复默认|不再(?:需要|使用).*(?:例外|偏好)")
_NEGATIVE = re.compile(r"不再|不喜欢|不想要|不要|不需要|不希望|不爱|不偏好")
_PARTS = re.compile(r"[，,。；;！!：:]+")
_BARE = re.compile(r"^(?:请|麻烦|就|回答|回复|讲|说|解释|得|再|给我|用|尽量|只|要|能否|可以|能不能|稍微|先)*"
                   r"(?:" + _BRIEF + "|" + _DETAIL + r")(?:回答|回复|解释|讲|说|点|一些|一点|一些吧|些|就好|即可|吧|地|说说|讲讲|说明|一下)*$")

# Validate complete clauses. Unknown people or objects between an apparent first
# person preamble and a style word must not supply consent.
_WORDS = re.compile("|".join((_BRIEF, _DETAIL, _ANSWER, _SUBJECT,
    r"我|你|本人|我的|给|对|把|从|在|向|用|让|收到|得到|回复|说到|谈到|涉及|聊到?|谈|讨论|讲到?|说|遇到|关于|当|"
    r"一般|日常|平常|平时|通常|一向|一直|默认|以后|每次|每回|今后|从今|往后|长期|现在|今天|今日|起|"
    r"重新|恢复|一律|统一|还是|已经|倾向|喜欢|偏好|偏爱|习惯|比较|希望|想要|想|听|请|需要|尽量|最好|"
    r"不再|不喜欢|不想要|不要|不需要|不希望|不爱|不偏好|取消|撤销|撤回|收回|忘记|忘掉|去掉|改成|改为|改回|改用|"
    r"看到?|读到?|听到|能|明了|之前|原先|原来|"
    r"问题|场景|方面|话题|相关|软件|系统|时候|时|例外|要求|情况下?|每个|每道|所有|是|的|地|得|点|一|些|更|太|于|还|都|"
    r"也|最|很|再|要|了|就|好|呀|吧|啊|尽可能|为主|采用|保持|只|需要|上|里|中|回答|写|提供|内容|方式")))


_REVISION = re.compile(
    r"^(?:(?:我)?(?:改了|改主意了|重新(?:定|设置|说明|说)一下|更正一下|改一下|更改一下|修改一下)"
    r"|我(?:改|修改|更改|调整)了(?:我的)?(?:回答|回复|答复)?(?:偏好|设置|要求)"
    r"|(?:我|我的|这条|这项|这个|此前的|原先的|之前的|原来的)?(?:回答|回复|答复)?(?:偏好|设置|要求)"
    r"(?:改了|变了|作废了?|取消了?|撤回了?))[，,：:]")


def _join_intro(line):
    """Join only grammatical fronted settings, never arbitrary comma-separated clauses."""
    line = re.sub(r"^(?:不过|但是|但|还有|另外)[，,]", "", line)
    first, separator, rest = re.match(r"^([^，,]+)([，,]?)(.*)$", line).groups()
    if separator and (_TOPIC.fullmatch(first) or re.fullmatch(
            r"(?:以后|今后|从现在起|从今天起|一般|平时|平常|通常|日常|默认|每次)?(?:给我|你)?"
            r"(?:回答|回复|答复|答疑|解答)(?:我的?|问题|我的问题)?(?:的?时候|时)?", first)):
        return first + rest
    return line


def style_word(text):
    brief, detail = bool(re.search(_BRIEF, text)), bool(re.search(_DETAIL, text))
    if brief == detail:
        return None
    return "brief" if brief else "detail"


def subject(text):
    if re.search(r"架构|架构设计|系统设计|微服务|单体应用|分布式系统|分层设计|技术选型", text):
        return "架构"
    match = re.search(_SUBJECT, text)
    return match[0] if match else ""


def style_related(text):
    return bool((re.search(_BRIEF + "|" + _DETAIL, text) and (
        re.search(_ANSWER, text) or _PERSISTENT.search(text) or _ONCE.search(text))) or
        re.search(r"(?:回答|回复|详略|架构).*(?:偏好|例外)|偏好.*(?:回答|详略)|这项偏好", text))


def one_turn(text):
    """Only remove a complete, recognizable directive, never an arbitrary private clause."""
    line = clean(text)
    if (not line or len(line) > 240 or _PERSISTENT.search(line) or _TOPIC.search(line)
            or re.search(r"[「」“”\"'假]|转述|他|她|同事|朋友|如果|不想|不要|不喜欢", line)):
        return None
    pieces = [part.strip() for part in _PARTS.split(text) if part.strip()]
    mode = None
    question = []
    for piece in pieces:
        part = clean(piece).replace(" ", "")
        stripped = _ONCE.sub("", part)
        stripped = re.sub(r"只(?:想听|想看|想要|需要|用说)(?=结论|重点|结果|答案)", "只给", stripped)
        stripped = re.sub(r"^(?:我|请你|有点|比较|想要|需要|只想|可以|麻烦你|请|就|要|先|希望|想|用|请用|只需|忙|很)+", "", stripped)
        if _ONCE.search(part) and stripped in {"", "回答", "问题", "回复"}:
            continue
        if _BARE.fullmatch(stripped):
            word = style_word(stripped)
            if mode and mode != word:
                return None
            mode = word
        else:
            question.append(piece)
    if not mode or len(question) > 1:
        return None
    if question and not (_ONCE.search(line) or len(pieces) == 2):
        return None
    return mode, (question[0] if question else "")


def style_changes(text, *, forget=False, explicit=False):
    """Only a complete first-person preference or standing instruction can persist."""
    line = clean(text).replace(" ", "").replace("尽可能", "尽量").replace("平日", "平时")
    if not line or len(line) > 170 or _SENSITIVE.search(line) or re.search(r"[?？]", text):
        return ()
    line, revised = _REVISION.subn("", line)
    if _ONCE.search(line):
        return ()
    if forget or _REMOVE.search(line):
        line = re.sub(r"(?:这件事|这条记录|这项设置)$", "", line)
        if subject(line):
            line = re.sub(r"[，,](?:请)?(?:按|照)(?:平常|平时|一般|默认)(?:的|偏好)?(?:来|回答|回复|执行)$", "", line)
            line = re.sub(r"[，,](?:请)?保留(?:平常|平时|一般|默认)的?(?:回答)?偏好$", "", line)
    line = re.sub(r"^(?:(?:请记住|记住|更正一下|更正|纠正一下|不对|我改主意了)[，,：:]*)+", "", line)
    line = re.sub(r"^(以后|今后|从现在起|一般(?:情况下)?|平时|平常|从今天起)[，,]", r"\1", line)
    if not line or line[0] in "，,":
        return ()
    line = _join_intro(line)
    if (forget or _REMOVE.search(line)) and re.fullmatch(
            r"(?:请|把|帮我|撤回|收回|撤销|去掉|取消|忘记|忘掉|清除|删除|只|对|有关|关于|我的|这项|这个|那个|上次|之前|"
            r"回答|样式|风格|详略|偏好|回复|例外|详细|简短|特殊|讨论|问题|时|的|要求|恢复默认|设置|单独|"
            + _SUBJECT + r")+", line):
        if not (re.search(r"回答|回复|例外|详略|这项|偏好|架构|风格", line) or style_word(line)):
            return ()
        return (Change("style", subject(line), style_word(line) or "", forget=True),)
    if not (forget or explicit or revised or _PERSISTENT.search(line) or _REMOVE.search(line) or
            (_TOPIC.search(line) and re.search(r"请|希望|需要|想要|改用|例外|偏好|只在", line))):
        return ()
    changes = []
    # A contrast between a default and a named exception is admitted as one transaction.
    pieces = re.split(r"[，,；;。]|(?=但(?:是)?(?:讨论|讲|聊|在|架构|涉及|谈))", line)
    for piece in filter(bool, pieces):
        piece = re.sub(r"^(?:但(?:是)?|不过|而|唯独)", "", piece)
        if not _COMMIT.match(piece) or _WORDS.sub("", piece):
            return ()
        scope = subject(piece)
        value = style_word(piece)
        removing = forget or bool(_REMOVE.search(piece))
        if not value and not (removing and (scope or re.search(_ANSWER, piece))):
            return ()
        if (not scope and not re.search(_ANSWER, piece) and not _PERSISTENT.search(piece)
                and not _BARE.fullmatch(piece)):
            return ()
        if re.search(r"我.*(?:喜欢|偏爱)", piece) and not re.search(_ANSWER, piece) and not scope:
            return ()
        if scope and not re.search(r"讨论|聊|问|谈|涉及|讲|关于|时|场景|方面|例外|主题|遇到|架构", piece):
            return ()
        if any(c.scope == scope for c in changes):
            return ()
        changes.append(Change("style", scope, value or "", not _NEGATIVE.search(piece), removing))
    if len(changes) > 1 and (len(changes) > 2 or not changes[-1].scope):
        return ()
    return tuple(changes)


@dataclass(frozen=True)
class Selection:
    action: str = "default"
    reason: str = "no_evidence"
    evidence: tuple = ()


def choose_style(records, topic, temporary=None):
    if temporary:
        return Selection(temporary, "one_turn")
    rejected = None
    for scope in ([topic, ""] if topic else [""]):
        rows = [r for r in records if r.kind == "style" and r.scope == scope]
        row, conflict = resolve(rows)
        if conflict:
            return Selection("default", "conflict", tuple(r.number for r in latest(rows)))
        if row and row.positive:
            if rejected and rejected.value == row.value:
                return Selection("default", "withdrawn", (rejected.number,))
            return Selection(row.value, "exception" if scope else "preference", (row.number,))
        if row and row.value:
            rejected = row
    if rejected:
        return Selection("default", "withdrawn", (rejected.number,))
    return Selection()


# Delete only self-contained, optional illustrations. A trailing caveat or an
# inseparable example cannot be discarded, even when that leaves a long reply.
_EXAMPLE = re.compile(r"(?:(?<=。)|(?<=！)|(?<=\n)|(?<=；)|(?<=：))"
                      r"[ \t]*(?:[-*•] |#{1,4} )?(?:\*\*)?(?:举个例子|举例(?:说明)?|例子|例[一二三\d]?|比如说|比如|例如|示例|实例)"
                      r"(?:[：:，,、 ]|\*\*|(?=[\u4e00-\u9fff0-9A-Za-z]))[^。\n！？]*[。！？]?")
_RESTRICTION = re.compile(
    r"不|无|没|非|否|(?<!分)别|未|勿|却|但|而|仅|只|(?<!整)除(?!以)|否则|必须|禁止|需要|须|前提|条件|限制|例外|注意|"
    r"当|若|如果|假如|应当|可能|依赖|取决于|并非|至少|至多|否则|切勿|不得|才|才能|在于|风险|要求|"
    r"\b(?:not|if|unless|must|except|never|only|without)\b", re.I)


def present(answer, action, *, question="", enabled=True):
    if not enabled or action == "default":
        return answer, "unchanged"
    if action == "detail":
        # Preserve the provider's facts verbatim. Never invent an explanation.
        return answer, "full"
    if action != "brief" or re.search(r"举例|例子|示例|代码|逐步|具体步骤", question):
        return answer, "unchanged"
    if any(mark in answer for mark in ("\x00", "~~~", "    ", "\t", "|", chr(96))):
        return answer, "unsafe"
    matches = list(_EXAMPLE.finditer(answer))
    if not matches:
        return answer, "unsafe"
    for match in matches:
        if (_RESTRICTION.search(match[0]) or not match[0].endswith(("。", "！")) or "：" in match[0][5:]
                or answer[match.end():].lstrip().startswith(("这", "它", "此", "上述", "其中", "该", "上例"))):
            return answer, "unsafe"
    result = _EXAMPLE.sub("", answer).strip()
    if not result or not re.search(r"[^：:，,。！\s]", result) or result.endswith(("：", ":", "，", ",")):
        return answer, "unsafe"
    return result, "shortened"
