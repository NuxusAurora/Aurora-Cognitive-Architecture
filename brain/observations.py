"""Conservative local admission for spontaneous personal statements. No file or model I/O."""
from dataclasses import dataclass
import re

from .associations import portable_question
from .concept_paths import observation
from .domain import Claim, clean
from .encounters import EVENTS, encounter
from .personal import PRONOUNS, personal_claim, personal_question
from .preferences import PREFERENCE, qualifier
from .routines import LIVE_KEYS, join_leading_date, routine_claim


@dataclass(frozen=True)
class Edit:
    key: tuple[str, str]
    value: str = ""
    positive: bool = True
    forget: bool = False
    qualifier: str = ""


_UNSURE = re.compile(
    r"[?？\n]|什么|哪[儿里个种些款]|怎么|多少|是否|如何|为何|为什么|是谁|[吗呢嘛吧呀]$"
    r"|好像|似乎|可能|也许|听说|据说|大概|假如|如果|要是|假设|比如|例如|举例|假装|开玩笑"
    r"|不确定|不是|并不一定|别记|不要记|别保存|不要保存|不用记|不要存|别存|不想让你记|不要告诉"
    r"|你能|请帮|能不能|举个例子|不是真的|暂时|开个玩笑|改天|要不要|不一定|好不好|对不对"
    r"|(?:只|仅仅?)是(?:一?个)?例子|打个比方|别当真|不属实|未必|假话"
    r"|密码|验证码|密钥|身份证号|银行卡号|://")
_PREFACE = re.compile(r"^(?:(?:更正一下|更正|纠正一下|记住|请记住|顺便说一下|对了|其实)[，,:： ]*)+")
_SHORT = (
    (r"我(?:的名字|的姓名|现在|改名)?叫(?!你|他|她)(.+)", "名字"),
    (r"(?:以后叫我|你可以叫我|叫我|我的昵称叫)(.+)", "昵称"),
    (r"我(?:现在|目前|最近)?住在(.+)", "住址"),
    (r"我(?:的)?老家在(.+)", "家乡"),
)
_CHANGE = re.compile(r"(.+?)(?:改成了?|改为|换成了?)(.+)")
_CORRECTION = re.compile(r"(?:不对|说错了|我说错了|更正一下)[，,：: ]*(?:应该是|是|改成|叫)([^，,。；;！!]+)")


def correction(text, key):
    """A single follow-up may revise the immediately preceding unambiguous attribute."""
    if key[1] in {"喜欢", "经历", "习惯"} or _UNSURE.search(text):
        return []
    match = _CORRECTION.fullmatch(clean(text))
    if not match or not match[1].strip():
        return []
    return [Edit(key, match[1].strip())]


def _statement(line):
    if _UNSURE.search(line) or portable_question(line):
        return None
    if encounter(line) or (line.startswith(("我观察到", "我复核了")) and observation(line)):
        return Claim("用户", "经历", line)
    routine = routine_claim(line)
    if routine:
        return routine
    preference = PREFERENCE.fullmatch(line)
    if preference:
        verb, _, value = preference.groups()
        if value.endswith("了") and len(value) > 1:
            value = value[:-1]
        return Claim("用户", "喜欢", value.strip(), verb in {"喜欢", "爱玩", "偏爱"})
    for pattern, field in _SHORT:
        match = re.fullmatch(pattern, line)
        if match:
            return Claim("用户", field, match[1].strip())
    change = _CHANGE.fullmatch(line)
    if change:
        field = personal_question(change[1] + "是什么")
        if field and field.relation not in {"喜欢", "经历"}:
            return Claim(field.subject, field.relation, change[2].strip())
    return personal_claim(line)


def observations(text):
    """Accept a whole turn or none of it. A leading negation/quotation must not get lost."""
    if _UNSURE.search(text):
        return []
    line = join_leading_date(_PREFACE.sub("", clean(text)))
    edits = []
    for part in re.split(r"[，,。；;！!]+", line):
        part = part.strip()
        if edits and edits[-1].key[0] == "用户" and part.startswith(("喜欢", "也喜欢", "还喜欢", "不喜欢")):
            part = "我" + part
        claim = _statement(part)
        if not claim or (claim.subject, claim.relation) not in LIVE_KEYS:
            return []
        if claim.value in {"它", "这个", "那个", "他", "她", "你", "我"}:
            return []
        tag = qualifier(part) if claim.relation == "喜欢" else ""
        edits.append(Edit((claim.subject, claim.relation), claim.value, claim.positive, qualifier=tag))
    return edits


def reference_edit(target, feature, positive, *, review=False):
    """Keep the acquisition route in the portable episode, even without its local journal."""
    prefix = f"参考复核《{target}》确认" if review else f"参考记录显示《{target}》"
    line = f"{prefix}{'有' if positive else '没有'}{feature}"
    if _UNSURE.search(line) or observation(line) != (target, (feature,), positive):
        raise ValueError("无法准确记录参考观察。")
    return Edit(EVENTS, line)


def forget_request(text):
    """Require a named field or an exact statement. Only /忘记 reaches this function."""
    line = clean(text)
    if not line or _UNSURE.search(text):
        return []
    if line.startswith(("参考记录显示", "参考复核")) and observation(line):
        return [Edit(EVENTS, line, forget=True)]
    match = re.fullmatch(r"(我|你|我们)的(.+)", line)
    if match:
        who = PRONOUNS[match[1]]
        key = (who, "喜欢" if match[2] == "偏好" else match[2])
        if key in LIVE_KEYS:
            return [Edit(key, forget=True)]
    items = observations(text)
    if len(items) != 1:
        return []
    return [Edit(items[0].key, items[0].value, forget=True)]
