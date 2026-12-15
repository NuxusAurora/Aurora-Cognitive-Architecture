"""Chat I/O and the read-only conversation with a portable memory model."""
import json
import re
import unicodedata

from . import memory_language
from .observations import observations
from .associations import portable_question
from .encounters import EVENTS, indexed_events
from .personal import personal_claim


def gpt_reply(gpt, text):
    if not text or gpt is None:
        message = "用 /GPT 加问题。" if gpt else "当前为离线会话，未启用 GPT。"
        return {"event": "help", "message": message}
    try:
        answer = gpt(text)
    except RuntimeError as error:
        return {"event": "gpt_error", "message": str(error)}
    return {"event": "gpt", "provider": "codex", "message": answer}


def interact(handle, input_stream, output, json_lines):
    for line in input_stream:
        reply = handle(line)
        if reply is None:
            continue
        message = json.dumps(reply, ensure_ascii=False, allow_nan=False) if json_lines else memory_language.display(reply)
        if message:
            print(message, file=output, flush=True)
        if reply["event"] == "end":
            break


def privacy_key(text):
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", text)).casefold()


def _private(model, text):
    # Avoid forwarding a question that quotes a stored value. Never cache decoded data.
    folded = privacy_key(text)
    for key in model.keys:
        values = model.read(key)
        if values is None or any(privacy_key(value) in folded for value, _ in values):
            return True
        if key == EVENTS and any(name and privacy_key(name) in folded for _, e in indexed_events(values)
                                 for name in (e.person, e.place)):
            return True
    return False


_LOCAL_ONLY = re.compile(
    r"我|我们|咱|个人|他[们的]|她|同学|同事|朋友|家人|用户|私人|私有|内部|客户(?!端)|项目|进度|上回|刚刚|之前|"
    r"昵称|名字|真实姓名|联系|手机|电话|地址|家庭|身份证|护照|银行|邮箱|工资|住处|住址|健康|病历|"
    r"文件(?!扩展名|格式|类型|系统|后缀|夹(?:是什么|有什么用|的作用|有何作用|[?]?$))|路径|凭据|口令|密钥|验证码|密码|秘密|保密|账号|账户|编号|代号|上次|记录|经历|偏好|个人资料|"
    r"转述|原话|日志|对话|指令|喜欢|习惯|改动摘要|失败项|保存|记下|最近|内部|昨天|之前|说过|前天|原先|"
    r"合作|预算|偏爱|公司|学校|班级|工号|学号|地名|地点|位置|住在|呼号|"
    r"[，,；;：:\n\r@/\\=<>\"「」“”]|"
    r"\b(?:me|my|mine|i|us|ours?|we|he|she|private|personal|secret|token|key|phone|email|password)\b",
    re.I)

_PUBLIC_PREFIX = re.compile(r"^(?:在)?(?:(?:软件架构|计算机科学|软件开发|客户端(?:与|和)服务器架构|数学|几何|物理|语文|汉语|英语|编程|程序设计)(?:领域)?(?:里|中|上)"
                            r"|(?:编辑|排版|处理|撰写|输入|复制)(?:文档|文字|文本|表格|图片|照片)时),")
_PHYSICAL_POSITION = re.compile(r"(?:光源|灯|太阳|月球|月亮|地球|物体|行星)的位置")
_GENERIC_FILE_QUESTION = re.compile(
    r"(?:在(?:电脑|计算机|操作系统)(?:上|中))?(?:"
    r"(?:复制|移动|粘贴|删除|剪切)文件(?:和|与)(?:复制|移动|粘贴|删除|剪切)文件(?:有什么|有何)区别"
    r"|文件(?:被)?(?:设置|设)?(?:成|为)?只读(?:是什么意思|有什么用|有什么作用))\??")


def private_cue(model, text, *, private_terms=()):
    """Reuse the local-only safety exclusions for passive learning of short cues."""
    folded = privacy_key(text)
    return bool(_LOCAL_ONLY.search(text) or _LOCAL_ONLY.search(folded)
                or any(term and privacy_key(term) in folded for term in private_terms) or _private(model, text))


def public_cue(text):
    return (memory_language.general_request(text) or
            bool(re.match(r"^(?:请|麻烦)?(?:讲讲|讲一讲|说一说|简述|说明|比较|描述|何谓|何为|算出|求出|说出)", text)))


def public_request(model, text, *, private_terms=(), ledger_guard=None):
    """v0.3 auto-send only a single standalone question. Never infer permission from a miss."""
    line = unicodedata.normalize("NFKC", text)
    # Admit a narrow domain preface, not an arbitrary compound question. Both
    # stored-value checks and the eventual call still use the full question.
    folded = privacy_key(line)
    grammar = _PUBLIC_PREFIX.sub("", folded)
    concept = _GENERIC_FILE_QUESTION.fullmatch(folded)
    if (not line or len(line) > 180 or any(unicodedata.category(c).startswith("C") for c in line)
            or re.search(r"[。！？!?].+\S|[。！？!?]\s*[^。！？!?\s]|\d{6,}", line)
            or not concept and (_LOCAL_ONLY.search(_PHYSICAL_POSITION.sub("方位", _PUBLIC_PREFIX.sub("", line)))
                                or _LOCAL_ONLY.search(_PHYSICAL_POSITION.sub("方位", grammar)))
            or not public_cue(line) or portable_question(text)):
        return False
    if (any(term and privacy_key(term) in folded for term in private_terms)
            or (ledger_guard and ledger_guard(line, folded))):
        return False
    if not re.match(r"^(?:请|帮忙|解释|说明|讲解|讲讲|讲一讲|介绍|比较|计算|分析|概括|举例|说说|如何|怎么|为什么|"
                    r"什么|哪|多少|为何|何谓|何为|简述|描述|求|算出|说出|[0-9(]|what\b|why\b|when\b|where\b|how\b|explain\b)", line, re.I):
        if not re.search(r"是什么|有什么|有何|有几|为什么|怎么|如何|等于几|多少|是哪|有哪些|怎样|能否|指什么|什么叫|"
                         r"的定义|的原理|是指什么|指的是什么|叫做什么|叫什么|什么意思|的作用|哪一种|哪几|哪个|几条|几种|区别|"
                         r"是[\u4e00-\u9fff]{1,10}还是[\u4e00-\u9fff]{1,10}[?]?$|"
                         r"(?:起到?|做|表示|代表|说明|用于|用在|描述|意味|读作|叫作|象征|称作)什么|"
                         r"(?:一定|总|可以|可能|能|会|必须|都|也|属于|等于|是|有)[\u4e00-\u9fff\d]{1,18}吗[?]?$", line):
            return False
    return not _private(model, folded)


def query_weights(model, text, gpt=None):
    if (gpt is not None and not portable_question(text) and memory_language.general_request(text)
            and (model is None or not _private(model, text))):
        return gpt_reply(gpt, text)
    result = (model.answer(text) if model is not None
              else {"kind": "unknown", "route": "weights", "findings": []})
    return {"event": "query", "result": result}


def chat_concepts(model, input_stream, output, *, json_lines=False):
    """Local and read-only even when a question is outside the concept grammar."""
    def handle(line):
        text = line.strip()
        if text in {"/退出", "/exit"}:
            return {"event": "end"}
        if text:
            return {"event": "query", "result": model.answer(text.removeprefix("/问 "))}

    if json_lines:
        print(json.dumps({"event": "session", "format": model.format, "read_only": True,
                          "gpt_enabled": False}), file=output, flush=True)
    else:
        hint = ("可问《名称》有哪些特点，或提供新对象的属性。" if model.format == "aca-dual-v1"
                else "请提供新作品的功能。")
        print(f"已载入只读概念快照。{hint}用 /退出 结束。", file=output, flush=True)
    interact(handle, input_stream, output, json_lines)


def chat_weights(model, input_stream, output, *, json_lines=False, gpt=None):
    if getattr(model, "format", None) == "aca-content-v4":
        raise ValueError("v0.3 需要指定实际文件以核验主体，请使用 --weights 路径 chat。")

    def handle(line):
        text = line.strip()
        if not text:
            return None
        if text in {"/退出", "/exit"}:
            return {"event": "end"}
        command, *rest = text.split(maxsplit=1)
        body = rest[0] if rest else ""
        if command.lower() == "/gpt":
            return gpt_reply(gpt, body)
        if command == "/问":
            return {"event": "query", "result": model.answer(body)}
        if text.startswith("/") or observations(text) or personal_claim(text):
            return {"event": "help", "message": "当前权重只读。用同一权重文件启动 chat --learn 可持续学习。"}
        return query_weights(model, text, gpt)

    if json_lines:
        print(json.dumps({"event": "session", "memory_only": True, "weights_only": True,
                          "read_only": True, "gpt_enabled": gpt is not None}), file=output, flush=True)
    else:
        mode = "普通问题会交给本机 Codex，/问 只查记忆。" if gpt else "离线会话，已禁用 GPT。"
        print(f"已载入只读记忆权重。{mode}输入 /退出 结束。", file=output, flush=True)
    interact(handle, input_stream, output, json_lines)
