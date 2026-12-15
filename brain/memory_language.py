"""Chinese memory requests and source-preserving replies. No storage or model access."""
import re

from .domain import clean, parse_claim, parse_question
from .inquiry import Clarification, is_preference_question, resolve_question
from .intent import relation_keys


_QUESTION = re.compile(r"[?？]|什么|哪里|何处|如何|哪[一个座种款些位]|是谁|多少|等于几")
_INQUIRY = re.compile(r"哪[儿个些款种]|怎么|啥|[吗呢谁哪]$|请问|打听|想知道|问的是")
_REQUEST = re.compile(r"请|麻烦|查|确认|核实|询问|复述|告诉我|^给我")
_REDIRECT = re.compile(r"^(?:改问|换问|先问|先说|换个人[，,])")

# A memory miss is never a reason to send text outside ACA. Recognize requests
# locally before retrieval, with explicit memory cues taking priority.
_POLITE = re.compile(r"^(?:请问|请|能不能|能否|可以|麻烦|你能|你可以|帮我|告诉我|给我|为我|我想知道|教我)+")
_PERSONAL = re.compile(
    r"我|本人|用户|咱|(?<![吉其])他|她|上次|刚才|之前|昨天|前天|以前|那天|上周|曾经|说过|提过|记得|记住|记忆|记录|经历"
    r"|代号|呼号|驻地|地址|住在|住址|上班|生日|年龄|昵称|姓名|工号|电话号|手机号|邮箱|密码|账号|身份证|同事|朋友|家人"
    r"|可能属于哪(?:些类别|几类)|@|\d{7,}|\d+-\d+-\d+|\b(?:i|my|mine|we|our|ours|remember|previously|earlier|yesterday|last time"
    r"|his|her|their|password|address|birthday)\b", re.I)
_GENERAL = re.compile(
    r"几[个次天时分年月点]|为何|怎样|怎么|哪儿|啥|[吗呢谁哪]$"
    r"|^(?:解释|介绍|翻译|计算|算一?下|写一|写个|写篇|列举|概括|总结|分析|比较|推荐|讲解|讲个|说说|举例)"
    r"|^(?:what|where|when|why|who|how|explain|translate|calculate|write|summarize|tell me about)\b"
    r"|^[\d\s().]+[+\-*/×÷x][\d\s().+\-*/×÷x]+=?$", re.I)


def general_request(text):
    """Recognize a standalone request, before checking the identity's vocabulary."""
    line = _POLITE.sub("", clean(text))
    if not line or _PERSONAL.search(line) or relation_keys(line, ("喜欢",)):
        return False
    return bool(_QUESTION.search(text) or _GENERAL.search(line))


def interpret(text, *, forced=False, clarify=False, pending=None):
    claim = parse_claim(text)
    key = parse_question(text)
    is_query = forced or key is not None or bool(_QUESTION.search(text))
    if clarify:
        is_query = is_query or bool(_INQUIRY.search(clean(text))) or is_preference_question(text)
        if claim is None and (_REQUEST.search(text) or (pending and _REDIRECT.match(text))):
            is_query = True
    return claim, key, is_query


def resolve(text, subjects, relations, pending, is_query):
    key = pending.complete(text, subjects, relations) if pending else None
    if key is None and is_query:
        key = resolve_question(text, subjects, relations)
    return key


def clarification(key: Clarification):
    if key.relation:
        message = f"你想问谁的「{key.relation}」？"
    elif key.subject:
        message = f"想了解{key.subject}的哪一项？"
    else:
        message = "请一次问一个人和一项信息。"
    return {"event": "clarify", "message": message, "subject": key.subject, "relation": key.relation}


def _pattern_line(item):
    action, value = item["action"], item["value"]
    phrase = f"和{value}一起{action}" if item["relation"] == "同行人" else f"在{value}{action}"
    return f"观察到的规律　{item['observed_days']} 个有记录的日期中，有 {len(item['days'])} 天{phrase}。"


def _profile_lines(answer):
    details, *summaries = answer["findings"]
    name = details["value"]
    lines = []
    if summaries:
        summary, = summaries
        peers = "、".join(f"《{n}》" for n in summary["peers"])
        if all(matches == summary["matched"] for matches in summary["shared_by_peer"].values()):
            lines.append(f"《{name}》整体像{peers}，都记录了{'、'.join(summary['matched'])}。")
        else:
            for peer, shared in summary["shared_by_peer"].items():
                lines.append(f"《{name}》和《{peer}》相似，都记录了{'、'.join(shared)}。")
        if summary["distinct"]:
            lines.append(f"《{name}》还记录了{'、'.join(summary['distinct'])}，在这些相似对象中尚未确认。")
    elif answer["reason"] == "profile" and not answer.get("learned_groups"):
        lines.append("还没有足够的共同特征判断整体相似性。")
    if answer["reason"] == "observed" and len(details["present"]) == 2:
        a, b = details["present"]
        return f"是的。《{name}》的记录里同时有{a}和{b}。"
    if details["present"] and not summaries:
        lines.append(f"记录中《{name}》有{'、'.join(details['present'])}。")
    if details["absent"]:
        lines.append(f"明确记录《{name}》没有{'、'.join(details['absent'])}。")
    if details["conflicts"]:
        lines.append(f"关于{'、'.join(details['conflicts'])}的记录互相矛盾。")
    if details["unmeasured"]:
        lines.append(f"还没有{'、'.join(details['unmeasured'])}的记录。")
    groups = answer.get("learned_groups", [])
    if answer.get("single_cue"):
        lines.append(f"只有「{answer['single_cue']}」这一条重复线索，分组仅供参考。")
    if sum(map(len, groups)) > 12:
        lines.append(f"另有 {len(groups)} 组可能的同伴。可问「《{name}》可能属于哪几类？」查看名单。")
    else:
        for group in groups:
            lines.append("按已学分组推测，同类还有" + "、".join(f"《{n}》" for n in group) + "。")
        return _group_lines(answer, lines)
    return "\n".join(lines)


def _group_lines(answer, lines):
    if answer.get("single_cue_members"):
        items = "、".join(f"《{n}》（{cue}）" for n, cue in answer["single_cue_members"].items())
        lines.append(f"{items}只有一条重复线索，归属待核实。")
    return "\n".join(lines)


def display(reply):
    lines = [_display(reply)]
    if "recheck" in reply:
        check = reply["recheck"]
        if "verdict" in check:
            lines.append({"corrected": "原判断已更正，旧经历保留。", "confirmed": "复核支持原记录。",
                          "measured": "已补入实测结果。"}[check["action"]])
            if any(rule["refuted"] for rule in check.get("rule_checks", [])):
                lines.append("发现反例，已保留这个例外。")
            elif check.get("rule_result") == "counterexample":
                lines.append("这项观察是例外。")
            elif check.get("rule_result") == "consistent":
                lines.append("这次没有推翻规律。")
        else:
            lines.append("复问已确认这一项。")
        if reply["recheck"].get("reduction_bits", 0) < -1e-9:
            lines.append("对哪个对象最相似，我反而更不确定了。")
    if "goal" in reply:
        lines.append("重新核对原问题后，" + _display({"event": "query", "result": reply["goal"]["result"]}))
    if reply.get("inquiry_note") and ("goal" not in reply or reply.get("inquiry_stop") != "settled"):
        lines.append(reply["inquiry_note"])
    if "inquiry" in reply:
        lines.append(reply["inquiry"]["prompt"])
    return "\n".join(line for line in lines if line)


def _display(reply):
    if reply["event"] == "gpt":
        return f"GPT　{reply['message']}"
    if reply["event"] == "stored":
        return f"已记下，经历 #{reply['id']}。"
    if reply["event"] == "learned" and reply.get("insights"):
        return "\n".join([reply["message"], *map(_pattern_line, reply["insights"])])
    if reply["event"] != "query":
        return reply.get("message", "")
    answer = reply["result"]
    if answer.get("route") == "evidence_weights":
        reason = answer["reason"]
        if reason in {"unknown_title", "no_learned_membership"}:
            return "没有可靠的已学类别。请为新作品提供功能线索。"
        if reason == "training_title":
            return "这件作品已参与训练。查看已学类别时请省略功能线索。"
        if reason == "mixed_evidence":
            return "同类线索和检查结果有分歧，暂不归类。"
        if reason == "learned_membership":
            lines = [f"根据已学记录推测《{answer['findings'][0]['value']}》的同类。"]
            for i, item in enumerate(answer["findings"], 1):
                lines.append(f"第 {i} 类　" + "、".join(f"《{name}》" for name in item["peers"]))
            return _group_lines(answer, lines)
        if answer["evidence_state"] == "exclusive":
            a, b = answer["conflict"]
            source = "双向检查" if answer["basis"] == "direct" else "同类作品的检查"
            return f"根据{source}推测「{a}」和「{b}」互斥，暂不归类。"
        if not answer["findings"]:
            if answer["evidence_state"] == "supported":
                return "线索两两有共存依据，但还不足以确定类别。"
            return "证据不足，暂时无法判断这些线索能否共存。"
        lines = [f"推测《{answer['findings'][0]['value']}》可能属于以下类别。"]
        for item in answer["findings"]:
            peers = "、".join(f"《{name}》" for name in item["peers"])
            lines.append(f"按{'、'.join(item['matched'])}　{peers}")
        return _group_lines(answer, lines)
    if answer["kind"] == "experience_search":
        rows = answer.get("experiences", [])[:3]
        return "\n".join(f"相关经历 #{r['id']}　{r['text']}" for r in rows) or "目前没有相关经历。"
    if answer.get("reason") == "unreliable_detail":
        return "属性读数未通过核对，暂时无法确认。"
    if answer.get("reason") == "conflicting_observations":
        return f"关于{'、'.join(answer['conflicts'])}的记录互相矛盾，暂时无法确认。"
    if answer.get("reason") == "unmeasured":
        return f"这个对象没有{'、'.join(answer['unmeasured'])}的记录，暂时无法确认。"
    if not answer.get("findings"):
        return "目前没有足够的记忆回答这个问题。"
    if answer["findings"][0]["kind"] == "profile":
        return _profile_lines(answer)
    lines = []
    for item in answer["findings"]:
        ids = item.get("sources", item.get("support_sources", item.get("training_sources", [])))
        reason = "推断" if item["kind"] == "inference" else "已学" if item["kind"] == "learned" else "记录"
        polarity = "" if item.get("positive", True) else "否定　"
        if item["kind"] == "concept" and "path" in item:
            levels = [f"第 {level} 层　" + "、".join(f"《{name}》" for name in members)
                      for level, members in enumerate(item["path"], 1)]
            if item["relation"] == "作品分层":
                basis = f"常见功能有{'、'.join(item['matched'])}。" if item["matched"] else ""
                lines.append(f"推测　{levels[-1]}。{basis}")
            else:
                source = {"concept_weights": "巩固参数", "experience_weights": "自监督模型"}.get(
                    answer.get("route"), "经历")
                lines.append(f"根据{source}推测《{item['value']}》的同类。")
                lines.extend(levels)
            continue
        if answer.get("route") == "weights":
            if item["kind"] == "concept":
                features = "、".join(item["matched"])
                peers = "、".join(f"《{name}》" for name in item["peers"])
                label = f"（可能是{item['category']}）" if item["category"] else "（未命名）"
                if item["relation"] == "作品分组":
                    common = f"都有{features}。" if features else ""
                    lines.append(f"推测同类　{peers}{label}。{common}")
                else:
                    basis = "按题设" if item["hypothetical"] else "根据经历中的"
                    lines.append(f"{basis}{features}推测，《{item['value']}》与{peers}同类{label}。")
                continue
            if item["kind"] == "association":
                label = ("共同" if item.get("shared") else "") + item["relation"]
                lines.append(f"{label}　{item['value']}（{'、'.join(item['evidence'])}）")
                continue
            if item["kind"] == "pattern":
                lines.append(_pattern_line(item) + "  " + "、".join(item["days"]))
                continue
            if item["kind"] == "repeated_activity":
                dates = "、".join(item["days"])
                lines.append(f"重复活动　{item['value']}（{dates}，尚未确认为习惯）")
                continue
            if item.get("qualifier") == "玩" and item.get("positive"):
                lines.append(f"你说过喜欢玩{item['value']}。是否属于游戏还没确认。")
                continue
            lines.append(f"已学　{polarity}{item['value']}")
            continue
        sources = "、".join(f"#{i}" for i in ids)
        details = f"来源 {sources}"
        if "support_sources" in item and item["training_sources"] != ids:
            trained = "、".join(f"#{i}" for i in item["training_sources"])
            details = f"当前依据 {sources}，训练来源 {trained}"
        lines.append(f"{reason}　{polarity}{item['value']}（{details}）")
    return "\n".join(lines)
