"""Read-only projections of the v4 service. Keep receipts and internal identifiers off the wire."""
from collections import defaultdict

from brain.meaning_feedback import active_signals
from brain.meaning_signal import ACTIONS
from brain.progress import progress_answer
from brain.service_habits import confirmed
from brain.service_records import OPTIONS, STYLES, Profile, resolve


def _row(who, field, value, positive=True):
    return {"who": who, "field": field, "value": value, "positive": positive,
            "qualifier": None, "forget": None}


def personal_rows(model):
    profile = Profile.read(model)
    grouped = defaultdict(list)
    for rec in profile.records:
        if rec.kind in ("style", "progress"):
            grouped[rec.kind, rec.scope].append(rec)
    for (kind, scope), records in grouped.items():
        rec, conflict = resolve(records)
        name = "项目进度" if kind == "progress" else "回答偏好"
        if conflict:
            yield _row(scope or "通用", name, "记录冲突，暂不采用")
        elif rec and rec.value:
            if kind == "progress" and rec.positive:
                _, message, _ = progress_answer(records, "", "status", named=scope)
                yield _row("我们", name, message)
            elif kind == "style":
                yield _row(scope or "通用", name, STYLES[rec.value], rec.positive)
    habit = confirmed(profile.records)
    if habit:
        yield _row("用户", "简报顺序", "先看" + OPTIONS[habit.scope])
    signals, conflicts = active_signals(profile)
    for _, item in signals:
        if item.partner:
            yield _row("用户", "同义表达", f"{item.text}　≈　{item.partner}")
        else:
            yield _row("用户", "表达反馈", f"{item.text}　→　{ACTIONS[item.action]}")
    for term in sorted(conflicts):
        yield _row("用户", "反馈冲突", f"{term}　暂不采用")


def choice_basis(session, reply, version):
    """Only use the decision produced for this answer. Do not advance the session to explain it."""
    decision = reply.get("decision")
    if not decision and reply["event"] == "query":
        if any(item.get("sources") for item in reply["result"]["findings"]):
            decision = session.last
    if not decision or decision["reason"] == "profile" or reply["event"] == "explanation":
        return None
    if decision["version"] != version:
        return "记忆已变化，请重新提问。"
    labels = {"progress": "根据进度记录，未决事项仍需核实。", "preference": "根据明确的回答偏好。",
              "withdrawn": "此偏好已经撤回。", "meaning": "根据已有表达反馈。",
              "no_evidence": "没有可核对的记录。", "conflict": "记录有冲突，暂不选择。"}
    lines = [labels.get(decision["reason"], "根据当前个人记录与本次输入。")]
    if decision.get("evidence"):
        snapshot = session.store.view()
        if snapshot.version != version:
            return "记忆已变化，请重新提问。"
        facts = session.store.sources(snapshot, decision["evidence"][:12])["facts"]
        for item in facts:
            source = item.get("source", "只从权重解码，缺少本地来源")
            lines.append(f"记录 #{item['id']}　{source[:80]}")
    return "\n".join(lines)
