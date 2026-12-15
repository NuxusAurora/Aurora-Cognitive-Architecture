"""Optional shared turn handling for the standalone and explicitly linked clients."""
from dataclasses import dataclass
from datetime import datetime, timezone
import re
import time

from .associations import portable_question
from .dialogue import public_cue, public_request, query_weights
from .domain import clean
from .observations import correction, forget_request, observations
from .progress import (active_projects, forget_progress, progress_answer, progress_change, progress_question,
                       progress_terms)
from .response_style import (Selection, choose_style, one_turn, present, style_changes,
                             style_related, style_word, subject)
from .service_habits import briefing, candidate, choice, confirmed, habit_reply, habit_status
from .service_records import Change, OPTIONS, SCOPES, STYLES, latest, resolve


@dataclass(frozen=True)
class Pending:
    kind: str
    version: str
    value: object


def _reply(event, message, **info):
    return {"event": event, "message": message, **info}


def _timestamp(text):
    if text == "未知":
        return None
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("事件时间需要 UTC 偏移。")
    return int(parsed.timestamp() * 1_000_000)


def _envelope(text, now):
    """The caller keeps the original input to authenticate retries and audit corrections."""
    request_id, occurred = None, now
    if text.startswith("/请求 "):
        _, request_id, text = text.split(maxsplit=2)
    if text.startswith("/补录 "):
        _, stamp, text = text.split(maxsplit=2)
        occurred = _timestamp(stamp)
        if occurred is not None and occurred > now:
            raise ValueError("不能补录未来的经历。")
    return request_id, occurred, text


class PersonalSession:
    def __init__(self, store, gpt=None, *, clock=time.time, policy="rules", render=True, habits=True,
                 window=30, presenter=present, ledger_guard=None, local_answers=None):
        if policy not in {"off", "rules", "full"} or window not in (None, 30):
            raise ValueError("不支持的个人行为对照。")
        self.store, self.provider, self.clock = store, gpt, clock
        self.local_answers = local_answers
        self.policy, self.render, self.habits, self.window = policy, render, habits, window
        self.presenter, self.ledger_guard = presenter, ledger_guard
        self.scopes = store.lease.scopes if store.lease else SCOPES
        self.pending = self.last = self.original = None
        self.closed = False
        self.turn = 0

    def start(self):
        identity = self.store.start(create=self.store.lease is None)
        return {"personalized": True, "learner": identity, "policy": self.policy,
                "read_only": self.store.read_only, "learning": not self.store.read_only,
                "scopes": list(self.scopes), "gpt_enabled": self.provider is not None,
                "local_answers": self.local_answers is not None}

    def _clear(self):
        self.pending = self.last = self.original = None

    def handle(self, line):
        """None delegates an out-of-scope request to an offline legacy client."""
        text = line.strip()
        if not text:
            return None
        self.turn += 1
        if text in {"/退出", "/exit"} or self.closed:
            self._clear()
            self.closed = True
            return {"event": "end"}
        if text == "/取消":
            self._clear()
            return _reply("cancelled", "已取消。")
        try:
            if self.store.identity is None:
                self.start()
            snapshot = self.store.view()
            if text.split(maxsplit=1)[0] in {"/依据", "/为什么"}:
                result = self._explain(snapshot, text.partition(" ")[2])
            else:
                pending, self.pending = self.pending, None
                original, self.original = self.original, None
                self.last = None
                if pending and pending.version != snapshot.version:
                    if pending.kind != "correction" or correction(text, pending.value):
                        raise ValueError("记忆已变化，已取消上次待处理的请求。")
                    pending = None
                result = self._turn(snapshot, text, pending, original)
            if result is not None and result.get("after") is None:
                self.store.verify(snapshot)
            return result
        except (ValueError, OSError, RuntimeError, OverflowError) as error:
            self._clear()
            return _reply("memory_error", f"记忆操作失败。{error}")

    def _explain(self, snapshot, verify):
        if not self.last or self.last["version"] != snapshot.version:
            return _reply("explanation", "没有可核对的当前选择。")
        sources = self.store.sources(snapshot, self.last["evidence"], verify_input=verify or None)
        messages = {"one_turn": "按本次要求处理，不改变长期偏好。", "preference": "采用本人明确的回答偏好。",
                    "exception": "本题适用场景例外，优先于一般偏好。", "conflict": "依据有冲突，未自行选择。",
                    "no_evidence": "没有适用的依据，保留默认。", "withdrawn": "此前偏好已经撤回。",
                    "disabled": "已关闭个人选择。", "confirmed": "采用本人确认的习惯。",
                    "profile": "从当前主体的个人字段读回。",
                    "progress": "依据已报告的进度，只建议核对未决项。",
                    "meaning": "仅比较本人给出的表达反馈，未写入个人偏好。",
                    "discovery": "根据之前改口后的实际选择询问，尚未确认。",
                    "objection": "用户反例只会阻止选择，不指定其他答案。",
                    "rephrase": "没有可靠选择，未展示猜测。"}
        lines = [messages.get(self.last["reason"], "按本轮明确要求处理。")]
        if self.last["presentation"] == "unsafe":
            lines.append("无法可靠缩写，已保留完整回答。")
        for row in sources["facts"]:
            source = row.get("source", "只有当前权重，无法核验原始来源")
            replaces = "，取代 " + "、".join(f"#{n}" for n in row["replaces"]) if row["replaces"] else ""
            matched = ("，原输入摘要一致" if row.get("input_matches") else "，原输入摘要不符") if "input_matches" in row else ""
            lines.append(f"#{row['id']} {source}{replaces}{matched}。")
        return _reply("explanation", "\n".join(lines), decision=self.last, sources=sources)

    def _decision(self, snapshot, selection, presentation):
        self.last = {"action": selection.action, "reason": selection.reason,
                     "evidence": list(selection.evidence), "presentation": presentation,
                     "version": snapshot.version}
        return self.last

    def _provider(self, snapshot, question, choice=None):
        provider = self.local_answers if choice is not None and self.local_answers is not None else self.provider
        if not question or provider is None:
            return _reply("help", "未启用外部问答或缺少问题。")
        self.store.verify(snapshot)
        turn = self.turn
        try:
            answer = provider(question)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError
        except (ValueError, RuntimeError, OSError):
            if provider is self.local_answers:
                return _reply("gpt_error", "本地模型未返回完整回答。本轮没有写入记忆。")
            return _reply("gpt_error", "问答暂不可用。本轮没有写入记忆。")
        self.store.verify(snapshot)
        if self.closed:
            return {"event": "end"}
        if self.turn != turn:
            return _reply("cancelled", "已放弃过期的回答。")
        if choice is None:
            return _reply("gpt", answer, provider="explicit")
        self.original = (snapshot.version, question, answer)
        return self._show(snapshot, question, answer, choice)

    def _show(self, snapshot, question, answer, choice):
        shown, result = self.presenter(answer, choice.action, question=question, enabled=self.render)
        if self.local_answers is not None:
            return _reply("language", shown, provider="local", signature=getattr(self.local_answers, "signature", None),
                          decision=self._decision(snapshot, choice, result))
        return _reply("gpt", shown, provider="public", decision=self._decision(snapshot, choice, result))

    @staticmethod
    def _private_terms(snapshot):
        for row in snapshot.profile.select("repair"):
            if row.value:
                from .repair import Repair
                item = Repair.read(snapshot.profile.identity, row)
                yield item.text
                yield item.response
        for row in snapshot.profile.select("meaning"):
            if row.value:
                from .meaning_signal import Signal
                signal = Signal.read(snapshot.profile.identity, row)
                yield signal.text
                yield signal.partner
        yield from progress_terms(snapshot.profile)

    def _ask(self, snapshot, text, temporary=None, *, clarified=False):
        if (not self.provider and self.local_answers is None) or not public_request(
                snapshot.model, text, private_terms=self._private_terms(snapshot),
                ledger_guard=self.ledger_guard):
            return _reply("private", "这条问题保留在本地，目前没有足够的记忆回答。")
        if self.policy == "off" or "style" not in self.scopes:
            choice = Selection(temporary, "one_turn") if temporary else Selection("default", "disabled")
        else:
            choice = choose_style(snapshot.profile.records, subject(text), temporary)
        if choice.reason == "conflict" and not clarified:
            self.pending = Pending("style", snapshot.version, text)
            return _reply("clarify", "回答偏好有冲突。这次要简短还是详细？也可回复「默认」。",
                          decision=self._decision(snapshot, choice, "pending"))
        return self._provider(snapshot, text, choice)

    def preview(self, snapshot, text, *, public=False):
        """Read only. The public branch is used with a supplied answer, never a live agent."""
        if public:
            return self._ask(snapshot, text)
        return self._turn(snapshot, "/问 " + text.strip(), None, None)

    def _progress(self, snapshot, text, kind, *, named=None):
        records = snapshot.profile.records if self.policy != "off" else ()
        action, message, evidence = progress_answer(records, text, kind, named=named)
        if action == "clarify":
            self.pending = Pending("project", snapshot.version, kind)
            return _reply("clarify", message)
        choice = Selection(action, "progress" if evidence else "no_evidence", evidence)
        return _reply("progress", message, decision=self._decision(snapshot, choice, "local"))

    def _preferences(self, snapshot, text):
        topic = subject(text)
        rows = snapshot.profile.select("style", topic)
        record, conflict = resolve(rows)
        if topic and not conflict and (not record or not record.value):
            record, conflict = resolve(snapshot.profile.select("style", ""))
        if conflict:
            return _reply("preference", "同一范围的记录有冲突，无法确认当前偏好。")
        findings = []
        target = style_word(text)
        if record and record.value and (not target or target == record.value):
            self._decision(snapshot, Selection(record.value, "preference" if record.positive else "withdrawn",
                                               (record.number,)), "local")
            findings.append({"kind": "learned", "subject": "用户", "relation": "喜欢",
                             "value": STYLES[record.value], "positive": record.positive,
                             "sources": [record.number]})
        if "profile" in self.scopes and clean(text) in {"我喜欢什么", "我有哪些偏好", "我的偏好是什么"}:
            other = snapshot.model.answer("我喜欢什么？")["findings"]
            ids = snapshot.profile.profile_evidence(other)
            if ids and self.last:
                self.last["evidence"].extend(ids)
            elif ids:
                self._decision(snapshot, Selection("read", "profile", ids), "local")
            findings += other
        return {"event": "query", "result": {"kind": "answer" if findings else "unknown",
                "route": "weights", "findings": findings}}

    def _timeline(self, snapshot):
        lines = []
        for record in snapshot.profile.select("style"):
            when = (datetime.fromtimestamp(record.occurred / 1_000_000, timezone.utc).isoformat()
                    if record.occurred is not None else "发生时间未知")
            label = STYLES.get(record.value, "已移除")
            state = "不再喜欢" if not record.positive and record.value else ""
            lines.append(f"#{record.number} {when} {record.scope or '一般'}　{state}{label}")
        return _reply("timeline", "\n".join(lines) or "暂无回答偏好。")

    def _save(self, snapshot, raw, now, occurred, request_id, *, changes=(), edits=(), resolve_conflict=False):
        if self.store.read_only:
            return _reply("help", "当前权重只读。用 chat --learn --personalize 打开同一文件可更新。")
        entry = self.store.submit(snapshot, raw, now, changes=changes, edits=edits,
                                  occurred=occurred, request_id=request_id, resolve_conflict=resolve_conflict)
        if not entry:
            return _reply("unchanged", "当前记忆没有变化。")
        if entry.get("duplicate"):
            return _reply("unchanged", "该请求已处理。", **entry)
        if entry.get("receipt_only"):
            return _reply("unchanged", "没有匹配的记录。仅保存了请求回执。", **entry)
        if entry["operation"] == "forget":
            return _reply("forgotten", "已从当前权重移除。可撤销上一步。", **entry)
        if len(edits) == 1 and edits[0].key[1] not in {"喜欢", "习惯", "经历"}:
            self.pending = Pending("correction", entry["after"], edits[0].key)
        message = "已记住。"
        if changes and changes[0].kind == "style":
            current = self.store.view()
            latest_ids = {r.number for c in changes for r in latest(current.profile.select(c.kind, c.scope))}
            if not latest_ids.intersection(entry["events"]):
                message = "已补录较早的经历，当前偏好不变。"
            elif any(resolve(current.profile.select(c.kind, c.scope))[1] for c in changes):
                message = "已记录。时间或内容有冲突，暂不采用有争议的偏好。"
            else:
                message = "已更新回答偏好。"
        elif changes and changes[0].kind == "progress":
            message = "已记下进度。"
        elif changes and changes[0].kind == "habit":
            message = ("已确认，简报先看" + OPTIONS[changes[0].scope] + "。" if changes[0].positive
                       else "已停止使用这项选择。不会再用同一批经历询问。")
            if changes[0].positive or occurred != now:
                active = confirmed(self.store.view().profile.records)
                if not active or active.number not in entry["events"]:
                    message = "已记录这次决定。当前简报" + (
                        "先看" + OPTIONS[active.scope] + "。" if active else "保持默认顺序。")
        elif changes and changes[0].kind == "choice":
            message = f"本次先看{OPTIONS[changes[0].scope]}。"
            if self.habits and self.policy != "off":
                current = self.store.view()
                proposed = candidate(current.profile.records, entry["events"][-1], now,
                                     policy=self.policy, window=self.window)
                if proposed and current.version == entry["after"]:
                    option, evidence = proposed
                    self.pending = Pending("habit", current.version, proposed)
                    prompt = f"你在 {len(evidence)} 天主动做了相同选择。以后简报先看{OPTIONS[option]}吗？"
                    entry["proposal"] = {"option": option, "evidence": list(evidence), "prompt": prompt}
                    message += prompt + "请回复「确认」或「拒绝」。"
        return _reply("learned", message, **entry)

    def _report(self, snapshot, body):
        active = None
        if self.habits and self.policy != "off" and "habits" in self.scopes:
            active = confirmed(snapshot.profile.records)
        selected = (Selection(active.scope, "confirmed", (*active.evidence, active.number))
                    if active else Selection())
        message = briefing(body, selected.action if self.render else "default")
        if not message:
            return _reply("help", "用 /简报 概况：内容｜改动摘要：内容｜失败项：内容")
        return _reply("briefing", message, decision=self._decision(
            snapshot, selected, "ordered" if active and self.render else "unchanged"))

    def _respond_habit(self, snapshot, pending, raw, now):
        option, evidence = pending.value
        if candidate(snapshot.profile.records, max(evidence), now, policy=self.policy, window=self.window) != pending.value:
            raise ValueError("候选已不符合当前条件，不保存这次答复。")
        update = Change("habit", option, option, positive=habit_reply(raw), evidence=evidence)
        return self._save(snapshot, raw, now, now, None, changes=(update,))

    def _turn(self, snapshot, raw, pending, original):
        now = int(self.clock() * 1_000_000)
        request_id, occurred, text = _envelope(raw, now)
        command, *rest = text.split(maxsplit=1)
        body = rest[0].strip() if rest else ""
        if self.policy == "off" and command in {"/问", "/偏好", "/进度", "/下一步", "/习惯"}:
            return _reply("disabled", "此对照不使用个人记忆回答。")
        if pending and pending.kind == "habit" and habit_reply(raw) is not None:
            return self._respond_habit(snapshot, pending, raw, now)
        if command == "/简报":
            return self._report(snapshot, body)
        if command == "/偏好" and "style" in self.scopes:
            return self._timeline(snapshot)
        if command == "/确认偏好" and text == raw and "style" in self.scopes:
            value = style_word(body)
            if not value or not re.fullmatch(r"(?:讨论)?(?:架构|编程|代码|算法|数学|历史|科学|英语|语文|物理|设计|技术|写作|数据库|测试)?"
                                             r"(?:时|问题|一般)?\s*(?:简短|详细)(?:回答|回复)?[。！]?", body):
                return _reply("help", "请明确确认，例如 /确认偏好 简短回答 或 /确认偏好 架构 详细回答。")
            return self._save(snapshot, raw, now, now, None, changes=(Change("style", subject(body), value),),
                              resolve_conflict=True)
        if command == "/习惯" and "habits" in self.scopes:
            return _reply("habits", habit_status(snapshot.profile.records, now))
        if command in {"/选择", "/停止"} and "habits" in self.scopes:
            chosen = choice(body if command == "/选择" else "停止" + body, snapshot.profile.records, explicit=True)
            if not chosen:
                return _reply("help", "请指定「改动摘要」或「失败项」。")
            return self._save(snapshot, raw, now, occurred, request_id, changes=(chosen,))
        if command.lower() == "/gpt":
            return self._provider(snapshot, body)
        if text == "/撤销" and text == raw:
            if self.store.read_only:
                return _reply("help", "当前权重只读，无法撤销。")
            if set(self.scopes) != set(SCOPES):
                return _reply("help", "部分绑定时请从学习会话撤销，避免改动范围外的内容。")
            return _reply("undone", "已恢复上一步的个人记忆。", **self.store.restore(snapshot))
        if command == "/语言" and self.store.lease:
            return None
        if command in {"/进度", "/下一步"} and "progress" in self.scopes:
            name = clean(body).removesuffix("项目") if body else None
            return self._progress(snapshot, body, "status" if command == "/进度" else "next",
                                  named="" if name == "未命名" else name)
        local, explicit, erase = command == "/问", command == "/记住", command == "/忘记"
        if local or explicit or erase:
            if not body:
                return _reply("help", "请在命令后写出具体内容。")
            text = body
        elif text.startswith("/"):
            return _reply("help", "可用 /问、/记住、/忘记、/撤销、/依据、/取消、/GPT 或 /退出。")
        if pending and pending.kind == "style" and clean(text) in {
                "默认", "不知道", "随意", "都行", "简短", "详细", "简短回答", "详细回答"} and text == raw:
            return self._ask(snapshot, pending.value, style_word(text), clarified=True)
        if pending and pending.kind == "project" and raw == text:
            selected = clean(text).removesuffix("项目")
            selected = "" if selected == "未命名" else selected
            if selected in active_projects(snapshot.profile.records):
                return self._progress(snapshot, text, pending.value, named=selected)
        temporary = pending.value if pending and pending.kind == "temporary" else None
        if text == raw:
            if clean(text) in {"太长了", "太啰嗦了", "简短一点", "再短一点"} and original:
                if original[0] != snapshot.version:
                    raise ValueError("上次回答已过期。")
                return self._show(snapshot, *original[1:], Selection("brief", "one_turn"))
            once = one_turn(text)
            if once:
                if once[1]:
                    return self._ask(snapshot, once[1], once[0])
                self.pending = Pending("temporary", snapshot.version, once[0])
                return _reply("temporary", "仅用于下一次回答。")
        if "habits" in self.scopes and not local:
            chosen = choice(text, snapshot.profile.records, forget=erase)
            if chosen:
                return self._save(snapshot, raw, now, occurred, request_id, changes=(chosen,))
        if "progress" in self.scopes:
            progress = None
            if erase:
                try:
                    progress = forget_progress(text, snapshot.profile.records)
                except ValueError as error:
                    return _reply("help", str(error))
            elif not local:
                progress = progress_change(text, snapshot.profile.records)
            if progress:
                return self._save(snapshot, raw, now, occurred, request_id, changes=(progress,))
            kind = progress_question(text)
            if kind and not (erase or explicit):
                return self._progress(snapshot, text, kind)
        if "style" in self.scopes:
            if (clean(text) in {"我喜欢什么", "我的偏好是什么", "我有哪些偏好", "我的回答偏好是什么", "我喜欢怎样的回答"}
                    or re.fullmatch(r"我(?:还|现在|目前)?喜欢(?:简短|详细)(?:回答|回复)吗", clean(text))
                    or re.fullmatch(r"(?:我|讨论|关于).*?(?:偏好是什么|喜欢什么样的回答|喜欢怎么回答|喜欢怎样的回答)", clean(text))):
                if self.policy == "off":
                    return _reply("disabled", "此对照不使用个人记忆回答。")
                return self._preferences(snapshot, text)
            changes = () if local else style_changes(text, forget=erase, explicit=explicit)
            if changes:
                return self._save(snapshot, raw, now, occurred, request_id, changes=changes)
            if style_related(text) and not portable_question(text):
                return _reply("ignored", "未改动偏好。请明确说明是本次要求还是长期偏好。")
        elif style_related(text):
            return None
        if self.store.lease and "profile" not in self.scopes and (
                local or explicit or erase or portable_question(text) or observations(text)):
            return None
        if "profile" in self.scopes:
            if self.store.lease and local and not portable_question(text) and not re.search(r"我|你|本人|用户", text):
                return None
            if local or (not explicit and not erase and portable_question(text)):
                if self.policy == "off":
                    return _reply("disabled", "此对照不使用个人记忆回答。")
                reply = query_weights(snapshot.model, text)
                ids = snapshot.profile.profile_evidence(reply["result"].get("findings", []))
                if ids:
                    reply["decision"] = self._decision(snapshot, Selection("read", "profile", ids), "local")
                return reply
            edits = correction(text, pending.value) if pending and pending.kind == "correction" else ()
            edits = edits or (forget_request(text) if erase else observations(text))
            if edits:
                return self._save(snapshot, raw, now, occurred, request_id, edits=edits)
        if self.ledger_guard and not (local or explicit or erase) and not re.search(r"我|本人|用户", text):
            if self.ledger_guard(text, text.casefold()):
                return None
        if not (local or explicit or erase) and raw == text and public_cue(text):
            return self._ask(snapshot, text, temporary)
        if self.store.lease and raw == text and "profile" not in self.scopes:
            return None
        if self.store.lease and not (local or explicit or erase) and not text.startswith(("我", "你", "本人")):
            return None
        return _reply("ignored", "没有适用的本地记录或可确认的陈述。")
