"""Translate the existing offline learning and trace APIs into bounded UI results."""
from brain.dialogue import query_weights
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from brain.observations import forget_request
from brain.preferences import QUALIFIERS, qualifier_map
from brain.routines import LIVE_KEYS

from .contracts import Problem, count, string
from .files import digest, history

PAGE = 24
_NAMES = {"用户": "我", "我们": "我们", "ACA": "你"}


def _forget_line(key, value):
    # Never present a delete control that would erase other values of the field.
    actor = _NAMES.get(key[0])
    if not actor:
        return None
    if key[1] in ("经历", "习惯"):
        line = value
    elif key[1] == "喜欢":
        line = actor + "喜欢" + value
    else:
        line = actor + "的" + key[1]
    edits = forget_request(line)
    if len(edits) == 1 and edits[0].key == key and edits[0].value in ("", value):
        if edits[0].value or key[1] not in ("经历", "习惯", "喜欢"):
            return "/忘记 " + line
    return None


def _rows(model, read_only):
    if model is None:
        return
    if model.format == "aca-content-v4":
        from .personal import personal_rows
        yield from personal_rows(model)
    # Decode the displayable fields one at a time. Rebuilding all training
    # targets would also materialize private v4 records and duplicate long histories.
    def read(key):
        if key not in model.keys:
            return []
        items = model.read(key)
        if items is None:
            raise Problem("当前字段无法可靠还原，请核对权重。")
        return items

    labels = qualifier_map(read(QUALIFIERS))
    for key in LIVE_KEYS:
        who, field = key
        for value, positive in reversed(read(key)):
            yield {"who": who, "field": field, "value": value, "positive": positive,
                   "qualifier": labels.get(value) if field == "喜欢" else None,
                   "forget": None if read_only else _forget_line(key, value)}


def _suggestion(reply):
    keys = [key for key in reply.get("fields", []) if tuple(key) in LIVE_KEYS]
    if len(keys) != 1:
        return None
    who, field = keys[0]
    if field == "喜欢":
        return "我喜欢什么？" if who == "用户" else None
    tail = {"习惯": "有什么习惯？", "经历": "有哪些经历？"}.get(field, f"的{field}是什么？")
    return _NAMES[who] + tail


def _summary(reply):
    event = reply["event"]
    if event == "memory_error":
        # OSError diagnostics from the underlying writer can contain private paths.
        message = reply.get("message", "")
        if "\\" in message or "[Errno" in message or "[WinError" in message:
            raise Problem("记忆读写失败，请检查可用空间和文件权限。")
        raise Problem(message[:300] or "记忆操作失败。")
    result = reply.get("result", {})
    message = display(reply)
    found = result.get("findings", [])
    simple = event == "query" and not {"inquiry", "goal", "recheck", "inquiry_note"}.intersection(reply)
    if simple and not found and result.get("kind") == "unknown":
        message = "还没有这条记忆。"
    elif simple and found and all(f.get("kind") == "learned" for f in found):
        lines = []
        for item in found:
            if item.get("qualifier"):
                break
            name, value = item["relation"], item["value"]
            if name == "喜欢":
                name = "喜欢" if item["positive"] else "不喜欢"
            lines.append(f"{name}　{value}")
        else:
            message = "\n".join(lines)
    response = {"event": event, "message": message[:16000] or "操作已完成。", "kind": result.get("kind")}
    if event == "learned" and "inquiry" not in reply:
        response["suggestion"] = _suggestion(reply)
    response["metrics"] = {k: reply[k] for k in
                           ("steps", "checked", "pages", "reused", "replayed", "cues", "old_bytes", "new_bytes")
                           if k in reply}
    return response


class Memory:
    """One transient conversation per active tab, and one explicitly selected file."""

    def __init__(self, config):
        self.config = config
        self.path = config.weights
        self.session = self.client = None

    def reset(self):
        if self.session:
            self.session.handle("/退出")
        self.session = self.client = None

    def _open(self, client):
        if self.session is not None and self.client == client:
            return self.session
        self.reset()
        if self.config.personal:
            from brain.episodic import EpisodeEncoder
            from brain.meaning_session import MeaningSession
            from brain.service_store import ServiceStore
            store = ServiceStore(self.path, "ACA Harness")
            session = MeaningSession(store, EpisodeEncoder())
        else:
            session = LearningSession(LiveWeights(self.path, "ACA Harness"))
        session.start()
        self.session, self.client = session, client
        return session

    def _read(self):
        model, version = LiveWeights(self.path, "ACA Harness / 查看").snapshot()
        if self.config.read_only and model is None:
            raise Problem("找不到所选权重文件，请检查启动路径。")
        if model is not None and not self.config.read_only:
            if self.config.personal != (model.format == "aca-content-v4"):
                raise Problem("主体类型和启动模式不匹配。v4 请使用 --personalize，其他版本请去掉该选项。")
        return model, version

    def read_only(self, text):
        model, version = self._read()
        reader = None
        if getattr(model, "format", None) == "aca-content-v4":
            del model
            from brain.personal_session import PersonalSession
            from brain.service_store import ServiceStore
            store = ServiceStore(self.path, "ACA Harness / 只读", read_only=True)
            reader = PersonalSession(store)
            reader.start()
            snapshot = store.view()
            reply = reader.preview(snapshot, text)
            store.verify(snapshot)
            version = snapshot.version
            del snapshot
        else:
            reply = query_weights(model, text)
        return self._result(text, reply, version, reader)

    @staticmethod
    def _result(text, reply, version, personal=None):
        result = {**_summary(reply), "version": version}
        if personal:
            from .personal import choice_basis
            result["basis"] = choice_basis(personal, reply, version)
        if reply["event"] == "query" and not result.get("basis"):
            result["question"] = text.removeprefix("/问 ").strip()
        return result

    def turn(self, client, text, *, ask=False, version=None):
        text = string(text, "内容")
        if self.config.read_only or ask:
            return self.read_only(text.removeprefix("/问 ").strip())
        if text.split(maxsplit=1)[0].lower() in ("/exit", "/退出", "/gpt", "/语言"):
            raise Problem("请从输入框下方选择模型，或点“新对话”结束本次会话。")
        before = digest(self.path)
        if version is not None and version != before:
            raise Problem("记忆已变化，请刷新后核对要操作的内容。")
        session = self._open(client)
        reply = session.handle(text)
        if not reply:
            raise Problem("请用完整的个人陈述或问题再试。")
        after = digest(self.path)
        result = self._result(text, reply, after, session if self.config.personal else None)
        # Starting a v4 learner may initialize an empty file. That alone is not a user edit.
        result["changed"] = after is not None and after != before and after == reply.get("after")
        return result

    def library(self, search="", offset=0):
        search = string(search, "搜索词", 120, optional=True).casefold()
        offset = count(offset, "起始位置", 1000000)
        model, version = self._read()
        items = []
        matched = total = 0
        for row in _rows(model, self.config.read_only):
            total += 1
            if search and search not in " ".join((row["who"], row["field"], row["value"])).casefold():
                continue
            if offset <= matched < offset + PAGE:
                items.append(row)
            matched += 1
        entries = history(self.path, version)
        if digest(self.path) != version:
            raise Problem("记忆已更新，请重新读取。")
        return {"items": items, "total": total, "matched": matched, "offset": offset, "limit": PAGE,
                "version": version, "format": getattr(model, "format", None), "history": entries}

    def trace(self, question, version):
        from brain.explanation import explain
        question = string(question, "问题")
        if not version or version != digest(self.path):
            raise Problem("这次回答对应的记忆已经变化，请重新提问。")
        report = explain(self.path, question)
        if report["sha256"] != version:
            raise Problem("追踪期间记忆发生了变化，请重新提问。")
        decision = report["decision"]
        sources = report["sources"]
        trace = {"version": version, "format": report["format"], "rule": decision["rule"],
                 "stop": decision["stop"], "criterion": decision.get("criterion"),
                 "history": sources["history"], "facts": sources["facts"][:12],
                 "sequences": len(report["sequences"])}
        if "focus" in report:
            focus = report["focus"]
            trace["focus"] = {k: focus[k] for k in ("key", "page", "position", "encoding", "margin",
                                                   "reconstructed", "error", "first", "second", "probability")}
            trace["focus"]["contributions"] = [n["contribution"] for n in focus["neurons"]]
        return trace
