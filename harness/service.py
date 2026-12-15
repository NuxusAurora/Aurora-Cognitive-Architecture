"""Single-writer controller. Only explicit model questions can leave the local learner."""
from dataclasses import dataclass, field
from threading import Event, Lock
from time import perf_counter

from .catalog import confirmed_commands, find_tool, tools_for
from .compute import Compute
from .contracts import Cancelled, Problem, count, fields, string
from .providers import Providers, checked_answer
from .scenarios import SCENARIOS, select_cases


class Busy(Problem):
    pass


@dataclass
class _Job:
    client: str
    token: str
    stoppable: bool
    cancelled: Event = field(default_factory=Event)
    progress: dict | None = None


class Service:
    def __init__(self, config, *, compute=None, env=None):
        self.config = config
        self.compute = compute or Compute(config)
        self.providers = Providers(config, self._local, env=env)
        self._gate = Lock()
        self._active = None
        self.closed = False

    def _local(self, question, *, cancelled):
        return self.compute.call({"op": "generate", "text": question}, self._report, cancelled)

    def _report(self, data):
        self._active.progress = data

    def _compute(self, data):
        return self.compute.call(data, self._report, self._active.cancelled)

    def manifest(self):
        config = self.config
        return {"readOnly": config.read_only, "personal": config.personal,
                "space": config.weights.name if config.read_only else config.weights.parent.name,
                "offline": config.offline, "tools": tools_for(config),
                "confirmCommands": confirmed_commands(config),
                "scenarios": [c.describe() for c in SCENARIOS],
                "providers": [p.describe() for p in self.providers.items.copy().values()],
                "temporary": self.providers.temporary, "issue": self.providers.issue}

    def status(self, client):
        try:
            size = self.config.weights.stat().st_size
        except FileNotFoundError:
            size = 0
        except OSError:
            size = None
        active = self._active
        return {"resources": self.compute.status(), "weightBytes": size, "busy": active is not None,
                "progress": active.progress if active and active.client == client else None}

    def cancel(self, client, token):
        active = self._active
        if not active or active.client != client or active.token != token or not active.stoppable:
            raise Problem("没有可以停止的操作。")
        active.cancelled.set()
        return {"stopping": True}

    def run(self, client, token, data):
        if not self._gate.acquire(blocking=False):
            raise Busy("另一项操作正在运行，请等它结束后再试。")
        try:
            if self.closed:
                raise Problem("工作台已经关闭。")
            op = string(data.get("op"), "操作", 24)
            # Never reuse a cancellation signal across requests or tabs.
            self._active = _Job(client, token, op == "evaluate")
            self._report({"phase": op})
            start = perf_counter()
            try:
                result = self._dispatch(client, op, data)
            except Cancelled:
                result = {"cancelled": True}
            return {"data": result, "duration": round((perf_counter() - start) * 1000, 1),
                    "resources": self.compute.status()}
        finally:
            self._active = None
            self._gate.release()

    def _dispatch(self, client, op, data):
        if op in ("turn", "tool"):
            if op == "tool":
                fields(data, "op", "key", "confirm", "version")
                tool = find_tool(self.config, data.get("key"))
                text = tool["command"]
                ask = False
            else:
                fields(data, "op", "text", "ask", "confirm", "version")
                text = string(data.get("text"), "内容")
                ask = data.get("ask", False)
                if type(ask) is not bool:
                    raise Problem("请选择有效的记忆模式。")
            if self.config.read_only and not ask:
                raise Problem("当前权重只读，请使用查询。")
            if not ask and text.split(maxsplit=1)[0] in confirmed_commands(self.config):
                if data.get("confirm") is not True:
                    raise Problem("请先确认对当前记忆的更改。")
            version = data.get("version")
            if version is not None:
                version = string(version, "记忆版本", 64)
            return self._compute({"op": "turn", "client": client, "text": text, "ask": ask,
                                  "version": version})
        if op == "library":
            fields(data, "op", "search", "offset")
            return self._compute({"op": op, "search": string(data.get("search", ""), "搜索词", 120, optional=True),
                                  "offset": count(data.get("offset", 0), "起始位置", 1000000)})
        if op == "trace":
            fields(data, "op", "text", "version")
            return self._compute({"op": op, "text": string(data.get("text"), "问题"),
                                  "version": string(data.get("version"), "记忆版本", 64)})
        if op == "evaluate":
            fields(data, "op", "case")
            select_cases(data.get("case"))
            return self._compute(data)
        if op == "model":
            return self._answer(client, data)
        if op == "connect":
            fields(data, "op", "connection")
            provider = self.providers.connect(data.get("connection"))
            return {"provider": provider, "manifest": self.manifest()}
        if op == "disconnect":
            fields(data, "op", "key")
            if not self.providers.temporary or self.providers.temporary != data.get("key"):
                raise Problem("连接已更改，请刷新后重新选择。")
            self.providers.disconnect()
            return {"manifest": self.manifest()}
        if op == "retention":
            fields(data, "op", "seconds")
            seconds = count(data.get("seconds"), "空闲秒数", 86400)
            if not seconds:
                raise Problem("空闲回收时间至少为一秒。")
            self.compute.idle_seconds = seconds
            self.compute.expire()
            return {}
        fields(data, "op")
        if op == "release":
            self.compute.release()
            return {}
        if op == "reset":
            return self._compute({"op": op})
        raise Problem("不支持这项操作。")

    def _answer(self, client, data):
        fields(data, "op", "provider", "text", "confirm", "compare")
        text = string(data.get("text"), "问题", 4000)
        provider = self.providers.resolve(string(data.get("provider"), "模型", 64))
        if provider.remote and data.get("confirm") is not True:
            raise Problem("请先确认要发送给外部模型的内容。")
        compare = data.get("compare", False)
        if type(compare) is not bool:
            raise Problem("对照选项无效。")
        result = {"event": "model", "provider": provider.name, "remote": provider.remote}
        self._active.stoppable = provider.cancellable
        if compare:
            self._report({"phase": "compare"})
            result["memory"] = self._compute({"op": "turn", "client": client, "ask": True,
                                              "text": string(text, "对照问题")})
        self._report({"phase": "model"})
        if provider.cancellable:
            answer = provider.ask(text, cancelled=self._active.cancelled)
        else:
            answer = provider.ask(text)
        if isinstance(answer, dict):
            result["signature"] = answer.get("signature")
            answer = answer.get("text")
        result["message"] = checked_answer(answer)
        return result

    def maintain(self):
        if self._gate.acquire(blocking=False):
            try:
                self.compute.expire()
            finally:
                self._gate.release()

    def close(self):
        with self._gate:
            self.closed = True
            self.compute.release()
            self.providers.disconnect()
