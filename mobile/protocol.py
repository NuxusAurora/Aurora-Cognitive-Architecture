"""A single non-generative model behind a text-only Chat Completions interface."""
from dataclasses import dataclass
import json
import time
from uuid import uuid4

MODEL = "aca"


class Fault(Exception):
    """Only messages explicitly safe for the caller may cross this boundary."""

    def __init__(self, message="请求格式无效。", status=400):
        super().__init__(message)
        self.status = status

    def payload(self):
        kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(
            self.status, "server_error" if self.status >= 500 else "invalid_request_error")
        return {"error": {"message": str(self), "type": kind, "param": None, "code": self.status}}


def _content(value, *, allow_empty=False):
    if allow_empty and (value is None or value == []):
        return None
    if isinstance(value, list):
        if not value or any(not isinstance(p, dict) or p.get("type") != "text"
                            or not isinstance(p.get("text"), str) for p in value):
            raise Fault("只接受文字消息。")
        value = "\n".join(p["text"] for p in value)
    if allow_empty and isinstance(value, str) and not value.strip():
        return None
    if not isinstance(value, str) or "\x00" in value or not value.strip():
        raise Fault("请提供非空文字。")
    try:
        value.encode()
    except UnicodeError:
        raise Fault() from None
    return value.strip()


def _check_text_reply(data):
    # An agent can advertise functions on every turn. In auto mode ACA always
    # chooses a text response. Never copy these descriptions into a Turn.
    for field in ("tool_choice", "function_call"):
        if data.get(field) not in (None, "auto", "none"):
            raise Fault("ACA 只返回文字，请关闭强制工具调用。")
    for field in ("tools", "functions"):
        offers = data.get(field)
        if offers is None:
            continue
        if not isinstance(offers, list):
            raise Fault("工具列表格式无效。")
        for offer in offers:
            if not isinstance(offer, dict):
                raise Fault("工具声明格式无效。")
            if field == "tools":
                kind = offer.get("type")
                if kind not in ("function", "custom"):
                    raise Fault("工具类型不支持。")
                offer = offer.get(kind)
            if not isinstance(offer, dict) or not isinstance(offer.get("name"), str) or not offer["name"].strip():
                raise Fault("工具名称无效。")
    if data.get("response_format") not in (None, {"type": "text"}):
        raise Fault("ACA 仅支持文字，请关闭结构化输出。")
    if data.get("modalities") not in (None, ["text"]):
        raise Fault("ACA 仅支持文字输出。")


def parse_body(raw):
    def reject(_):
        raise Fault()

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise Fault()
        return obj

    try:
        return Turn.parse(json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=reject))
    except (ValueError, OverflowError, RecursionError):
        raise Fault() from None


@dataclass(frozen=True)
class Turn:
    text: str
    previous: tuple | None
    stream: bool

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise Fault()
        if data.get("model") != MODEL:
            raise Fault("模型名称请填写 aca。", 404)
        stream = data.get("stream", False)
        n = data.get("n", 1)
        if type(stream) is not bool or type(n) is not int or n != 1:
            raise Fault("只支持每次返回一个回答。")
        _check_text_reply(data)
        items = data.get("messages")
        if not isinstance(items, list) or not 1 <= len(items) <= 128:
            raise Fault("请发送 1 到 128 条消息。")
        if any(not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant", "developer")
               or item.get("tool_calls") or item.get("function_call") for item in items):
            raise Fault("仅支持文字消息。")
        if items[-1]["role"] != "user":
            raise Fault("最后一条必须是用户消息。")
        text = _content(items[-1].get("content"))
        if len(text) > 2000:
            raise Fault("ACA 单次输入最多 2000 字。", 413)
        previous = None
        if len(items) >= 3 and items[-3]["role"] == "user" and items[-2]["role"] == "assistant":
            # A failed turn may be serialized as an empty assistant message.
            # It cannot establish continuity, but a fresh user turn is valid.
            answer = _content(items[-2].get("content"), allow_empty=True)
            if answer is not None:
                previous = (_content(items[-3].get("content")), answer)
        return cls(text, previous, stream)


def packet(payload):
    return ("data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n").encode()


class Completion:
    def __init__(self):
        self.info = {"id": "chatcmpl-" + uuid4().hex, "model": MODEL, "created": int(time.time())}

    def full(self, text):
        msg = {"role": "assistant", "content": text}
        return {**self.info, "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]}

    def stream(self, text):
        # Commit the one ACA operation before publishing any part of its result.
        for delta, reason in (({"role": "assistant"}, None), ({"content": text}, None), ({}, "stop")):
            yield packet({**self.info, "object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})
        yield b"data: [DONE]\n\n"
