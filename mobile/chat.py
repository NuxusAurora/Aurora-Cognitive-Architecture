"""Single-user mobile memory. Use the existing personal/public boundary unchanged."""
from collections import OrderedDict
from hashlib import sha256
import json
from time import monotonic

from .protocol import Fault


_ALLOWED = {"/问", "/记住", "/进度", "/下一步", "/依据", "/为什么", "/偏好", "/习惯", "/简报", "/取消"}


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).digest()


class Chat:
    """One writer. The API serializes answer calls, including closing a pending turn."""

    def __init__(self, weights, public_answer):
        self.weights = weights
        self.public_answer = public_answer
        self.session = self.previous = None
        self.receipts = OrderedDict()

    def _end(self):
        if self.session is not None:
            self.session.handle("/退出")
        self.previous = self.session = None

    def close(self):
        self._end()
        self.receipts.clear()

    def _open(self, previous):
        # A new app conversation shares durable memory, never a pending correction.
        if not previous or self.previous != _digest(previous):
            self._end()
        if self.session is None:
            from brain.personal_session import PersonalSession
            from brain.service_store import ServiceStore
            self.session = PersonalSession(ServiceStore(self.weights, "ACA 手机"), gpt=self.public_answer)
            self.session.start()
        return self.session

    def _answer(self, turn):
        command = turn.text.split(maxsplit=1)[0]
        # /GPT and /请求 can override or wrap routing. Neither is a phone capability.
        if command.startswith("/") and command not in _ALLOWED:
            raise Fault("手机端不支持此命令。可用 /问、/记住、/进度、/下一步 或 /依据。")
        if turn.text.lower().rstrip("。！!.") in {"你好", "您好", "hi", "hello"}:
            self._end()
            return "你好，我是 ACA。可以告诉我你的昵称或项目进度，也可以直接问公共知识问题。"
        from brain.memory_language import display
        result = self._open(turn.previous).handle(turn.text)
        if not result or result["event"] == "memory_error":
            raise Fault("记忆操作未能完成，请先查询当前记录。", 503)
        if result["event"] == "gpt_error":
            raise Fault("Codex 暂时无法回答，本机记忆仍可用。", 502)
        if result["event"] == "gpt":
            return result["message"].strip()
        return display(result).strip()

    def answer(self, turn, key=None):
        now = monotonic()
        while self.receipts and next(iter(self.receipts.values()))[0] < now - 600:
            self.receipts.popitem(last=False)
        token = _digest(key) if key else None
        if token in self.receipts:
            _, fingerprint, answer = self.receipts[token]
            if fingerprint != _digest((turn.previous, turn.text)):
                raise Fault("此请求标识已用于其他内容。", 409)
            return answer
        try:
            answer = self._answer(turn)
            if not answer:
                raise Fault("本轮没有可用的回答。", 503)
        except Exception:
            self._end()
            raise
        self.previous = _digest((turn.text, answer))
        if token:
            self.receipts[token] = (now, _digest((turn.previous, turn.text)), answer)
            if len(self.receipts) > 64:
                self.receipts.popitem(last=False)
        return answer
