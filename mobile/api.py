"""Authenticated TLS-only LAN API. Never expose the desktop controller or its session token."""
import asyncio
from collections import deque
import ipaddress
import json
import re
import secrets
from time import monotonic, time

from .protocol import Completion, Fault, MODEL, packet, parse_body


_RANGES = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")))
_LIMIT = 65536


def network(address, prefix):
    interface = ipaddress.IPv4Interface((address, prefix))
    if (not any(interface.network.subnet_of(r) for r in _RANGES)
            or (interface.network.num_addresses > 2 and interface.ip in (
                interface.network.network_address, interface.network.broadcast_address))):
        raise ValueError("请选择本机的局域网 IPv4 地址。")
    return interface.network


def _header(scope, name, default=b""):
    values = [v for k, v in scope["headers"] if k.lower() == name]
    if len(values) > 1:
        raise Fault("重复的请求头。", 401 if name == b"authorization" else 400)
    return values[0] if values else default


async def _read(scope, receive):
    if _header(scope, b"content-type").split(b";")[0].strip().lower() != b"application/json":
        raise Fault("请使用 application/json。", 415)
    length = _header(scope, b"content-length")
    if length and (not re.fullmatch(rb"[0-9]{1,10}", length) or int(length) > _LIMIT):
        raise Fault("请缩短对话。", 413)
    payload = bytearray()
    while True:
        event = await receive()
        if event["type"] != "http.request":
            raise Fault("请求已断开。")
        payload.extend(event.get("body", b""))
        if len(payload) > _LIMIT:
            raise Fault("请缩短对话。", 413)
        if not event.get("more_body"):
            break
    if length and int(length) != len(payload):
        raise Fault("请求长度不符。")
    return parse_body(payload)


async def _start(send, status, media=b"application/json"):
    headers = [(b"content-type", media + b"; charset=utf-8"), (b"cache-control", b"no-store"),
               (b"x-content-type-options", b"nosniff")]
    if status == 401:
        headers.append((b"www-authenticate", b'Bearer realm="ACA"'))
    if status == 429:
        headers.append((b"retry-after", b"5"))
    await send({"type": "http.response.start", "status": status, "headers": headers})


async def _json(send, status, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    await _start(send, status)
    await send({"type": "http.response.body", "body": payload})


class MobileAPI:
    def __init__(self, chat, key, address, prefix, port):
        if not key or not key.isascii():
            raise ValueError("缺少手机访问密钥。")
        self.lan = network(address, prefix)
        self.host = f"{address}:{port}".encode()
        self.chat = chat
        self._key = key.encode()
        self._attempts = deque()
        self._running = None
        self._models = {"object": "list", "data": [
            {"id": MODEL, "object": "model", "created": int(time()), "owned_by": "local"}]}

    def _authorize(self, scope):
        client = scope.get("client")
        if (scope["scheme"] != "https" or not client or ipaddress.ip_address(client[0]) not in self.lan
                or _header(scope, b"host") != self.host
                or _header(scope, b"origin", b"https://" + self.host) != b"https://" + self.host
                or _header(scope, b"sec-fetch-site", b"none") not in (b"none", b"same-origin")
                or any(k.lower().startswith((b"forwarded", b"x-forwarded-")) for k, _ in scope["headers"])):
            raise Fault("仅支持本机局域网直连。", 403)
        scheme, _, value = _header(scope, b"authorization").partition(b" ")
        if scheme.lower() != b"bearer" or not secrets.compare_digest(self._key, value):
            raise Fault("请检查访问密钥。", 401)
        if scope["query_string"]:
            raise Fault("没有这个接口。", 404)

    async def _route(self, scope, receive, send):
        self._authorize(scope)
        path = scope["path"].removesuffix("/")
        if (scope["method"], path) == ("GET", "/v1/models"):
            await _json(send, 200, self._models)
            return
        if (scope["method"], path) != ("POST", "/v1/chat/completions"):
            raise Fault("没有这个接口。", 404)
        retry = _header(scope, b"idempotency-key")
        if retry and not re.fullmatch(rb"[!-~]{1,128}", retry):
            raise Fault("请求标识无效。")
        try:
            turn = await asyncio.wait_for(_read(scope, receive), 12)
        except asyncio.TimeoutError:
            raise Fault("接收请求超时。", 408) from None
        if self._key in turn.text.encode():
            raise Fault("访问密钥只能填写在客户端的认证设置里。")
        # A disconnected client may leave a write in progress. Only the actual
        # worker finishing frees the slot. Model discovery never waits for Codex.
        if self._running is not None and not self._running.done():
            raise Fault("上次请求尚未完成。", 429)
        now = monotonic()
        while self._attempts and self._attempts[0] < now - 60:
            self._attempts.popleft()
        if len(self._attempts) >= 30:
            raise Fault("请求过于频繁，请稍后重试。", 429)
        self._attempts.append(now)
        work = asyncio.get_running_loop().run_in_executor(None, self.chat.answer, turn, retry.decode() or None)
        self._running = work
        work.add_done_callback(self._finished)
        completion = Completion()
        if not turn.stream:
            await _json(send, 200, completion.full(await asyncio.shield(work)))
            return
        await _start(send, 200, b"text/event-stream")
        while not work.done():
            if not (await asyncio.wait({work}, timeout=8))[0]:
                await send({"type": "http.response.body", "body": b": waiting\n\n", "more_body": True})
        try:
            chunks = list(completion.stream(work.result()))
        except Exception as exc:
            fault = exc if isinstance(exc, Fault) else Fault("本轮未能完成。", 500)
            chunks = [packet(fault.payload()), b"data: [DONE]\n\n"]
        for i, chunk in enumerate(chunks):
            await send({"type": "http.response.body", "body": chunk, "more_body": i + 1 < len(chunks)})

    def _finished(self, work):
        # A disconnected requester may never consume the result or exception.
        if not work.cancelled():
            work.exception()
        if self._running is work:
            self._running = None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            raise RuntimeError("HTTP only")
        try:
            await self._route(scope, receive, send)
        except Fault as exc:
            await _json(send, exc.status, exc.payload())
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception:
            await _json(send, 500, Fault("本轮未能完成。", 500).payload())

    async def close(self):
        if self._running is not None:
            await asyncio.wait({self._running})
        self.chat.close()
