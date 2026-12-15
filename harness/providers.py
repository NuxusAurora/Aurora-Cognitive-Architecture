"""Explicit, single-question providers. No dependency on memory, prompts or a project directory."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import os
import re
import secrets
import shutil
import socket
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit

from .contracts import Cancelled, Problem, fields, string

MAX_REPLY = 1_048_576
_ENDPOINTS = {"chat": "/chat/completions", "responses": "/responses"}


@contextmanager
def _response_window(connection, deadline, cancelled):
    """Bound the whole response, including a peer that keeps a socket alive by trickling data."""
    if cancelled.is_set():
        raise Cancelled("已停止等待。")
    connection.connect()
    sock = connection.sock
    done = Event()

    def watch():
        while not done.is_set():
            left = deadline - monotonic()
            if cancelled.is_set() or left <= 0:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                # On Windows shutdown alone does not wake an already waiting
                # recv. HTTPResponse also owns a makefile reference, so release
                # the socket handle once and disarm the original owner's close.
                with suppress(OSError):
                    socket.close(sock.detach())
                return
            done.wait(min(left, 0.1))

    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        if not cancelled.is_set() and monotonic() < deadline:
            yield
        else:
            raise TimeoutError
    finally:
        done.set()
        watcher.join()
        if cancelled.is_set():
            raise Cancelled("已停止等待，已发送的请求仍可能在服务端运行。") from None
        if monotonic() >= deadline:
            raise TimeoutError from None


@dataclass(frozen=True)
class Connection:
    base: str
    model: str
    protocol: str
    key: str = field(repr=False)

    @classmethod
    def create(cls, data):
        fields(data, "base", "model", "protocol", "key")
        base = string(data.get("base"), "接口地址", 400).rstrip("/")
        model = string(data.get("model"), "模型名", 120)
        key = string(data.get("key", ""), "API 密钥", 4096, optional=True)
        protocol = string(data.get("protocol", "chat"), "协议", 20)
        if protocol not in _ENDPOINTS:
            raise Problem("请选择 Chat Completions 或 Responses。")
        if (not re.fullmatch(r"[\w.:@/+-]+", model) or (key and not re.fullmatch(r"[!-~]+", key))):
            raise Problem("请检查模型名或密钥，不能包含空格或控制字符。")
        if not re.fullmatch(r"[!-~]+", base) or any(ch in base for ch in "?#@\\"):
            raise Problem("接口地址不能含参数、凭据或特殊字符。")
        try:
            parsed = urlsplit(base)
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            raise Problem("接口地址或端口无效。") from None
        if (not host or parsed.scheme not in ("https", "http") or port == 0 or
                not re.fullmatch(r"[A-Za-z0-9.:-]+", host)):
            raise Problem("请输入包含协议与主机的完整接口地址。")
        if parsed.scheme == "http" and host not in ("127.0.0.1", "::1", "localhost"):
            raise Problem("远程模型需要 HTTPS。本机模型可用 http://127.0.0.1 连接。")
        if parsed.path.endswith(_ENDPOINTS[protocol]):
            base = base[:-len(_ENDPOINTS[protocol])]
        elif parsed.path.endswith(tuple(_ENDPOINTS.values())):
            raise Problem("接口路径与所选协议不一致。")
        return cls(base, model, protocol, key)

    @property
    def host(self):
        return urlsplit(self.base).netloc

    def request(self, question):
        if self.protocol == "responses":
            return {"model": self.model, "input": question, "store": False}
        return {"model": self.model, "messages": [{"role": "user", "content": question}]}

    def answer(self, data):
        if self.protocol == "responses":
            if data.get("status") != "completed":
                raise Problem("模型回复不完整，请重试或缩短问题。")
            parts = [part["text"] for item in data["output"]
                     if item["type"] == "message" and item.get("role") == "assistant"
                     for part in item["content"] if part["type"] == "output_text"]
            return "\n".join(parts)
        choice = data["choices"][0]
        message = choice["message"]
        if (choice.get("finish_reason") not in (None, "stop") or message.get("tool_calls")
                or message.get("function_call") or message.get("role", "assistant") != "assistant"):
            raise Problem("没有收到完整的纯文本回答。")
        return message["content"]

    def ask(self, question, *, timeout=60, cancelled=None):
        parsed = urlsplit(self.base)
        client = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
        # No redirects, URL credentials, client-side proxy settings, cookies or history.
        host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        connection = client(host, parsed.port, timeout=timeout)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        try:
            body = json.dumps(self.request(question), ensure_ascii=False).encode("utf-8")
            with _response_window(connection, monotonic() + timeout, cancelled or Event()):
                connection.request("POST", parsed.path + _ENDPOINTS[self.protocol], body, headers)
                with connection.getresponse() as response:
                    if response.status in (401, 403):
                        raise Problem("鉴权失败，请检查密钥和模型权限。")
                    if response.status == 429:
                        raise Problem("请求受限，请检查可用额度或稍后重试。")
                    if response.status != 200:
                        raise Problem(f"模型服务返回 HTTP {response.status}，请检查地址、协议和模型名。")
                    raw = response.read(MAX_REPLY + 1)
            if len(raw) > MAX_REPLY:
                raise Problem("模型回复过长，已停止接收。")
            return checked_answer(self.answer(json.loads(raw.decode("utf-8"))))
        except (TimeoutError, socket.timeout):
            raise Problem("模型服务超时，请稍后重试。") from None
        except (OSError, HTTPException):
            raise Problem("无法连接模型，请检查网络、服务地址和证书。") from None
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError):
            raise Problem("未能解析模型回复，请核对所选协议。") from None
        finally:
            connection.close()


def checked_answer(text):
    if not isinstance(text, str) or not text.strip():
        raise Problem("没有收到文字回答。")
    return string(text, "模型回复", 32000)


def ask_codex(question):
    from codex_qa import ask_codex as call
    try:
        return checked_answer(call(question))
    except RuntimeError as exc:
        raise Problem(str(exc)) from None


@dataclass(frozen=True)
class Provider:
    key: str
    name: str
    detail: str
    ask: object = field(repr=False)
    remote: bool = True
    available: bool = True
    cancellable: bool = False

    def describe(self):
        return {"key": self.key, "name": self.name, "detail": self.detail,
                "remote": self.remote, "available": self.available, "cancellable": self.cancellable}


class Providers:
    """Register trusted handlers here. The web client can select only a known provider key."""

    def __init__(self, config, local, *, env=None):
        self.offline = config.offline
        self.items = {}
        self.temporary = None
        self.issue = None
        self.register(Provider("local", config.model_dir.name, "本地语言模型", local,
                               remote=False, available=(config.model_dir / "config.json").is_file(), cancellable=True))
        if self.offline:
            return
        self.register(Provider("codex", "Codex", "本机 CLI，使用已登录的账户", ask_codex,
                               available=shutil.which("codex") is not None))
        env = os.environ if env is None else env
        if env.get("ACA_HARNESS_MODEL"):
            try:
                api = Connection.create({"base": env.get("ACA_HARNESS_BASE_URL", "https://api.openai.com/v1"),
                                         "model": env["ACA_HARNESS_MODEL"],
                                         "protocol": env.get("ACA_HARNESS_PROTOCOL", "chat"),
                                         "key": env.get("ACA_HARNESS_API_KEY", "")})
                self.register(Provider("api", api.model, api.host, api.ask, cancellable=True))
            except Problem as error:
                self.issue = str(error)

    def register(self, provider):
        if provider.remote and self.offline:
            raise Problem("离线模式已禁用外部模型。")
        if provider.key in self.items:
            raise ValueError("重复的模型标识。")
        self.items[provider.key] = provider

    def connect(self, data):
        if self.offline:
            raise Problem("当前为离线模式。")
        api = Connection.create(data)
        # A stale tab must never authorize a replacement endpoint with the previous key.
        provider = Provider("session-" + secrets.token_hex(12), api.model, api.host, api.ask, cancellable=True)
        self.disconnect()
        self.register(provider)
        self.temporary = provider.key
        return provider.describe()

    def disconnect(self):
        self.items.pop(self.temporary, None)
        self.temporary = None

    def resolve(self, key):
        provider = self.items.get(key)
        if not provider:
            raise Problem("模型连接已变化，请重新选择。")
        if not provider.available:
            raise Problem("本机未找到所选模型或命令，请检查配置。")
        return provider
