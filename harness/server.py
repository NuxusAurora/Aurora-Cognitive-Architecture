"""Loopback-only application. Fixed assets and authenticated, same-origin JSON requests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Thread

from .contracts import Problem, fields, string
from .service import Busy, Service


_WEB = Path(__file__).with_name("web")
_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
_MAX_BODY = 65536


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = False
    request_queue_size = 12

    def __init__(self, config, port=0, service=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host
        self.token = secrets.token_urlsafe(32)
        self.service = service or Service(config)

    def service_actions(self):
        self.service.maintain()

    def handle_error(self, request, client_address):
        # Never include the request, question or service response in server diagnostics.
        pass

    def server_close(self):
        super().server_close()
        if hasattr(self, "service"):
            self.service.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "ACA"
    sys_version = ""
    timeout = 10

    def log_message(self, *_):
        pass

    def _send(self, status, body, media="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", media + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                         "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message):
        self._send(status, _encode({"error": message}))

    def _same_origin(self):
        return (self.headers.get_all("Host") == [self.server.host]
                and self.headers.get("Origin", self.server.url) == self.server.url
                and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none"))

    def do_GET(self):
        if not self._same_origin():
            return self._error(403, "请直接打开本机工作台。")
        name = "index.html" if self.path == "/" else self.path.removeprefix("/")
        if not re.fullmatch(r"[a-z0-9-]+\.(css|js|svg)|index\.html", name):
            return self._error(404, "页面不存在。")
        path = _WEB / name
        if path.is_symlink() or not path.is_file():
            return self._error(404, "文件不存在。")
        content = path.read_bytes()
        if name == "index.html":
            content = content.replace(b"__SESSION_TOKEN__", self.server.token.encode())
        self._send(200, content, _TYPES[path.suffix])

    def do_POST(self):
        token = self.headers.get("X-ACA-Token", "")
        if not self._same_origin() or not secrets.compare_digest(token.encode(), self.server.token.encode()):
            return self._error(403, "连接已过期，请刷新本机工作台。")
        if (self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers
                or len(self.headers.get_all("Content-Length", [])) != 1):
            return self._error(400, "需要带长度的 JSON 请求。")
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= _MAX_BODY:
                return self._error(413, "请求太长，请缩短内容。")
            raw = self.rfile.read(length)
            if len(raw) != length:
                return self._error(400, "未能完整接收请求。")
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise Problem("需要 JSON 对象。")
            client = string(self.headers.get("X-ACA-Client"), "会话标识", 80)
            service = self.server.service
            if self.path == "/api/manifest":
                result = service.manifest()
            elif self.path == "/api/status":
                result = service.status(client)
            elif self.path == "/api/run":
                job = string(self.headers.get("X-ACA-Job"), "操作标识", 80)
                result = service.run(client, job, data)
            elif self.path == "/api/cancel":
                fields(data, "job")
                result = service.cancel(client, string(data.get("job"), "操作标识", 80))
            elif self.path == "/api/quit":
                if data.get("confirm") is not True:
                    raise Problem("请先确认退出。")
                if service.status(client)["busy"]:
                    raise Busy("请等待当前操作结束。")
                self._send(200, _encode({"closed": True}))
                Thread(target=self.server.shutdown, daemon=True).start()
                return
            else:
                return self._error(404, "接口不存在。")
            payload = _encode(result)
        except Busy as exc:
            return self._error(409, str(exc))
        except Problem as exc:
            return self._error(400, str(exc))
        except (ValueError, OverflowError, RecursionError):
            return self._error(400, "内容格式无效，请检查输入。")
        except Exception:
            return self._error(500, "请求未能完成，请核对当前状态后再试。")
        self._send(200, payload)
