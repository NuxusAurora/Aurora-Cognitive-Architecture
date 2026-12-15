"""A real loopback HTTP peer records exactly what crossed the model boundary."""
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading
import time
import unittest

from harness.contracts import Config, Problem
from harness.providers import Connection, MAX_REPLY, Provider, Providers
from harness.service import Service


class Peer(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, data, self.headers.get("Authorization")))
        if self.server.hold:
            self.server.waiting.set()
            self.server.hold.wait(5)
        self.send_response(self.server.code)
        if self.server.code == 302:
            self.send_header("Location", self.server.base + "/redirected")
        self.end_headers()
        time.sleep(self.server.delay)
        try:
            self.wfile.write(self.server.reply)
        except OSError:
            pass


class ProviderTests(unittest.TestCase):
    def setUp(self):
        peer = HTTPServer(("127.0.0.1", 0), Peer)
        peer.code = 200
        peer.delay = 0
        peer.hold = None
        peer.waiting = threading.Event()
        peer.base = f"http://127.0.0.1:{peer.server_port}/v1"
        peer.requests = []
        peer.reply = json.dumps({"choices": [{"message": {"role": "assistant", "content": "四十二"}}]}).encode()
        thread = threading.Thread(target=peer.serve_forever, args=(0.03,), daemon=True)
        thread.start()
        self.addCleanup(peer.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(peer.shutdown)
        self.peer = peer
        self.values = {"base": peer.base, "model": "small-v1", "key": "FAKE-TEST-ONLY"}
        self.config = Config(Path("never-opened"), Path("missing"))

    def test_one_question_no_history_and_no_automatic_write(self):
        service = Service(self.config, env={})
        self.addCleanup(service.close)
        result = service.run("tab", "one", {"op": "connect", "connection": self.values})
        key = result["data"]["provider"]["key"]
        self.assertFalse(self.peer.requests)
        self.assertNotIn(self.values["key"], json.dumps(service.manifest()))
        request = {"op": "model", "text": "6 × 7？", "provider": key}
        with self.assertRaises(Problem):
            service.run("tab", "no", request)
        for extra in ({"messages": []}, {"weights": "state"}, {"confirm": "false"}, {"memory": "private"}):
            with self.assertRaises(Problem):
                service.run("tab", "bad", {**request, "confirm": True, **extra})
        self.assertFalse(self.peer.requests)
        result = service.run("tab", "yes", {**request, "confirm": True})
        self.assertEqual(result["data"]["message"], "四十二")
        self.assertEqual(self.peer.requests, [("/v1/chat/completions", {
            "model": "small-v1", "messages": [{"role": "user", "content": "6 × 7？"}]}, "Bearer FAKE-TEST-ONLY")])
        self.assertEqual(service.compute.starts, 0)
        service.run("tab", "two", {"op": "connect", "connection": {**self.values, "key": ""}})
        with self.assertRaises(Problem):
            service.run("tab", "stale", {**request, "confirm": True})
        self.assertEqual(len(self.peer.requests), 1)

    def test_responses_and_no_key(self):
        api = Connection.create({"base": self.peer.base + "/responses", "model": "family/test:latest",
                                 "protocol": "responses"})
        self.peer.reply = json.dumps({"status": "completed", "output": [
            {"type": "reasoning", "content": [{"type": "output_text", "text": "ignore"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "罗马"}]}
        ]}).encode()
        self.assertEqual(api.ask("意大利的首都？"), "罗马")
        self.assertEqual(self.peer.requests, [("/v1/responses", {"input": "意大利的首都？",
                                                                "model": api.model, "store": False}, None)])

    def test_credential_is_not_reused_for_a_different_host(self):
        providers = Providers(self.config, None, env={"ACA_HARNESS_BASE_URL": self.peer.base,
                              "ACA_HARNESS_MODEL": "default", "OPENAI_API_KEY": "IGNORE"})
        self.assertEqual(providers.resolve("api").ask("test"), "四十二")
        self.assertIsNone(self.peer.requests[-1][-1])
        self.assertNotIn(self.values["key"], repr(Connection.create(self.values)))
        self.assertNotIn("key", repr(Connection.create(self.values)))

    def test_no_redirect_no_error_echo_no_incomplete_or_large_replies(self):
        api = Connection.create(self.values)
        for status, body in [(302, b"SECRET"), (401, b"SECRET"), (429, b"SECRET"), (500, b"SECRET"),
                             (200, b"SECRET"), (200, b"X" * (MAX_REPLY + 1)),
                             (200, b'{"choices":[{"message":{"tool_calls":[1],"content":"SECRET"}}]}'),
                             (200, b'{"choices":[{"finish_reason":"length","message":{"content":"SECRET"}}]}')]:
            self.peer.code, self.peer.reply = status, body
            with self.assertRaises(Problem) as caught:
                api.ask("test")
            self.assertNotIn("SECRET", str(caught.exception))
        self.assertEqual(len(self.peer.requests), 8)

    def test_timeout(self):
        self.peer.delay = 0.1
        with self.assertRaisesRegex(Problem, "超时"):
            Connection.create(self.values).ask("test", timeout=0.025)

    def test_only_owner_can_stop_waiting_for_http_and_next_call_is_clean(self):
        api = Service(self.config, env={})
        self.addCleanup(api.close)
        key = api.providers.connect(self.values)["key"]
        request = {"op": "model", "provider": key, "text": "6×7", "confirm": True}
        gate = self.peer.hold = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(api.run, "a", "job", request)
            try:
                self.assertTrue(self.peer.waiting.wait(3))
                for identity in [("b", "job"), ("a", "stale")]:
                    with self.assertRaises(Problem):
                        api.cancel(*identity)
                api.cancel("a", "job")
                self.assertTrue(job.result(2)["data"]["cancelled"])
            finally:
                gate.set()
        self.assertEqual(api.run("a", "next", request)["data"]["message"], "四十二")
        self.assertEqual(len(self.peer.requests), 2)

    def test_invalid_url_and_offline_mode(self):
        for bad in ("", "https://", "http://example.com", "https://site:99999", "file:///etc",
                    "https://x/?api_key=foo", "https://test#other", "https://user:pass@site", "http://localhost.evil"):
            with self.subTest(bad=bad), self.assertRaises(Problem):
                Connection.create({**self.values, "base": bad})
        providers = Providers(Config(Path("x"), Path("x"), offline=True), None,
                              env={"ACA_HARNESS_MODEL": "test"})
        self.assertEqual(list(providers.items), ["local"])
        with self.assertRaises(Problem):
            providers.connect(self.values)
        with self.assertRaises(Problem):
            providers.register(Provider("extra", "test", "", str))
        self.assertFalse(self.peer.requests)
