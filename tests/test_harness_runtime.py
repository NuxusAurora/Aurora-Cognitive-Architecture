"""Loopback, job ownership, extension and process lifetime contracts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from harness.__main__ import configuration, parser
from harness.catalog import TOOLS, Tool
from harness.compute import Compute
from harness.contracts import Config, Problem
from harness.providers import Provider
from harness.server import LocalServer
from harness.service import Busy, Service


class Workspace(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = Config(self.root / "memory.safetensors", self.root / "absent-model")

    def service(self, config=None, **options):
        api = Service(config or self.config, env={}, **options)
        self.addCleanup(api.close)
        return api


class ServerTests(Workspace):
    def setUp(self):
        super().setUp()
        self.api = self.service()
        server = self.server = LocalServer(self.config, service=self.api)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.headers = {"Content-Type": "application/json", "Origin": server.url,
                        "X-ACA-Client": "test", "X-ACA-Job": "job", "X-ACA-Token": server.token}

    def request(self, route, body=None, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        try:
            conn.request("GET" if body is None else "POST", route, body, {**self.headers, **headers})
            reply = conn.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            conn.close()

    def test_listens_locally_and_serves_only_application_assets(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        status, headers, text = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(self.server.token.encode(), text)
        self.assertNotIn(b"__SESSION_TOKEN__", text)
        self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("/app.js")[0], 200)
        for path in ("/../server.py", "/%2e%2e/README.md", "/api/manifest", "/weights", "/web/"):
            self.assertEqual(self.request(path)[0], 404)
        for extra in ({"Host": "example.org"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.request("/", **extra)[0], 403)
            self.assertEqual(self.request("/api/status", {}, **extra)[0], 403)
        self.assertFalse(self.api.compute.starts)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_post_boundaries_unknown_actions_and_no_implicit_quit(self):
        self.assertEqual(self.request("/api/manifest", {}, **{"X-ACA-Token": "bad"})[0], 403)
        self.assertEqual(self.request("/api/status", {}, **{"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.request("/api/run", b"x" * 65537)[0], 413)
        for body in (b"[]", b"{", b"\xff", {"op": "unknown"}, {"op": "library", "path": "x"},
                     {"op": "turn", "text": "x", "ask": 1}, {"op": "retention", "seconds": True}):
            self.assertEqual(self.request("/api/run", body)[0], 400)
        self.assertEqual(self.request("/api/quit", {})[0], 400)
        self.assertEqual(self.request("/api/cancel", {"job": "none"})[0], 400)
        self.assertEqual(self.request("/api/other", {})[0], 404)
        self.assertEqual(self.request("/api/manifest", {})[0], 200)
        self.assertFalse(json.loads(self.request("/api/status", {})[2])["busy"])
        self.assertEqual(self.api.compute.starts, 0)


class ControllerTests(Workspace):
    def test_entry_and_manifest_are_lightweight(self):
        code = ("from harness.__main__ import configuration, parser; from harness.server import LocalServer; "
                "import sys; s = LocalServer(configuration(parser().parse_args(['--offline']))); "
                "assert not s.service.status('t')['resources']['loaded']; s.service.manifest(); s.server_close(); "
                "assert not {'torch', 'transformers', 'brain.live_session', 'brain.language'} & sys.modules.keys()")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=20)
        for args in (["--weights", str(self.config.weights)], ["--idle-seconds", "0"], ["--port", "65536"],
                     ["check", "--state", str(self.root)], ["--case", "all"], ["check", "--personalize"]):
            with self.subTest(args=args), self.assertRaises(Problem):
                configuration(parser().parse_args(args))
        self.assertFalse(self.config.weights.exists())

    def test_readonly_permissions_and_confirmation_precede_any_engine_load(self):
        reader = self.service(replace(self.config, read_only=True))
        self.assertEqual(reader.manifest()["tools"], [])
        for cmd in ({"op": "tool", "key": "undo", "confirm": True}, {"op": "turn", "text": "我喜欢折纸。"}):
            with self.assertRaises(Problem):
                reader.run("t", "id", cmd)
        writer = self.service(replace(self.config, personal=True))
        for text in ("/忘记 我的名字", "/忘表达 试试", "/压缩", "/撤销", "/请求 1 /忘记 我的昵称",
                     "/补录 2025-06-10 /忘记 我的昵称", "/请求 1 /补录 2025-06-10 /忘记 我的昵称"):
            with self.subTest(text=text), self.assertRaises(Problem):
                writer.run("t", "id", {"op": "turn", "text": text})
        self.assertFalse(reader.compute.starts or writer.compute.starts)

    def test_benchmark_ignores_user_files_and_reopens_its_own_learner(self):
        from harness.benchmark import benchmark
        self.config.weights.write_bytes(b"untouched")
        report = benchmark(self.config, 3)
        self.assertEqual(report["queries"]["count"], 3)
        self.assertLessEqual(report["queries"]["medianMs"], report["queries"]["p95Ms"])
        self.assertFalse(report["startup"]["loaded"])
        self.assertTrue(report["reopened"]["verified"])
        self.assertFalse(report["released"]["loaded"])
        self.assertEqual(report["released"]["workerRss"], 0)
        self.assertNotIn("generation", report)
        self.assertEqual(self.config.weights.read_bytes(), b"untouched")
        self.assertEqual(list(self.root.iterdir()), [self.config.weights])
        for args in (["bench", "--rounds", "0"], ["bench", "--weights", str(self.config.weights)],
                     ["bench", "--personalize"], ["bench", "--case", "all"], ["check", "--with-local"]):
            with self.subTest(args=args), self.assertRaises(Problem):
                configuration(parser().parse_args(args))

    def test_registry_extends_manifest_and_enforces_destructive_tool_confirmation(self):
        api = self.service()
        more = Tool("future", "新工具", "测试登记", "/新工具", changes=True)
        with patch("harness.catalog.TOOLS", (*TOOLS, more)), patch.object(api.compute, "call", return_value={}) as call:
            self.assertIn(more.key, [t["key"] for t in api.manifest()["tools"]])
            with self.assertRaises(Problem):
                api.run("t", "x", {"op": "tool", "key": more.key})
            call.assert_not_called()
            api.run("t", "x", {"op": "tool", "key": more.key, "confirm": True})
            self.assertEqual(call.call_args.args[0]["text"], more.command)
        with self.assertRaises(Problem):
            api.run("t", "x", {"op": "tool", "key": more.key})

    def test_busy_progress_is_private_and_no_concurrent_release(self):
        api = self.service()
        started, leave = Event(), Event()

        def answer(text):
            started.set()
            self.assertTrue(leave.wait(5))
            return text + "!"

        extra = Provider("echo", "测试", "可替换", answer, remote=False)
        api.providers.register(extra)
        self.assertIn(extra.describe(), api.manifest()["providers"])
        with self.assertRaises(ValueError):
            api.providers.register(extra)
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(api.run, "owner", "j", {"op": "model", "provider": "echo", "text": "输入"})
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(api.status("owner")["progress"], {"phase": "model"})
                self.assertIsNone(api.status("other")["progress"])
                with self.assertRaises(Busy):
                    api.run("owner", "x", {"op": "release"})
                with self.assertRaises(Problem):
                    api.cancel("owner", "j")
                with patch.object(api.compute, "expire") as expire:
                    api.maintain()
                    expire.assert_not_called()
            finally:
                leave.set()
            self.assertEqual(job.result()["data"]["message"], "输入!")
        self.assertFalse(api.status("owner")["busy"])
        self.assertFalse(api.compute.starts)

    def test_cancel_during_local_model_loading_terminates_only_generator(self):
        self.config.model_dir.mkdir()
        (self.config.model_dir / "config.json").write_text("{}", encoding="utf-8")
        api = self.service()
        started = Event()
        generator = api.compute.generator
        original = generator._start

        def start():
            original()
            started.set()

        with patch.object(generator, "_start", start), ThreadPoolExecutor(1) as pool:
            job = pool.submit(api.run, "a", "j", {"op": "model", "provider": "local", "text": "测试"})
            self.assertTrue(started.wait(5))
            api.cancel("a", "j")
            self.assertTrue(job.result(8)["data"]["cancelled"])
        self.assertIsNone(generator.pid)
        self.assertIsNone(generator.pipe)
        self.assertFalse(api.compute.memory.starts)
        self.assertFalse(self.config.weights.exists())

    def test_spawn_release_expire_and_reload_from_disk(self):
        now = [0]
        compute = Compute(self.config, clock=lambda: now[0])
        api = self.service(compute=compute)
        api.run("a", "id", {"op": "reset"})
        self.assertFalse(compute.starts)
        api.run("a", "id", {"op": "turn", "text": "我的昵称是小禾。"})
        self.assertEqual(compute.starts, 1)
        self.assertIsNone(compute.generator.pid)
        now[0] += 21
        api.maintain()
        self.assertIsNotNone(compute.memory.pid)
        api.run("a", "id", {"op": "retention", "seconds": 20})
        self.assertFalse(compute.status()["loaded"])
        self.assertIsNone(compute.memory.process)
        self.assertEqual(compute.status()["workerRss"], 0)
        api.run("a", "id", {"op": "turn", "text": "不对，是小河。"})
        reply = api.run("a", "id", {"op": "turn", "text": "我的昵称是什么？", "ask": True})
        self.assertIn("小禾", reply["data"]["message"])
        self.assertEqual(compute.starts, 2)
        api.run("a", "id", {"op": "release"})
        self.assertIsNone(compute.memory.pipe)
        self.assertFalse(compute.status()["loaded"])
        api.close()
        with self.assertRaises(Problem):
            api.run("a", "id", {"op": "library"})
