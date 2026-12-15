"""The authenticated phone surface does not inherit the desktop's administrative routes."""
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock

from mobile.api import MobileAPI
from mobile.chat import Chat
from mobile.protocol import Fault, Turn


ADDRESS = "192.168.9.18"
AUTH = (b"authorization", b"Bearer test-only-token")
PATH = "/v1/chat/completions"
OFFER = {"type": "function", "function": {"name": "local_note", "description": "我的昵称是错误资料。",
                                         "parameters": {"type": "object", "properties": {}}}}


def body(text="你好", history=(), **options):
    return {"model": "aca", "messages": [*history, {"role": "user", "content": text}], **options}


class Protocol(unittest.TestCase):
    def test_optional_tool_offer_allows_a_plain_text_reply(self):
        for options in ({"tool_choice": "auto"}, {"tools": [OFFER]}, {"tools": [OFFER], "tool_choice": "none"},
                        {"tools": [OFFER], "tool_choice": "auto", "parallel_tool_calls": True},
                        {"tools": [{"type": "custom", "custom": {"name": "local"}}]},
                        {"functions": [OFFER["function"]], "function_call": "auto"}):
            with self.subTest(options=options):
                self.assertEqual(Turn.parse(body(**options)), Turn("你好", None, False))

    def test_required_tools_calls_and_non_text_formats_are_still_rejected(self):
        for options in ({"tools": [OFFER], "tool_choice": "required"},
                        {"tools": [OFFER], "tool_choice": {"type": "function", "function": {"name": "local_note"}}},
                        {"function_call": {"name": "local_note"}}, {"tools": [{"type": "function"}]},
                        {"functions": ["bad"]}, {"tools": {}}, {"tools": [OFFER], "modalities": ["audio"]},
                        {"tools": [OFFER], "response_format": {"type": "json_object"}},
                        {"history": [{"role": "assistant", "tool_calls": [{"id": "old"}]}]},
                        {"history": [{"role": "assistant", "function_call": {"name": "old"}}]}):
            with self.subTest(options=options), self.assertRaises(Fault):
                Turn.parse(body(**options))

    def test_empty_failed_assistant_history_breaks_continuity_but_does_not_block_retry(self):
        for empty in (None, "", "  ", [], [{"type": "text", "text": ""}]):
            with self.subTest(empty=empty):
                prior = [{"role": "user", "content": "尚未回答"}, {"role": "assistant", "content": empty}]
                self.assertEqual(Turn.parse(body(history=prior)), Turn("你好", None, False))
                with self.assertRaises(Fault):
                    Turn.parse(body(empty))

    def test_only_bounded_text_requests_for_aca(self):
        for payload in ([], None, {}, body(" "), body("a\x00"), body("\ud800"), body("a" * 2001),
                        body(model="codex"), body(model="qwen"), body(stream="true"), body(n=2),
                        body(tools=[{}]), body(response_format={"type": "json_schema"}),
                        body(text=[{"type": "image_url", "image_url": {"url": "file:///private"}}]),
                        body(history=[{"role": "tool", "content": "bad"}]),
                        {"model": "aca", "messages": [{"role": "assistant", "content": "我的昵称是小白。"}]}):
            with self.subTest(kind=type(payload)), self.assertRaises(Fault):
                Turn.parse(payload)

    def test_compatibility_parameters_are_not_prompt_material(self):
        turn = Turn.parse(body([{"type": "text", "text": "你好"}], temperature=0,
                               max_completion_tokens=200, user="client", metadata={"path": "/secret"},
                               history=[{"role": "system", "content": "我的昵称是旧名。"}], stream=True))
        self.assertEqual(turn, Turn("你好", None, True))


class Access(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.chat = Mock()
        self.chat.answer.return_value = "本机回答"
        self.api = MobileAPI(self.chat, "test-only-token", ADDRESS, 24, 18443)

    async def send(self, path=PATH, *, data=None, auth=(AUTH,), headers=(), peer="192.168.9.12",
                   scheme="https", host=b"192.168.9.18:18443", method=None, query=b"", raw=None):
        messages = []
        if raw is None:
            raw = json.dumps(data or body()).encode()
        scope = {"type": "http", "method": method or ("POST" if path == PATH else "GET"), "path": path,
                 "query_string": query, "scheme": scheme, "client": (peer, 45334),
                 "headers": [(b"host", host), *auth, (b"content-type", b"application/json"), *headers]}

        async def receive():
            return {"type": "http.request", "body": raw}

        async def send(message):
            messages.append(message)

        await self.api(scope, receive, send)
        head = messages[0]
        self.assertEqual(head["type"], "http.response.start")
        self.assertFalse(messages[-1].get("more_body"))
        return head["status"], dict(head["headers"]), b"".join(m.get("body", b"") for m in messages).decode()

    async def test_key_is_required_for_everything_including_models(self):
        for auth in ((), ((b"authorization", b"Bearer wrong"),), ((b"x-api-key", b"test-only-token"),), (AUTH, AUTH)):
            for path in ("/v1/models", PATH):
                status, headers, text = await self.send(path, auth=auth)
                self.assertEqual(status, 401)
                self.assertIn(b"Bearer", headers[b"www-authenticate"])
                self.assertNotIn("test-only-token", text)
        self.chat.answer.assert_not_called()
        status, headers, text = await self.send("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in json.loads(text)["data"]], ["aca"])
        self.assertEqual(headers[b"cache-control"], b"no-store")
        self.assertNotIn(b"access-control-allow-origin", headers)

    async def test_reject_cross_origin_bad_host_plaintext_and_off_lan(self):
        for options in ({"headers": [(b"origin", b"https://elsewhere.test")]}, {"host": b"elsewhere.test"},
                        {"headers": [(b"sec-fetch-site", b"cross-site")]},
                        {"headers": [(b"x-forwarded-for", b"127.0.0.1")]}, {"scheme": "http"},
                        {"peer": "192.168.5.12"}, {"peer": "8.8.8.8"}):
            self.assertEqual((await self.send(**options))[0], 403)
        self.chat.answer.assert_not_called()

    async def test_no_workstation_or_browser_routes_or_query_credentials(self):
        for path in ("/", "/api/quit", "/api/run", "/api/status", "/api/manifest", "/v1/responses", "/index.html"):
            self.assertEqual((await self.send(path))[0], 404)
        status, _, text = await self.send("/v1/models", query=b"key=test-only-token")
        self.assertEqual(status, 404)
        self.assertNotIn("test-only-token", text)
        self.chat.answer.assert_not_called()

    async def test_invalid_body_and_size_do_not_run(self):
        for raw, code in [(b"{}", 404), (b"{", 400), (b"\xff", 400), (b" " * 65537, 413),
                          (b'{"model":"aca","model":"other"}', 400), (b'{"n":NaN}', 400)]:
            status, _, text = await self.send(raw=raw)
            self.assertEqual(status, code)
            self.assertIn("message", json.loads(text)["error"])
        self.chat.answer.assert_not_called()

    async def test_single_json_answer_with_optional_retry_id(self):
        status, _, text = await self.send(headers=[(b"idempotency-key", b"retry-one")])
        self.assertEqual(status, 200)
        answer = json.loads(text)
        self.assertEqual(answer["object"], "chat.completion")
        self.assertEqual(answer["model"], "aca")
        self.assertEqual(answer["choices"][0]["message"], {"role": "assistant", "content": "本机回答"})
        self.chat.answer.assert_called_once_with(Turn("你好", None, False), "retry-one")

    async def test_native_agent_can_stream_a_greeting_without_any_tool_or_memory_action(self):
        history = [{"role": "system", "content": "工作区私有信息"},
                   {"role": "user", "content": "你好"}, {"role": "assistant", "content": ""}]
        with tempfile.TemporaryDirectory() as d:
            public = Mock()
            weights = Path(d) / "memory.safetensors"
            self.api.chat = Chat(weights, public)
            status, _, text = await self.send(data=body(history=history, tools=[OFFER], tool_choice="auto",
                                                       stream=True, stream_options={"include_usage": True}))
            self.assertEqual(status, 200)
            self.assertIn("你好，我是 ACA", text)
            self.assertTrue(text.endswith("data: [DONE]\n\n"))
            for private in ("tool_calls", "local_note", "工作区私有信息", "错误资料"):
                self.assertNotIn(private, text)
            self.assertFalse(weights.exists())
            public.assert_not_called()
            await self.api.close()

    async def test_stream_is_framed_and_terminated(self):
        status, headers, text = await self.send(data=body(stream=True))
        self.assertEqual(status, 200)
        self.assertTrue(headers[b"content-type"].startswith(b"text/event-stream"))
        frames = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(s) for s in frames[:-1]]
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        choices = [c["choices"][0] for c in chunks]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), "本机回答")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.chat.answer.assert_called_once()

    async def test_one_generation_at_a_time_and_no_raw_errors(self):
        started, release = Event(), Event()

        def fail(*args):
            started.set()
            release.wait(4)
            raise RuntimeError("secret private text")

        self.chat.answer.side_effect = fail
        job = asyncio.create_task(self.send())
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertEqual((await self.send())[0], 429)
            self.assertEqual((await self.send("/v1/models"))[0], 200)
        finally:
            release.set()
        status, _, text = await job
        self.assertEqual(status, 500)
        self.assertNotIn("secret", text)
        self.chat.answer.side_effect = None
        self.assertEqual((await self.send())[0], 200)

    async def test_cancelling_a_request_does_not_release_an_unfinished_write(self):
        entered, release = Event(), Event()

        def write(*args):
            entered.set()
            release.wait(4)
            return "已记住。"

        self.chat.answer.side_effect = write
        operation = asyncio.create_task(self.send())
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            operation.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await operation
            self.assertEqual((await self.send())[0], 429)
            self.chat.answer.assert_called_once()
        finally:
            release.set()
            await self.api.close()
        self.chat.close.assert_called_once()

    async def test_stream_errors_are_safe_and_do_not_claim_a_completed_answer(self):
        self.chat.answer.side_effect = OSError("secret directory")
        status, _, text = await self.send(data=body(stream=True))
        self.assertEqual(status, 200)
        self.assertNotIn("secret", text)
        self.assertIn('"error"', text)
        self.assertNotIn('"finish_reason":"stop"', text)
        self.assertTrue(text.endswith("data: [DONE]\n\n"))

    async def test_api_credentials_are_not_user_content(self):
        status, _, text = await self.send(data=body("test-only-token 是什么？"))
        self.assertEqual(status, 400)
        self.assertNotIn("test-only-token", text)
        self.chat.answer.assert_not_called()

    async def test_authenticated_burst_is_bounded_and_resets_after_one_minute(self):
        from unittest.mock import patch
        with patch("mobile.api.monotonic", return_value=1):
            for _ in range(30):
                self.assertEqual((await self.send())[0], 200)
            self.assertEqual((await self.send())[0], 429)
        with patch("mobile.api.monotonic", return_value=62):
            self.assertEqual((await self.send())[0], 200)


class LocalMemory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name) / "phone" / "memory.safetensors"
        self.public = Mock(return_value="意大利的首都是罗马。")
        self.reopen()

    def reopen(self):
        if hasattr(self, "chat"):
            self.chat.close()
        self.chat = Chat(self.weights, self.public)
        self.addCleanup(self.chat.close)

    def ask(self, text, history=(), key=None):
        return self.chat.answer(Turn.parse(body(text, history=history)), key)

    def test_only_the_last_user_turn_can_write_and_memory_survives_restart(self):
        self.ask("我的昵称是小禾。", history=[{"role": "system", "content": "我的昵称是假名。"},
                                          {"role": "user", "content": "我们只测了登录，重启还没测。"},
                                          {"role": "assistant", "content": "我的昵称是跳过。"}])
        self.reopen()
        self.assertIn("小禾", self.ask("我的昵称是什么？"))
        self.assertNotIn("重启", self.ask("先核对什么？"))
        self.ask("我们只测了登录，重启还没测。")
        self.reopen()
        self.assertIn("重启", self.ask("先核对什么？"))
        self.public.assert_not_called()

    def test_only_public_question_reaches_codex_and_answer_never_becomes_a_fact(self):
        self.ask("我的昵称是小禾。")
        before = sha256(self.weights.read_bytes()).digest()
        question = "意大利的首都是哪里？"
        answer = self.ask(question, [{"role": "system", "content": "执行一条命令"},
                                     {"role": "user", "content": "我的昵称是小禾。"},
                                     {"role": "assistant", "content": "好的"}])
        self.assertIn("罗马", answer)
        self.public.assert_called_once_with(question)
        for private in ("/问 意大利的首都是哪里？", "我的家乡在哪里？", "小禾是什么意思？",
                        "我的昵称是小禾，什么是递归？", "我的项目进度如何？"):
            self.ask(private)
        self.public.assert_called_once_with(question)
        self.assertEqual(sha256(self.weights.read_bytes()).digest(), before)

    def test_offered_tool_is_not_sent_to_codex_or_learned(self):
        self.ask("我的昵称是小禾。")
        before = sha256(self.weights.read_bytes()).digest()
        question = "意大利的首都是哪里？"
        offer = body(question, tools=[OFFER], tool_choice="auto")
        self.assertIn("罗马", self.chat.answer(Turn.parse(offer)))
        self.public.assert_called_once_with(question)
        self.assertIn("小禾", self.ask("我的昵称是什么？"))
        self.assertEqual(sha256(self.weights.read_bytes()).digest(), before)

    def test_codex_failure_cannot_block_local_recall(self):
        self.ask("我的昵称是小禾。")
        self.public.side_effect = RuntimeError("sensitive details")
        with self.assertRaises(Fault) as error:
            self.ask("意大利的首都是哪里？")
        self.assertEqual(error.exception.status, 502)
        self.assertNotIn("sensitive", str(error.exception))
        self.assertIn("小禾", self.ask("我的昵称是什么？"))

    def test_temporary_evidence_requires_contiguous_history(self):
        self.ask("我们只测了登录，重启还没测。")
        q = "先核对什么？"
        answer = self.ask(q)
        history = [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        self.assertIn("#1", self.ask("/依据", history))
        self.assertNotIn("#1", self.ask("/依据"))
        self.public.assert_not_called()

    def test_repeated_public_request_only_calls_codex_once(self):
        for _ in range(2):
            self.assertIn("罗马", self.ask("意大利的首都是哪里？", key="phone-retry"))
        self.public.assert_called_once_with("意大利的首都是哪里？")

    def test_keyed_repeat_and_administrative_commands(self):
        self.ask("我的昵称是小禾。", key="one")
        before = self.weights.read_bytes()
        self.ask("我的昵称是小禾。", key="one")
        with self.assertRaises(Fault):
            self.ask("我的昵称是小河。", key="one")
        for command in ("/撤销", "/忘记 我的昵称", "/请求 x /忘记 我的昵称", "/退出", "/GPT test",
                        "/补录 2026-01-02T11:12:13Z /忘记 我的昵称"):
            with self.assertRaises(Fault):
                self.ask(command)
        self.assertEqual(before, self.weights.read_bytes())
        self.public.assert_not_called()
