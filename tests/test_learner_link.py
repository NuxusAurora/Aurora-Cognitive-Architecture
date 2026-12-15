"""Explicit opt-in, isolated scopes, cancellation and prior ledger compatibility."""
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from brain.episodic import EpisodeEncoder
from brain.learner_link import binding, linked_store
from brain.memory_language import display
from brain.personal_session import PersonalSession
from brain.runtime import open_brain
from brain.session import ChatSession
from test_learning_controls import CORE, COMPLETE, QUESTION, version
from test_personal_session import PersonalFixture


class LinkedClient(PersonalFixture):
    def setUp(self):
        super().setUp()
        self.directory = self.root / "ordinary"
        self.encoder = EpisodeEncoder()
        runtime = open_brain(self.directory, self.encoder, self.clock)
        self.fast, self.versions = runtime.__enter__()
        self.addCleanup(runtime.__exit__, None, None, None)
        self.learner = self.client()

    def bind(self, **opts):
        token = binding(self.directory, self.path, **opts)["confirm"]
        return binding(self.directory, self.path, confirm=token, **opts)

    def ordinary(self, provider=None):
        store = linked_store(self.directory, self.path, "ordinary", identity=self.fast.ledger.identity,
                             signature=self.encoder.signature)
        personal = PersonalSession(store, self.provider if provider is None else provider, clock=self.clock)
        return ChatSession(self.encoder, self.fast, self.versions, personal=personal)

    def test_preview_is_read_only_and_old_ledger_cannot_resurrect_a_removed_value(self):
        legacy = ChatSession(self.encoder, self.fast, self.versions)
        self.assertEqual(legacy.handle("我的昵称是旧名。")["event"], "stored")
        before = version(self.path)
        preview = binding(self.directory, self.path)
        self.assertEqual(preview["legacy_review"], [1])
        self.assertEqual(preview["legacy_conflicts"], [])
        self.assertEqual(preview["imports"], 0)
        self.assertEqual(version(self.path), before)
        with self.assertRaises(ValueError):
            self.ordinary()
        self.learn(self.learner, "我的昵称是新名。")
        revised = binding(self.directory, self.path)
        self.assertEqual(revised["legacy_conflicts"], [1])
        self.assertNotRegex(json.dumps(revised, ensure_ascii=False), "旧名|新名")
        self.assertFalse(binding(self.directory, self.path, scopes=["style"])["legacy_conflicts"])
        with self.assertRaisesRegex(ValueError, "过期"):
            binding(self.directory, self.path, confirm=preview["confirm"])
        self.assertEqual(self.bind()["status"], "bound")
        ordinary = self.ordinary()
        self.assertEqual(self.bind()["status"], "unchanged")
        self.assertIn("新名", display(ordinary.handle("我的昵称是什么？")))
        self.assertIn("旧名", display(legacy.handle("我的昵称是什么？")))
        self.learn(ordinary, "我的昵称是小禾。")
        self.assertIn("小禾", display(self.learner.handle("我的昵称是什么？")))
        self.assertEqual(ordinary.handle("/忘记 我的昵称")["event"], "forgotten")
        for session in (self.learner, ordinary):
            self.assertEqual(session.handle("我的昵称是什么？")["result"]["kind"], "unknown")
        self.assertEqual(self.fast.ledger.watermark(), 1)
        self.assertEqual(self.bind(unlink=True)["status"], "unbound")
        self.assertEqual(ordinary.handle("我喜欢简短回答。")["event"], "memory_error")
        self.assertIn("旧名", display(legacy.handle("我的昵称是什么？")))
        self.assertEqual(self.learner.handle("我的昵称是什么？")["result"]["kind"], "unknown")

    def test_preview_scopes_conflicts_and_keeps_the_legacy_values_private(self):
        legacy = ChatSession(self.encoder, self.fast, self.versions)
        for line in ("我喜欢简短回答。", "我喜欢围棋。", "我喜欢象棋。", "我的昵称是紫葵。"):
            self.assertEqual(legacy.handle(line)["event"], "stored")
        self.learn(self.learner, "我喜欢详细回答。", "我不喜欢围棋。", "我喜欢游泳。", "我的昵称是紫葵。")
        before = version(self.path)
        for scopes, expected in ((["style"], [1]), (["profile"], [2]), (["progress"], []),
                                 (["style", "profile"], [1, 2])):
            preview = binding(self.directory, self.path, scopes=scopes)
            self.assertEqual(preview["legacy_conflicts"], expected)
            self.assertEqual(preview["imports"], 0)
            self.assertNotRegex(json.dumps(preview, ensure_ascii=False), "紫葵|简短|详细|围棋|象棋|游泳")
        self.assertEqual(version(self.path), before)
        self.assertEqual(self.fast.ledger.watermark(), 4)

    def test_progress_swaps_and_ambiguity_are_local(self):
        self.bind()
        ordinary = self.ordinary()
        self.learn(self.learner, "我们只测了登录，重启还没测。")
        self.assertIn("重启还没测", display(ordinary.handle("上次测到哪了？")))
        self.assertIn("先测试重启", display(ordinary.handle("先核对什么？")))
        self.learn(ordinary, "重启刚测完，结果还没出来。")
        fresh = self.client()
        answer = fresh.handle("今天先核对哪一项？")
        self.assertIn("重启的测试结果", display(answer))
        self.assertNotIn("已通过", display(answer))
        direct, = fresh.handle("/依据")["sources"]["facts"]
        self.assertEqual(direct["source"], "ordinary")
        self.assertEqual(direct["evidence"], [1])
        self.assertIn("已测登录", display(fresh.handle("进度如何？")))
        evidence = fresh.handle("/依据")["sources"]["facts"]
        self.assertEqual([f["source"] for f in evidence], ["user", "ordinary"])
        self.learn(ordinary, "我们只测了重启，登录还没测。")
        self.assertIn("先测试登录", display(fresh.handle("下一步是什么？")))
        self.learn(fresh, "晨光项目：我们只测了录音，导出还没测。")
        self.assertEqual(ordinary.handle("先核对什么？")["event"], "clarify")
        self.assertIn("先测试导出", display(ordinary.handle("晨光")))
        self.assertNotIn("导出", display(ordinary.handle("晨曦项目先核对什么？")))
        ordinary.handle("先核对什么？")
        ordinary.handle("/取消")
        self.assertNotIn("导出", display(ordinary.handle("晨光")))
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.fast.ledger.watermark(), 0)

    def test_scoped_behavior_without_profile_does_not_cross_the_boundary(self):
        self.bind(scopes=["style"])
        self.learn(self.learner, "我喜欢简短回答。", "我的昵称是未授权。", "我们只测了导入，打包还没测。")
        ordinary = self.ordinary()
        self.assertEqual(ordinary.handle(QUESTION)["message"], CORE)
        self.assertNotIn("打包", display(ordinary.handle("下一步是什么？")))
        self.assertNotIn("未授权", display(ordinary.handle("我的昵称是什么？")))
        self.assertEqual(ordinary.handle("我的昵称是另一个。")["event"], "stored")
        self.assertIn("未授权", display(self.learner.handle("我的昵称是什么？")))
        self.learn(ordinary, "我喜欢详细回答。")
        self.assertEqual(self.learner.handle(QUESTION)["message"], COMPLETE)
        self.assertEqual(ordinary.handle("/撤销")["event"], "help")
        self.assertEqual(self.fast.ledger.watermark(), 1)

    def test_even_a_full_legacy_binding_cannot_teach_or_revert_expression_feedback(self):
        from brain.meaning_session import MeaningSession

        self.bind()
        ordinary = self.ordinary()
        with self.assertRaises(ValueError):
            MeaningSession(ordinary.personal.store, self.encoder)
        isolated = MeaningSession(self.learner.store, self.encoder, clock=self.clock)
        self.learn(isolated, "/反馈 简短 电报模式")
        before = version(self.path)
        self.assertEqual(ordinary.handle("/撤销")["event"], "memory_error")
        self.assertEqual(ordinary.handle("/反馈 详细 电报模式")["event"], "help")
        self.assertEqual(version(self.path), before)
        self.assertEqual(isolated.handle("电报模式")["decision"]["action"], "brief")
        self.assertEqual(isolated.handle("/撤销")["event"], "undone")

    def test_wrong_identity_copy_and_generation_after_unbind(self):
        self.bind()
        with open_brain(self.root / "other", self.encoder, self.clock) as (fast, _):
            for directory in (self.root / "other", self.root / "missing"):
                with self.assertRaises(ValueError):
                    linked_store(directory, self.path, "wrong", identity=fast.ledger.identity)
            with self.assertRaises(ValueError):
                binding(self.root / "other", self.path)
        with self.assertRaises(ValueError):
            linked_store(self.directory, self.path, "wrong", signature="different")
        detached = self.root / "copy"
        shutil.copyfile(self.path, detached)
        with self.assertRaises(ValueError):
            linked_store(self.directory, detached, "wrong")
        old = self.ordinary()
        self.bind(unlink=True)
        self.bind()
        self.assertEqual(old.handle(QUESTION)["event"], "memory_error")
        self.assertEqual(self.ordinary().handle(QUESTION)["message"], COMPLETE)
        wrong = self.client("wrong")
        shutil.copyfile(wrong.store.path, self.path)
        with self.assertRaises(ValueError):
            self.ordinary()
        self.assertEqual(version(self.path), version(wrong.store.path))

    def test_provider_finished_after_unbind_and_failed_binding_rename(self):
        token = binding(self.directory, self.path)["confirm"]
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                binding(self.directory, self.path, confirm=token)
        with self.assertRaises(ValueError):
            self.ordinary()
        self.bind()
        def provider(question):
            self.bind(unlink=True)
            return "不得转交"
        answer = self.ordinary(provider).handle(QUESTION)
        self.assertNotIn("不得转交", display(answer))
        self.assertEqual(answer["event"], "memory_error")

    def test_pre_unbind_preview_cannot_reopen_a_cancelled_grant(self):
        preview = binding(self.directory, self.path)
        self.bind()
        self.bind(unlink=True)
        with self.assertRaisesRegex(ValueError, "预览"):
            binding(self.directory, self.path, confirm=preview["confirm"])
        with self.assertRaises(ValueError):
            self.ordinary()
        self.assertEqual(self.bind()["status"], "bound")

    def test_linked_guard_normalizes_legacy_values_without_rewriting_them(self):
        legacy = ChatSession(self.encoder, self.fast, self.versions)
        self.assertEqual(legacy.handle("我的昵称是ＡＢＣ。")["event"], "stored")
        self.bind()
        ordinary = self.ordinary()
        for q in ("什么是abc？", "什么是 A　B C？"):
            self.assertNotEqual(ordinary.handle(q)["event"], "gpt")
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.fast.ledger.watermark(), 1)

    def test_normal_and_learning_cli_restarts_using_an_explicit_link(self):
        args = ["--memory-only", "--state", self.directory]
        link = [*args, "bind-learning", self.path]
        result = self.cli(link)
        self.assertEqual(result.returncode, 0, result.stderr)
        preview = json.loads(result.stdout)
        confirmed = self.cli([*link, "--confirm", preview["confirm"]])
        self.assertEqual(confirmed.returncode, 0, confirmed.stderr)
        talk = [*args, "chat", "--offline", "--linked", self.path, "--jsonl"]
        result = self.cli(talk, "我喜欢简短回答。\n我们只测了登录，重启还没测。\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, *_ = map(json.loads, result.stdout.splitlines())
        self.assertEqual(header["identity"], self.fast.ledger.identity)
        self.assertEqual(header["learner"], self.learner.store.identity)
        self.assertIn("简短", display(self.learner.handle("我喜欢什么？")))
        # Both clients must use the same time base. The in-memory fixture uses a synthetic date.
        update = self.cli(["--weights", self.path, "chat", "--learn", "--personalize", "--offline", "--jsonl"],
                          "重启刚测完，结果还没出来。\n")
        self.assertEqual(update.returncode, 0, update.stderr)
        self.assertEqual(json.loads(update.stdout.splitlines()[-1])["event"], "learned")
        reply = self.cli(talk, "先核对什么？\n")
        self.assertIn("重启的测试结果", reply.stdout)
        self.assertEqual(self.fast.ledger.watermark(), 0)
