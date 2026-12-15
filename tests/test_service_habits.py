"""Reported choices, confirmation, delayed answers and grouping controls."""
from itertools import permutations, product

from brain.memory_language import display
from brain.service_habits import choice, confirmed
from brain.service_records import Change, Profile
from test_learning_controls import CORE, COMPLETE, QUESTION, version
from test_personal_session import PersonalFixture


SUMMARY = "先看改动摘要。"
FAILURES = "先看失败项。"
REPORT = "/简报 概况：进度正常｜改动摘要：增加导入｜失败项：导出超时"


class ServiceHabits(PersonalFixture):
    def test_arrival_order_cannot_revive_a_superseded_order_after_stopping(self):
        options = [Change("habit", scope, scope, positive=sign)
                   for scope in ("summary", "failures") for sign in (True, False)]
        for events in product(options, repeat=4):
            # Reference behavior in event time, independent of replacement edges.
            expected = None
            for change in events:
                if change.positive:
                    expected = change.scope
                elif expected == change.scope:
                    expected = None
            for order in permutations(range(4)):
                state = Profile("0" * 32)
                for i in order:
                    state = state.apply([events[i]], i + 1, 100, "test")
                active = confirmed(state.records)
                self.assertEqual(active.scope if active else None, expected, (events, order))

    def test_backfill_before_a_stop_or_erasure_cannot_become_a_new_decision(self):
        session = self.client()
        self.learn(session, "以后先看失败项。")
        self.learn(session, "/停止")
        late = self.learn(session, "/补录 2025-12-31T23:00:00Z 以后先看改动摘要。")
        self.assertNotIn("已确认", display(late))
        self.check_order(self.client(), "概况", [])
        self.assertEqual(session.handle("/忘记 失败项")["event"], "forgotten")
        self.check_order(self.client(), "概况", [])
        before = version(self.path)
        self.assertEqual(session.handle("/补录 2025-12-30T00:00:00Z 以后先看改动摘要。")["event"], "memory_error")
        self.assertEqual(version(self.path), before)
        self.learn(session, "以后先看改动摘要。")
        self.check_order(self.client(), "改动摘要")

    def choices(self, session, lines=(SUMMARY,) * 3, *, days=1):
        for i, line in enumerate(lines):
            if i:
                self.clock.advance(days=days)
            last = self.learn(session, line)
            if i < 2:
                self.assertNotIn("proposal", last)
        return last

    def check_order(self, session, first, ids=None):
        before = version(self.path)
        reply = session.handle(REPORT)
        self.assertEqual(reply["event"], "briefing", reply)
        self.assertTrue(display(reply).startswith(first), reply)
        self.assertCountEqual(display(reply).splitlines(), REPORT.split(" ", 1)[1].split("｜"))
        if ids is not None:
            self.assertEqual(reply["decision"]["evidence"], ids)
        self.assertEqual(version(self.path), before)
        self.assertEqual(self.provider.requests, [])

    def test_confirmation_requires_measured_choices_and_persists_without_reinforcement(self):
        session = self.client()
        last = self.choices(session)
        self.assertEqual(last["proposal"]["evidence"], [1, 2, 3])
        self.check_order(self.client(), "概况", [])
        self.learn(session, "确认")
        for _ in range(2):
            self.clock.advance(days=40)
            fresh = self.client()
            self.check_order(fresh, "改动摘要", [1, 2, 3, 4])
            evidence = fresh.handle("/依据")["sources"]["facts"]
            self.assertEqual([x["origin"] for x in evidence], ["local_record"] * 4)
            self.assertIn("已确认", display(fresh.handle("/习惯")))
        self.check_order(self.client(policy="off"), "概况")
        self.check_order(self.client(habits=False), "概况")
        self.check_order(self.client(render=False), "概况")
        self.check_order(self.client("other"), "概况", [])
        self.learn(session, "/停止")
        self.check_order(self.client(), "概况", [])
        self.assertNotIn("proposal", self.learn(session, SUMMARY))
        self.assertEqual(session.handle("/忘记 改动摘要")["event"], "forgotten")
        self.assertFalse(session.store.view().profile.select("choice"))

    def test_rejection_silence_and_stale_confirmations_never_become_consent(self):
        for response in ("拒绝", "停止", "/取消", "", "跳过", "我喜欢苹果。"):
            name = str(len(response)) + str(ord(response[0]) if response else 0)
            session = self.client(name)
            self.assertIn("proposal", self.choices(session))
            if response:
                session.handle(response)
            self.check_order(self.client(name), "概况")
            if response in {"拒绝", "停止"}:
                self.clock.advance(days=1)
                self.assertNotIn("proposal", self.learn(session, SUMMARY))
        session = self.client()
        self.assertIn("proposal", self.choices(session))
        self.learn(self.client(), "我喜欢简短回答。")
        version_after_competing_write = version(self.path)
        self.assertEqual(session.handle("确认")["event"], "memory_error")
        self.check_order(session, "概况")
        self.assertEqual(version(self.path), version_after_competing_write)

    def test_same_day_automatic_mentions_other_actors_and_different_choices(self):
        session = self.client(policy="full")
        self.assertNotIn("proposal", self.choices(session, days=0))
        for line in ("系统自动展示了改动摘要。", "如果先看失败项。", "小吴说他想先看失败项。", "我不想先看改动摘要。",
                     "同事今天选了先看失败项。", "我看到系统先展示了失败项。", "先看失败项还是改动摘要？"):
            self.assertIsNone(choice(line, []), line)
            before = version(self.path)
            session.handle(line)
            self.assertEqual(version(self.path), before)
        other = self.client("b", policy="full")
        self.assertNotIn("proposal", self.choices(other, (SUMMARY, FAILURES, SUMMARY)))
        self.check_order(other, "概况")

    def test_exact_and_cross_expression_controls(self):
        variants = (SUMMARY, "请把变更概要放在最前面。", "我想优先查看本次改动汇总。")
        for policy in ("off", "rules", "full"):
            session = self.client(policy, policy=policy)
            reply = self.choices(session, variants)
            self.assertEqual("proposal" in reply, policy == "full")
            if "proposal" in reply:
                self.learn(session, "是")
            self.check_order(session, "改动摘要" if policy == "full" else "概况")
        other = self.client("f", policy="full")
        result = self.choices(other, (FAILURES, "我希望先列没有通过的项。", "未通过的测试请排在第一。"))
        self.assertEqual(result["proposal"]["option"], "failures")
        self.learn(other, "同意")
        self.check_order(other, "失败项")
        self.assertEqual(other.handle("/简报 概况：未完")["event"], "help")

    def test_recent_window_and_all_days_control(self):
        for all_days in (False, True):
            session = self.client(str(all_days), window=None if all_days else 30)
            result = self.choices(session, days=16)
            self.assertEqual("proposal" in result, all_days)
            self.assertIn("近 30 天内 2 天", display(session.handle("/习惯")))
            self.check_order(session, "概况")
        recent = self.client()
        self.assertIn("proposal", self.choices(recent))
        self.clock.advance(days=30)
        self.assertEqual(recent.handle("确认")["event"], "memory_error")
        self.check_order(recent, "概况")
        self.assertIn("近 30 天内 0 天", display(recent.handle("/习惯")))

    def test_forgotten_or_superseded_confirmation_does_not_reactivate_previous_order(self):
        session = self.client()
        self.learn(session, "以后先看改动摘要。", "以后先看失败项。")
        self.check_order(session, "失败项")
        self.assertEqual(session.handle("/忘记 失败项")["event"], "forgotten")
        self.check_order(self.client(), "概况", [])
        self.learn(session, "以后先看改动摘要。")
        self.check_order(self.client(), "改动摘要")
        self.learn(session, "以后先看失败项。", "/停止")
        self.check_order(self.client(), "概况")
        self.assertEqual(session.handle("/忘记 失败项")["event"], "forgotten")
        self.check_order(self.client(), "概况")

    def test_erase_unconfirmed_choices_before_any_consent_and_reject_an_unrelated_option(self):
        session = self.client()
        self.choices(session)
        self.assertEqual(session.handle("/忘记 改动摘要")["event"], "forgotten")
        self.assertFalse(session.store.view().profile.select("choice"))
        self.assertNotIn("proposal", self.learn(session, SUMMARY))
        self.learn(session, "以后先看改动摘要。")
        self.clock.advance(days=1)
        self.assertIn("proposal", self.choices(session, (FAILURES,) * 3))
        self.learn(session, "拒绝")
        self.check_order(self.client(), "改动摘要")

    def test_explicit_resolution_of_unknown_time_and_no_reply_after_cancel(self):
        session = self.client()
        self.learn(session, "我喜欢简短回答。", "/补录 未知 我喜欢详细回答。")
        self.assertIn("发生时间未知", display(session.handle("/偏好")))
        self.assertEqual(session.handle(QUESTION)["event"], "clarify")
        self.learn(session, "/确认偏好 简短回答")
        self.assertEqual(self.client().handle(QUESTION)["message"], CORE)
        def cancel(question):
            other.handle("/取消")
            return COMPLETE
        other = self.client(provider=cancel)
        self.assertEqual(other.handle(QUESTION)["event"], "cancelled")
