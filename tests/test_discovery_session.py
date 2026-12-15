"""Isolated, end-to-end user repairs through the real v4 writer."""
import json
import shutil
import time
from unittest.mock import patch

from brain.discovery_session import DiscoverySession
from brain.episodic import EpisodeEncoder
from brain.meaning_session import MeaningSession
from brain.personal_session import PersonalSession
from brain.service_store import ServiceStore
from main import parser, run
from test_learning_controls import version, QUESTION, CORE
from test_meaning_session import REPORT
from test_personal_session import PersonalFixture
from test_repair import FIRST, MIDDLE, FINAL


NOVEL = "再翻翻补漏指南"
ACTION = "接下来做什么？"


class DiscoveryFixture(PersonalFixture):
    def session(self, name="a", *, read_only=False, **options):
        store = ServiceStore(self.root / name, "ordinary-turn", read_only=read_only)
        client = DiscoverySession(store, EpisodeEncoder(), clock=self.clock, **options)
        client.start()
        return client

    def observe(self, client, text, action=ACTION):
        before = version(client.store.path)
        initial = client.handle(text)
        self.assertEqual(initial["event"], "uncertain", initial)
        self.assertNotIn("下一步", json.dumps(initial, ensure_ascii=False))
        self.assertNotIn("next", str(initial))
        self.assertEqual(version(client.store.path), before)
        self.clock.advance(seconds=5)
        result = client.handle(action)
        self.assertIn("interaction", result, result)
        self.assertEqual(result["after"], version(client.store.path))
        self.assertNotEqual(before, result["after"])
        return result

    def train(self, client, *, forms=(FIRST, MIDDLE, FINAL), action=ACTION):
        self.learn(client, REPORT)
        for day, text in enumerate(forms):
            if day:
                self.clock.advance(days=1)
            result = self.observe(client, text, action)
            check = result["interaction"]
            self.assertEqual(check["matched"], True if day else None)
            self.assertEqual(check["outcome"], "next" if action == ACTION else "brief")
        return result


class DiscoveryDialogues(DiscoveryFixture):
    def test_learns_from_the_users_successful_rewording_when_earlier_attempts_share_nothing(self):
        client = self.session()
        self.learn(client, REPORT)
        follow = "接下来做什么？"
        for i, cue in enumerate(("落子何方", "开工指南", "指条明路")):
            if i:
                self.clock.advance(days=1)
            result = self.observe(client, cue, follow)
            self.assertIsNone(result["interaction"]["matched"])
            self.assertEqual(result["interaction"]["response_matched"], True if i else None)
        probe = "接下来做啥好"
        # The original parser understands this wording, so it remains a direct local read.
        self.assertEqual(client.handle(probe)["event"], "progress")
        unfamiliar = "接下做什么呀"
        response = client.handle(unfamiliar)
        self.assertEqual(response["event"], "proposal", response)
        self.assertEqual(response["decision"]["discovery"]["basis"], "response")
        self.assertIn("先测试重启", client.handle("/采用")["message"])
        self.assertEqual(client.handle("/忘表达 " + follow)["event"], "forgotten")
        self.assertEqual(client.handle(unfamiliar)["event"], "uncertain")

    def test_control_turn_never_stores_secret_text_or_commands_and_is_forecast_first(self):
        client = self.session()
        self.learn(client, REPORT)
        for i, text in enumerate(("/下一步", "下一步怎么处理密码", ACTION)):
            self.clock.advance(days=1)
            client.handle(FIRST)
            answer = client.handle(text)
            if "interaction" in answer and i < 2:
                self.assertFalse(answer["interaction"]["response_saved"])
        records = str(client.store.view().profile.fields())
        self.assertNotIn("/下一步", records)
        self.assertNotIn("密码", records)
        self.assertIn("接下来做什么", records)

    def test_can_learn_across_restarts_without_pair_or_label_and_only_suggest(self):
        first = self.session()
        self.learn(first, REPORT)
        for day, text in enumerate((FIRST, MIDDLE, FINAL)):
            if day:
                self.clock.advance(days=1)
            client = self.session()
            result = self.observe(client, text)
            self.assertEqual(result["event"], "progress")
            self.assertIn("先测试重启", result["message"])
            self.assertEqual(result["interaction"]["matched"], True if day else None)
            self.assertEqual(result["interaction"]["outcome"], "next")
            self.assertFalse(client.store.view().profile.select("meaning"))
        learned = version(self.path)
        proposal = first.handle(NOVEL)
        self.assertEqual(proposal["event"], "proposal", proposal)
        self.assertNotIn("重启", proposal["message"])
        why = first.handle("/依据 " + ACTION)
        self.assertIn("改口", why["message"])
        self.assertEqual(why["decision"]["discovery"]["days"], 3)
        self.assertEqual(why["decision"]["evidence"], [2, 3, 4])
        self.assertTrue(all(f["input_matches"] and f["kind"] == "repair" for f in why["sources"]["facts"]))
        self.assertFalse(why["decision"]["meaning"]["direct"])
        self.assertIsNone(why["decision"]["meaning"]["demonstration"])
        adopted = first.handle("/采用")
        self.assertIn("先测试重启", adopted["message"])
        self.assertEqual(adopted["decision"]["evidence"], [1, 2, 3, 4])
        self.assertEqual(first.handle("/采用")["event"], "help")
        self.assertEqual(first.handle(FIRST)["event"], "proposal")
        self.assertEqual(learned, version(self.path))
        client = MeaningSession(first.store, EpisodeEncoder(), clock=self.clock)
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        self.assertEqual(self.session("independent").handle(NOVEL)["event"], "uncertain")

    def test_positive_consent_only_covers_the_single_named_expression(self):
        client = self.session()
        self.train(client)
        client.handle(NOVEL)
        result = client.handle("确认")
        self.assertEqual(result["event"], "progress", result)
        self.assertIn("先测试重启", result["message"])
        self.assertEqual(len(client.store.view().profile.select("meaning")), 1)
        self.assertTrue(self.session().handle(NOVEL)["decision"]["meaning"]["direct"])
        self.assertEqual(client.handle(MIDDLE)["event"], "proposal")
        self.assertEqual(client.handle("/取消")["event"], "cancelled")
        self.assertEqual(client.handle("/撤销")["event"], "undone")
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")
        self.learn(client, "/反馈 进度 " + NOVEL)
        self.assertIn("已测登录", client.handle(NOVEL)["message"])

    def test_rejection_disables_just_this_wording_without_becoming_an_answer(self):
        client = self.session()
        self.train(client)
        client.handle(NOVEL)
        self.assertEqual(client.handle("拒绝")["event"], "learned")
        rejected = version(self.path)
        self.assertFalse(client.store.view().profile.select("meaning"))
        for _ in range(2):
            reply = self.session().handle(NOVEL)
            self.assertEqual(reply["event"], "uncertain")
            self.assertNotIn("换个说法", reply["message"])
        self.assertEqual(client.handle(MIDDLE)["event"], "proposal")
        self.assertEqual(client.handle("/取消")["event"], "cancelled")
        self.assertEqual(version(self.path), rejected)
        client.handle("/撤销")
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")

    def test_forget_breaks_the_chain_and_undo_restores_the_readout(self):
        client = self.session()
        self.train(client)
        similarity = "/关联 " + FIRST + "｜" + FINAL
        compared = client.handle(similarity)["decision"]["discovered_relation"]
        self.assertGreater(compared["after"], compared["before"])
        self.assertEqual(compared["pairs"], 2)
        prediction = client.handle(NOVEL)["decision"]["meaning"]
        self.assertEqual(client.handle("/忘表达 " + MIDDLE)["event"], "forgotten")
        self.assertNotIn(MIDDLE, str(client.store.view().profile.fields()))
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        client.handle("/撤销")
        self.assertEqual(client.handle(NOVEL)["decision"]["meaning"], prediction)
        self.clock.advance(days=30)
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        self.assertEqual(client.handle("/采用")["event"], "help")


class DiscoveryBoundaries(DiscoveryFixture):
    def test_incomplete_local_generation_cannot_supply_an_observation_or_a_retry(self):
        client = self.session(local_answers=self.provider)
        self.train(client, action="这次简短回答")
        client.handle(NOVEL)
        client.handle("/采用")
        before = version(self.path)
        self.provider.answer = ValueError("partial input must not be displayed")
        reply = client.handle(QUESTION)
        self.assertEqual(reply["event"], "gpt_error")
        self.assertIn("完整", reply["message"])
        self.assertNotIn("partial", str(reply))
        self.assertEqual(version(self.path), before)
        self.assertEqual(client.handle("/采用")["event"], "help")
        self.assertEqual(self.provider.requests, [QUESTION])

    def test_same_day_clock_rollback_cannot_use_a_future_trial_even_with_a_warm_cache(self):
        client = self.session()
        self.train(client)
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")
        before = version(self.path)
        self.clock.advance(seconds=-1)
        self.assertEqual(client.handle(NOVEL)["event"], "memory_error")
        self.assertEqual(client.handle("/采用")["event"], "help")
        self.assertEqual(version(self.path), before)
        self.clock.advance(seconds=5)
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")

    def test_question_about_consent_neither_teaches_nor_rejects(self):
        client = self.session()
        self.train(client)
        before = version(self.path)
        for question in ("确认？", "拒绝?", "不对？", "？确认", "确认？！"):
            with self.subTest(question=question):
                self.assertEqual(client.handle(NOVEL)["event"], "proposal")
                self.assertEqual(client.handle(question)["event"], "help")
                self.assertEqual(version(self.path), before)
                self.assertEqual(client.handle("/采用")["event"], "help")
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")
        self.assertEqual(client.handle("确认")["event"], "progress")

    def test_private_project_data_and_quoted_results_are_not_passively_learned(self):
        client = self.session()
        self.learn(client, "石桥项目：只测了登录，还没测重启。")
        before = version(self.path)
        for name in ("石桥", "登 录", "重启"):
            with self.subTest(name=name):
                client.handle(name + FIRST)
                self.assertNotIn("interaction", client.handle(ACTION))
                self.assertEqual(version(self.path), before)
        for quoted in ("『接下来做什么』", "‘下一步怎么走’", "他问下一步怎么走"):
            with self.subTest(quoted=quoted):
                client.handle(FIRST)
                self.assertNotIn("interaction", client.handle(quoted))
                self.assertEqual(version(self.path), before)
        response = self.observe(client, FIRST, "接下来怎么做重启")
        self.assertFalse(response["interaction"]["response_saved"])
        self.assertNotIn("接下来怎么做重启", str(client.store.view().profile.fields()))

    def test_correction_after_seeing_a_result_is_bound_to_that_offer_and_expires(self):
        client = self.session()
        self.train(client)
        before = version(self.path)
        for line in (NOVEL, "/采用", "/依据"):
            client.handle(line)
        self.assertEqual(client.handle("不对")["event"], "learned")
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        self.assertFalse(client.store.view().profile.select("meaning"))
        self.assertNotEqual(before, version(self.path))
        self.assertEqual(client.handle("/撤销")["event"], "undone")
        undone = version(self.path)
        client.handle(NOVEL)
        client.handle("/采用")
        self.clock.advance(seconds=121)
        self.assertEqual(client.handle("不对")["event"], "help")
        self.assertEqual(version(self.path), undone)

    def test_false_positive_after_one_turn_answer_is_correctable_without_replaying_it(self):
        client = self.session(local_answers=self.provider)
        self.train(client, action="这次简短回答")
        client.handle(NOVEL)
        client.handle("/采用")
        self.assertEqual(client.handle(QUESTION)["message"], CORE)
        self.assertEqual(client.handle("不对")["event"], "learned")
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        self.assertEqual(self.provider.requests, [QUESTION])

    def test_plain_rejection_and_a_disputed_interpretation_have_different_scopes(self):
        client = self.session()
        self.train(client)
        wrong = FIRST + "是书名"
        related = FINAL + "是书名"
        self.assertEqual(client.handle(wrong)["event"], "proposal")
        self.assertEqual(client.handle("拒绝")["event"], "learned")
        self.assertEqual(client.handle(related)["event"], "proposal")
        self.assertEqual(client.handle("/撤销")["event"], "undone")
        client.handle(wrong)
        corrected = client.handle("不对")
        self.assertEqual(corrected["event"], "learned")
        self.assertNotIn("meaning", str(client.store.view().profile.records))
        self.assertEqual(client.handle(wrong)["event"], "uncertain")
        held = self.session()
        veto = held.handle(related)
        self.assertEqual(veto["event"], "uncertain", veto)
        self.assertIn("objection", veto["decision"])
        detail = held.handle("/依据 不对")
        self.assertIn("反例", detail["message"])
        self.assertIn(corrected["events"][0], detail["decision"]["evidence"])
        self.assertEqual(held.handle("/采用")["event"], "help")
        self.assertEqual(held.handle(NOVEL)["event"], "proposal")
        self.assertEqual(held.handle("/忘表达 " + wrong)["event"], "forgotten")
        self.assertEqual(held.handle(related)["event"], "proposal")
        self.assertEqual(held.handle("/撤销")["event"], "undone")
        self.assertEqual(held.handle(related)["event"], "uncertain")
        self.learn(held, "/反馈 进度 " + related)
        self.assertIn("已测登录", held.handle(related)["message"])

    def test_cli_is_explicit_offline_and_has_its_own_default_directory(self):
        args = ["chat", "--learn", "--personalize", "--offline", "--semantics", "chars", "--discover"]
        for invalid in (args[:-3] + ["--discover"], [x for x in args if x != "--offline"],
                        ["chat", "--offline", "--discover", "--semantics", "chars"],
                        args + ["--policy", "off"], args + ["--linked", str(self.path)]):
            with self.assertRaises(ValueError):
                run(parser().parse_args(["--state", str(self.root), *invalid]))
        self.assertFalse(list(self.root.iterdir()))
        with patch("main.run_weights") as entry:
            run(parser().parse_args(args))
            self.assertEqual(entry.call_args.args[0].weights.as_posix(), "state/discovery-v03/memory.safetensors")
        result = self.cli(["--state", self.root, *args, "--jsonl"], REPORT + "\n" + FIRST + "\n" + ACTION + "\n/退出\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, _, probe, choice, _ = map(json.loads, result.stdout.splitlines())
        self.assertTrue(header["observing"])
        self.assertFalse(header["gpt_enabled"])
        self.assertNotIn("next", str(probe))
        self.assertIsNone(choice["interaction"]["matched"])

    def test_only_unprompted_successful_immediate_user_choices_are_evidence(self):
        client = self.session(local_answers=self.provider)
        client.handle(FIRST)
        client.handle(ACTION)  # missing progress
        self.assertFalse(client.store.view().profile.records)
        self.learn(client, REPORT, "/反馈 下一步 暗语")
        baseline = version(self.path)
        for follow in ("/采用", "/取消", "/问 我喜欢什么？", "确认", "不用", "暗语", "下一步也许不该做这个？",
                       "同事说下一步怎么做？", "/补录 未知 下一步怎么做？", QUESTION, "/GPT " + ACTION):
            client.handle(FIRST)
            result = client.handle(follow)
            self.assertNotIn("interaction", result, follow)
            self.assertEqual(version(self.path), baseline, follow)
            client.handle("/取消")
        for seconds in (121, -1):
            client.handle(FIRST)
            self.clock.advance(seconds=seconds)
            self.assertNotIn("interaction", client.handle(ACTION))
        client.handle(FIRST)
        client.handle("/退出")
        self.session().handle(ACTION)
        self.assertEqual(version(self.path), baseline)
        self.assertEqual(self.provider.requests, [QUESTION])

    def test_privacy_quotation_rejection_and_ambiguous_inputs_are_not_enrolled(self):
        client = self.session()
        self.learn(client, REPORT)
        before = version(self.path)
        for text in ("密码火山云", "转述补漏指南", "不要记录补漏指南", "假如明天很忙", "朋友说补漏指南",
                     "听说补漏指南", "不是补漏指南", "「补漏指南」", "secret stuff", "验证码123456",
                     "保密资料", "A@B.com", "随便说说，补漏指南", "/理解 补漏指南", "别存补漏指南"):
            client.handle(text)
            client.handle(ACTION)
            self.assertEqual(version(self.path), before, text)
        self.observe(client, FIRST)
        public = PersonalSession(client.store, self.provider)
        self.assertEqual(public.handle("什么是补漏指南？")["event"], "private")
        self.assertFalse(self.provider.requests)

    def test_competing_choices_and_same_day_repeats_are_quarantined(self):
        client = self.session()
        self.learn(client, REPORT)
        self.observe(client, FIRST)
        saved = version(self.path)
        for _ in range(3):
            client.handle(FIRST)
            client.handle(ACTION)
        self.assertEqual(version(self.path), saved)
        self.observe(client, FIRST, "/进度")
        self.assertIn("冲突", client.handle(FIRST)["message"])
        self.assertEqual(client.handle("/采用")["event"], "help")
        self.assertFalse(client.store.view().profile.select("meaning"))

    def test_updates_interruptions_subject_changes_and_expiry_destroy_pending_context(self):
        client = self.session()
        self.learn(client, REPORT)
        client.handle(FIRST)
        self.learn(self.session(), "我喜欢简短回答。")
        self.assertEqual(client.handle(ACTION)["event"], "memory_error")
        baseline = version(self.path)
        client.handle(FIRST)
        with patch("brain.service_store.learn", side_effect=ValueError("interrupted")):
            self.assertEqual(client.handle(ACTION)["event"], "memory_error")
        self.assertNotIn("interaction", client.handle(ACTION))
        self.assertEqual(version(self.path), baseline)
        self.train(client)
        trained = version(self.path)
        for reply in ("确认", "拒绝", "/采用", "/反馈 对"):
            client.handle(NOVEL)
            self.clock.advance(seconds=121)
            self.assertEqual(client.handle(reply)["event"], "help", reply)
        self.assertEqual(version(self.path), trained)
        client.handle(NOVEL)
        other = self.session("other")
        shutil.copyfile(other.store.path, self.path)
        self.assertEqual(client.handle("确认")["event"], "memory_error")
        self.assertEqual(version(other.store.path), version(self.path))

    def test_cold_reader_can_reproduce_but_never_invent_provenance_or_write(self):
        self.clock.now = (time.time() // 86400 - 3) * 86400 + 3600
        client = self.session()
        self.train(client)
        detached = self.root / "copy"
        shutil.copyfile(self.path, detached)
        result = self.cli(["--weights", detached, "chat", "--offline", "--discover", "--semantics", "chars", "--jsonl"],
                          NOVEL + "\n/采用\n/依据\n" + NOVEL + "\n确认\n/退出\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        header, offer, actual, why, _, refused, _ = map(json.loads, result.stdout.splitlines())
        self.assertFalse(header["observing"])
        self.assertEqual(offer["event"], "proposal")
        self.assertIn("先测试重启", actual["message"])
        self.assertEqual(why["sources"]["history"], "unavailable")
        self.assertTrue(all(x["origin"] == "decoded_only" for x in why["sources"]["facts"]))
        self.assertEqual(refused["event"], "help")
        self.assertEqual(version(detached), version(self.path))
        self.assertFalse((self.root / "copy.history").exists())

    def test_user_selected_one_turn_style_survives_recording_and_stays_one_turn(self):
        client = self.session(local_answers=self.provider)
        self.train(client, action="这次简短回答")
        self.assertEqual(client.handle(QUESTION)["message"], CORE)
        self.assertEqual(client.handle(NOVEL)["event"], "proposal")
        self.assertEqual(client.handle("/采用")["event"], "temporary")
        answer = client.handle(QUESTION)
        self.assertEqual(answer["message"], CORE)
        self.assertEqual(answer["decision"]["discovery"]["days"], 3)
        self.assertNotEqual(client.handle(QUESTION)["message"], CORE)
        self.assertFalse(client.store.view().profile.select("style"))
        self.assertEqual(len(client.store.view().profile.select("repair")), 3)

    def test_withheld_failures_are_visible_after_the_choice_and_do_not_promote(self):
        client = self.session()
        self.learn(client, REPORT)
        self.observe(client, FIRST)
        self.clock.advance(days=1)
        result = self.observe(client, MIDDLE, "当前进度如何？")
        self.assertEqual(result["interaction"]["outcome"], "status")
        self.assertFalse(result["interaction"]["matched"])
        self.clock.advance(days=1)
        client.handle(FINAL)
        client.handle(ACTION)
        self.assertEqual(client.handle(NOVEL)["event"], "uncertain")
        self.assertEqual(client.handle("/采用")["event"], "help")
