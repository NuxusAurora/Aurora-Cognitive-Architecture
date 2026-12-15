"""A second readout must add observations without rewriting the original network."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import load, save
import torch

from brain.dual_explanation import explain_dual
from brain.dual_weights import load_dual
from brain.evidence_weights import load_evidence
from brain.experience_training import learn_experiences
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display
from experiments.concept_cold import cold_answers, isolated_fit
from test_content import cli
from test_profiles import EXAMPLE, PAIR, PROFILE


class DualMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.source, cls.snapshot = cls.root / "train" / "memory", cls.root / "eval" / "network"
        session = LearningSession(LiveWeights(cls.source, "观察笔记"))
        entry = session.handle(EXAMPLE + "。我测试了《孤例》确认不支持夜视。")
        if entry["event"] != "learned":
            raise AssertionError(entry)
        cls.version = entry["after"]
        cls.report = cli("--weights", cls.source, "consolidate-concepts", cls.snapshot,
                         "--self-supervised", "--evidence", "--corroborate", "--details")
        cls.model = load_dual(cls.snapshot)

    def test_round_trip_includes_singletons_absence_only_and_missing(self):
        self.assertEqual(self.report["source_sha256"], self.version)
        self.assertEqual(self.report["format"], "aca-dual-v1")
        self.assertLess(self.report["max_detail_error"], .01)
        self.assertEqual((self.report["observed"], self.report["checked"], self.report["singletons"]), (17, 2, 1))
        self.assertEqual(self.report["unmeasured"], 23)
        answer = cli("--concepts", self.snapshot, "ask", PROFILE)
        details, summary = answer["findings"]
        self.assertEqual(summary["distinct"], ["产卵", "感电"])
        self.assertEqual(details["absent"], ["羽毛"])
        self.assertFalse(details["evidence"])
        self.assertIn("哺乳", display({"event": "query", "result": answer}))
        for text, reason in [(PAIR, "observed"), ("《孤例》有夜视吗？", "checked_absent"),
                             ("《鸭嘴兽》有感电吗？", "observed"), ("《水獭》有感电吗？", "unmeasured"),
                             ("《海狸》有产卵吗？", "unmeasured"), ("《海狸》有翅膀吗？", "unmeasured"),
                             ("《未见》有产卵吗？", "unknown_title")]:
            self.assertEqual(self.model.answer(text)["reason"], reason)

    def test_existing_general_network_is_identical_and_independent(self):
        path = self.root / "v1"
        learn_experiences(self.source, path, evidence=True, corroborate=True)
        old = load_evidence(path)
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(value, self.model.general.state_dict()[key]))
        text = "《新物种》有产卵、哺乳，可能属于哪几类？"
        with patch.object(self.model.detail, "read", side_effect=AssertionError):
            self.assertEqual(self.model.answer(text), old.answer(text))
        with patch.object(self.model.general, "forward", side_effect=AssertionError):
            self.assertEqual(self.model.answer(PAIR)["reason"], "observed")
        report = cli("--concepts", self.snapshot, "explain", text)
        self.assertEqual(report["answer"], old.answer(text))
        self.assertEqual(report["focus"]["head"], "witness")
        self.assertEqual(report["format"], self.model.format)

    def test_tiny_subject_and_single_measurement_survive_without_any_group(self):
        memory = self.root / "tiny" / "memory"
        snapshot = self.root / "tiny-read"
        session = LearningSession(LiveWeights(memory, "个人"))
        session.handle("我观察到鸭嘴兽既产卵又哺乳。")
        report = learn_experiences(memory, snapshot, evidence=True, details=True)
        self.assertFalse(report["general_available"])
        model = load_dual(snapshot)
        self.assertEqual(model.answer(PAIR)["reason"], "observed")
        self.assertEqual(len(model.answer(PROFILE)["findings"]), 1)
        self.assertEqual(explain_dual(snapshot, "《鸭嘴兽》可能属于哪几类？")["answer"]["kind"], "unknown")
        before = snapshot.read_bytes()
        session.handle("/忘记 我观察到鸭嘴兽既产卵又哺乳")
        with self.assertRaisesRegex(ValueError, "至少一项"):
            learn_experiences(memory, self.root / "empty", evidence=True, details=True)
        self.assertEqual(snapshot.read_bytes(), before)

    def test_one_cue_can_suggest_a_group_but_never_supplies_its_other_attributes(self):
        memory, snapshot = self.root / "partial" / "memory", self.root / "projected"
        session = LearningSession(LiveWeights(memory, "部分观察"))
        lines = [f"我测试了《甲{i}》的A、B、C、D、E、公共" for i in range(6)]
        lines += [f"我测试了《乙{i}》的F、G、H、I、J、公共" for i in range(6)]
        lines += ["我测试了《孤星》的A", "我测试了《两可》的公共", "我测试了《孤例》的独有",
                  "我测试了《反例》的A", "我测试了《反例》确认不支持B"]
        self.assertEqual(session.handle("。".join(lines))["event"], "learned")
        info = learn_experiences(memory, snapshot, evidence=True, corroborate=True, details=True)
        model = load_dual(snapshot)
        answer = model.answer("《孤星》整体像谁？")
        self.assertEqual(answer["learned_groups"], [[f"甲{i}" for i in range(6)]])
        self.assertEqual(answer["single_cue"], "A")
        self.assertEqual(info["projected_works"], 1)
        self.assertIn("一条", display({"event": "query", "result": answer}))
        peer = model.answer("《甲0》整体像谁？")
        self.assertEqual(peer["single_cue_members"], {"孤星": "A"})
        self.assertNotIn("single_cue", peer)
        self.assertIn("待核实", display({"event": "query", "result": peer}))
        for query in ("《孤星》可能属于哪几类？", "《未见》有A、D，可能属于哪几类？"):
            groups = model.answer(query)
            self.assertEqual(groups["single_cue_members"], {"孤星": "A"})
            self.assertIn("一条", display({"event": "query", "result": groups}))
            self.assertEqual(explain_dual(snapshot, query)["answer"], groups)
        trial = explain_dual(snapshot, "《未见》有A、D，可能属于哪几类？", intervene=True,
                             control="《对照》有F、J，可能属于哪几类？")["intervention"]
        self.assertEqual(trial["before"]["target"]["answer"], groups)
        self.assertEqual(trial["before"], trial["restored"])
        self.assertEqual(trial["changed"]["control"], trial["before"]["control"])
        self.assertEqual(model.answer("《孤星》有B吗？")["reason"], "unmeasured")
        self.assertEqual(model.answer("《反例》有B吗？")["reason"], "checked_absent")
        for title in ("两可", "反例", "孤例"):
            self.assertFalse(model.answer(f"《{title}》整体像谁？")["learned_groups"])
        self.assertEqual(model.answer("《新对象》有A，可能属于哪几类？")["reason"], "insufficient_cues")
        self.assertEqual(model.answer("《孤星》有A吗？")["reason"], "observed")

    def test_reconstruct_both_signs_and_intervene_only_on_requested_feature(self):
        data = self.snapshot.read_bytes()
        for text in (PAIR, "《鸭嘴兽》有羽毛吗？", "《鸭嘴兽》有感电吗？"):
            report = cli("--concepts", self.snapshot, "explain", text, "--intervene", "--control", "《水獭》有游泳吗？")
            self.assertEqual(report["answer"], self.model.answer(text))
            self.assertEqual(report["sources"]["history"], "unavailable")
            for focus in (report["focus"], report["spelling_focus"]):
                self.assertLessEqual(focus["error"], focus["tolerance"])
            trial = report["intervention"]
            self.assertEqual(trial["before"], trial["restored"])
            self.assertEqual(trial["before"]["control"], trial["changed"]["control"])
            self.assertEqual(trial["changed"]["target"]["answer"]["reason"], "unreliable_detail")
            self.assertLess(trial["changed"]["target"]["fixed_margin"], 0)
        self.assertEqual(data, self.snapshot.read_bytes())
        unknown = explain_dual(self.snapshot, "《水獭》有产卵吗？")
        self.assertEqual(unknown["decision"]["stop"], "unmeasured")
        self.assertEqual(unknown["focus"]["first"], 0)
        self.assertNotIn("focus", explain_dual(self.snapshot, "《新物种》有哺乳吗？"))
        self.assertEqual(explain_dual(self.snapshot, PAIR, sequence=1)["focus"]["feature"], "哺乳")
        for options in ({"sequence": -1}, {"position": 100}, {"intervene": True, "control": PAIR},
                        {"intervene": True, "control": "《海狸》有游泳吗？", "units": [-1]}):
            with self.assertRaises(ValueError):
                explain_dual(self.snapshot, PAIR, **options)

    def test_corrupted_connection_must_not_turn_an_observation_into_a_denial(self):
        # A signed readout can cross both thresholds after partial cancellation.
        # A target may even land near -1 while the other scores reveal the damage.
        for change in (2., 3.):
            model = load_dual(self.snapshot)
            data = model.detail.read()
            i, j = data.names.index("鸭嘴兽"), data.terms.index("产卵")
            with torch.no_grad():
                model.detail.binding[j, i] -= change
            self.assertLess(float(model.detail.read().scores[i, j]), -.5)
            result = model.answer(PAIR)
            self.assertEqual((result["kind"], result["reason"]), ("unknown", "unreliable_detail"))
            self.assertEqual(model.answer("《鸭嘴兽》有哺乳吗？")["reason"], "observed")
            self.assertEqual(model.answer("《水貂》有毛发吗？")["reason"], "unknown_title")
            self.assertEqual(model.answer("《水獭》有毛发吗？")["reason"], "observed")

    def test_isolated_fit_then_offline_chat_with_no_class_labels_or_history(self):
        memory = self.root / "alone" / "memory"
        memory.parent.mkdir()
        memory.write_bytes(self.source.read_bytes())
        snapshot = self.root / "read" / "network"
        report = isolated_fit(memory, snapshot, evidence=True, corroborate=True, details=True)
        self.assertEqual(report["source_sha256"], self.version)
        queries = [PROFILE, PAIR, "《鸭嘴兽》有羽毛吗？", "《新物种》有产卵、哺乳，可能属于哪几类？",
                   "《陌生》整体像谁？", "《水獭》有产卵吗？", "/GPT 2+3"]
        self.assertEqual(cold_answers(snapshot, queries, details=True), [self.model.answer(q) for q in queries])

    def test_conflicting_singleton_prevents_publication_and_bad_files_are_rejected(self):
        path = self.root / "conflicting" / "memory"
        session = LearningSession(LiveWeights(path, "修订"))
        session.handle("我观察到《甲》有夜视。我观察到《甲》没有夜视。")
        target = self.root / "candidate"
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "既有肯定记录"):
            learn_experiences(path, target, evidence=True, details=True)
        self.assertFalse(target.exists())
        self.assertEqual(original, path.read_bytes())
        with self.assertRaisesRegex(ValueError, "evidence"):
            cli("--weights", path, "consolidate-concepts", target, "--details")
        with self.assertRaises(FileExistsError):
            learn_experiences(self.source, self.snapshot, evidence=True, details=True)
        with self.assertRaises(ValueError):
            load_evidence(self.snapshot)
        tensors = load(self.snapshot.read_bytes())
        key = self.model.prefix + "detail.binding"
        value = tensors[key]
        for data in (save(tensors, metadata={"profile": "bad"}), save({**tensors, key: value.float()}),
                     save({**tensors, key: torch.full_like(value, torch.nan)}),
                     save({**tensors, key: torch.full_like(value, .4)}),
                     save({**tensors, key: value.flatten()}),
                     save({k: v for k, v in tensors.items() if "general." not in k})):
            target.write_bytes(data)
            with self.assertRaises(ValueError):
                load_dual(target)

    def test_failed_readback_never_publishes_or_modifies_source(self):
        before = self.source.read_bytes()
        destination = self.root / "pending" / "network"
        with patch("brain.dual_weights.load_dual", side_effect=ValueError("readback")):
            with self.assertRaisesRegex(ValueError, "readback"):
                learn_experiences(self.source, destination, evidence=True, details=True)
        self.assertEqual(list(destination.parent.iterdir()), [])
        self.assertEqual(self.source.read_bytes(), before)
