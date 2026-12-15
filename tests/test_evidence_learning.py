"""The opt-in snapshot sees observations only and answers from parameters alone."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import load, save
import torch

from brain.evidence_explanation import explain_evidence
from brain.evidence_objective import absence_reports
from brain.evidence_weights import EvidenceNetwork, load_evidence
from brain.experience_training import fit_experiences, learn_experiences
from brain.experience_weights import load_experiences
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display, general_request
from main import parser
from test_content import cli


ROWS = {c + str(i): set(features) for c, features in [
    ("甲", "ABCD"), ("乙", "EFGH"), ("丙", "IJKL")] for i in range(4)}
ROWS.update({"交1": set("ABCDEFGH"), "交2": set("ABCDEFGH")})
CHECKS = {n: set("IJ" if n.startswith("甲") else "AB") for n in ROWS if n.startswith(("甲", "丙"))}
REPORTS = [f"我测试了《{n}》的{'、'.join(sorted(fs))}" for n, fs in ROWS.items()]
ABSENCES = [f"我测试了《{n}》确认不支持{'、'.join(sorted(fs))}" for n, fs in CHECKS.items()]


def question(features):
    return f"《未见》有{'、'.join(features)}，可能属于哪几类？"


def groups(answer):
    return {tuple(f["peers"]) for f in answer["findings"]}


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.source, cls.snapshot = cls.root / "train" / "memory", cls.root / "cold" / "snapshot"
        session = LearningSession(LiveWeights(cls.source, "synthetic"))
        cls.written = session.handle("。".join(REPORTS + ABSENCES + [ABSENCES[0], "我喜欢苹果"]))
        cls.report = cli("--weights", cls.source, "consolidate-concepts", cls.snapshot,
                         "--self-supervised", "--evidence")
        cls.model = load_evidence(cls.snapshot)

    def test_missing_measurements_are_not_negatives(self):
        self.assertEqual(16, self.report["checked_absences"])
        self.assertEqual(self.written["after"], self.report["source_sha256"])
        self.assertEqual(self.model.format, "aca-evidence-v1")
        self.assertEqual(self.model.answer(question("AI"))["evidence_state"], "exclusive")
        self.assertEqual(self.model.answer(question("EI"))["evidence_state"], "insufficient")
        self.assertEqual(self.model.answer(question("AE"))["evidence_state"], "supported")
        self.assertEqual(self.model.answer(question("AE"))["reason"], "insufficient_per_group")
        for checks in ({}, {"甲0": {"I"}, "丙0": {"A"}}, {n: CHECKS[n] for n in CHECKS if n.startswith("甲")}):
            other, _ = fit_experiences(ROWS, checks=checks)
            self.assertEqual(other.answer(question("AI"))["reason"], "insufficient_evidence")
            self.assertEqual(other.answer(question("ABEF")), self.model.answer(question("ABEF")))
            for key, value in self.model.state_dict().items():
                if key != "counter":
                    self.assertTrue(value.equal(other.state_dict()[key]), key)

    def test_positive_witness_and_inconsistent_source(self):
        rows = {**ROWS, "例外": set("AI")}
        model, _ = fit_experiences(rows, checks=CHECKS)
        self.assertEqual(model.answer(question("AI"))["evidence_state"], "supported")
        bad = self.root / "inconsistent" / "memory"
        session = LearningSession(LiveWeights(bad, "synthetic"))
        self.assertEqual(session.handle("。".join(REPORTS + ["我测试了《甲0》确认不支持A"]))["event"], "learned")
        before = bad.read_bytes()
        candidate = self.root / "bad-snapshot"
        with self.assertRaisesRegex(ValueError, "既有肯定记录"):
            learn_experiences(bad, candidate, evidence=True)
        self.assertFalse(candidate.exists())
        self.assertEqual(before, bad.read_bytes())

    def test_negative_parser_requires_an_affirmative_test_and_deduplicates(self):
        events = [(ABSENCES[0], True)] * 5 + [
            (ABSENCES[1], False), ("我测试了《甲1》的I、J", False),
            ("我测试了《甲1》", True), ("我没测试过《甲1》确认不支持J", True)]
        self.assertEqual(absence_reports(events), {"甲0": {"I", "J"}})

    def test_memberships_overlap_and_a_missing_second_vote_does_not_create_a_class(self):
        result = self.model.answer(question("ABEF"))
        left, right = [tuple(sorted(n for n, row in ROWS.items() if f in row)) for f in "AE"]
        self.assertEqual(groups(result), {left, right})
        self.assertEqual({tuple(f["matched"]) for f in result["findings"]}, {("A", "B"), ("E", "F")})
        self.assertTrue(all("path" not in f and f["hypothetical"] and not f["evidence"] for f in result["findings"]))
        self.assertEqual(set(left) & set(right), {"交1", "交2"})
        self.assertEqual(self.model.answer(question("FBAEA")), result)
        self.assertEqual(self.model.answer(question("ABEF").replace("哪几类", "哪些类别")), result)
        self.assertEqual(groups(self.model.answer(question("AB"))), {left})
        for features, reason in (("ABE", "insufficient_per_group"), ("AEE", "insufficient_per_group"),
                                 ("AA", "insufficient_cues"), ("ABZ", "unknown_cue"),
                                 ("ABEFI", "exclusive"), ("ABEFIZ", "exclusive")):
            answer = self.model.answer(question(features))
            self.assertEqual(answer["reason"], reason)
            self.assertFalse(answer["findings"])
        self.assertEqual(self.model.answer(question("AB").replace("未见", "甲0"))["reason"], "training_title")

    def test_no_common_witness_for_three_pairwise_overlaps(self):
        rows = {prefix + str(i): set(tokens) for prefix, tokens in
                (("x", "ABCD"), ("y", "EFGH"), ("z", "IJKL")) for i in range(4)}
        rows.update({"xy": set("ABCDEFGH"), "yz": set("EFGHIJKL"), "zx": set("IJKLABCD")})
        model, _ = fit_experiences(rows, checks={})
        for q in ("ABEF", "EFIJ", "IJAB"):
            self.assertEqual(len(groups(model.answer(question(q)))), 2)
        trace = {}
        result = model.answer(question("ABEFIJ"), trace=trace)
        self.assertTrue(all(p["state"] == "supported" for p in trace["pairs"]))
        self.assertEqual(result["reason"], "no_joint_support")
        self.assertFalse(result["findings"])

    def test_existing_work_is_a_membership_readout_separate_from_transfer(self):
        query = "《交1》可能属于哪几类？"
        result = self.model.answer(query)
        self.assertEqual(result["reason"], "learned_membership")
        self.assertNotIn("evidence_state", result)
        expected = {tuple(sorted(n for n in ROWS if n != "交1" and f in ROWS[n])) for f in "AE"}
        self.assertEqual(groups(result), expected)
        self.assertTrue(all(not item["hypothetical"] and not item["matched"] for item in result["findings"]))
        self.assertIn("已学", display({"event": "query", "result": result}))
        report = explain_evidence(self.snapshot, query)
        self.assertEqual(report["answer"], result)
        self.assertNotIn("pairs", report["decision"])
        self.assertEqual(len(report["projections"]), 2)
        for projection in report["projections"]:
            self.assertEqual(projection["title"], "交1")
            self.assertLessEqual(projection["membership"]["error"], projection["membership"]["tolerance"])
        self.assertEqual(self.model.answer("《陌生》可能属于哪几类？")["kind"], "unknown")
        self.assertEqual(self.model.answer(question("AB").replace("未见", "交1"))["reason"], "training_title")

    def test_explanation_matches_readout_and_recovers_without_mutation(self):
        data = self.snapshot.read_bytes()
        for features in ("AI", "ABEF", "EI"):
            report = cli("--concepts", self.snapshot, "explain", question(features))
            self.assertEqual(report["answer"], self.model.answer(question(features)))
            self.assertEqual(report["sources"]["history"], "unavailable")
            self.assertEqual(report["decision"]["spelling"]["decoded"], sorted(ROWS))
            self.assertLessEqual(report["focus"]["error"], report["focus"]["tolerance"])
            for projection in report.get("projections", []):
                self.assertLessEqual(projection["membership"]["error"], projection["membership"]["tolerance"])
        target = explain_evidence(self.snapshot, question("AI"), intervene=True, control=question("EF"))
        trial = target["intervention"]
        self.assertEqual(trial["before"], trial["restored"])
        self.assertEqual(trial["before"]["control"], trial["changed"]["control"])
        self.assertLess(trial["changed"]["target"]["fixed_margin"], 0)
        self.assertEqual(data, self.snapshot.read_bytes())
        self.assertNotIn("focus", explain_evidence(self.snapshot, question("ZZ")))
        for options in ({"position": 0}, {"sequence": -1}, {"intervene": True, "control": question("AB")},
                        {"intervene": True, "control": question("EF"), "units": [-1]}):
            with self.assertRaises(ValueError):
                explain_evidence(self.snapshot, question("AI"), **options)

    def test_no_structure_retains_only_measurements_without_creating_members(self):
        memory = self.root / "uniform" / "memory"
        session = LearningSession(LiveWeights(memory, "synthetic"))
        session.handle("。".join(f"我测试了《甲{i}》的A、B" for i in range(5)))
        destination = self.root / "uniform-read" / "snapshot"
        report = learn_experiences(memory, destination, evidence=True)
        self.assertTrue(report["evidence_only"])
        self.assertEqual(report["units"], 0)
        answer = load_evidence(destination).answer(question("AB"))
        self.assertEqual(answer["evidence_state"], "supported")
        self.assertEqual(answer["findings"], [])

    def test_read_only_cli_and_human_output(self):
        self.assertFalse(general_request(question("ABEF")))
        self.assertFalse(general_request("《交1》可能属于哪些类别？"))
        for features, expected in [("AI", "互斥"), ("EI", "证据不足"), ("ABEF", "按E、F"), ("AE", "共存依据")]:
            result = cli("--concepts", self.snapshot, "ask", question(features))
            self.assertEqual(result, self.model.answer(question(features)))
            self.assertIn(expected, display({"event": "query", "result": result}))
        with self.assertRaisesRegex(ValueError, "self-supervised"):
            cli("--weights", self.source, "consolidate-concepts", self.root / "wrong", "--evidence")
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser().parse_args(["consolidate-concepts", "bad", "--self-supervised", "--refine", "--evidence"])

    def test_publication_is_atomic_and_strict(self):
        before = self.source.read_bytes(), self.snapshot.read_bytes()
        with self.assertRaises(FileExistsError):
            learn_experiences(self.source, self.snapshot, evidence=True)
        with self.assertRaises(ValueError):
            load_experiences(self.snapshot)
        with self.assertRaises(ValueError):
            load_evidence(self.source)
        tensors = load(before[1])
        key = EvidenceNetwork.prefix + "counter"
        value = tensors[key]
        candidate = self.root / "invalid"
        for invalid in (value.float(), torch.full_like(value, torch.nan), value[:-1], torch.full_like(value, 2.)):
            candidate.write_bytes(save({**tensors, key: invalid}))
            with self.assertRaises(ValueError):
                load_evidence(candidate)
        for data in (save(tensors, metadata={"labels": "leak"}), save({**tensors, "extra": value.clone()})):
            candidate.write_bytes(data)
            with self.assertRaises(ValueError):
                load_evidence(candidate)
        with patch("brain.experience_training.os.link", side_effect=OSError("link")), self.assertRaises(OSError):
            learn_experiences(self.source, self.snapshot.with_name("other"), evidence=True)
        self.assertEqual(before, (self.source.read_bytes(), self.snapshot.read_bytes()))
        self.assertEqual(list(self.snapshot.parent.iterdir()), [self.snapshot])

    def test_one_counterexample_beats_many_opposing_samples(self):
        rows = {c + str(i): set(fs) for c, fs in (("甲", "ABC"), ("乙", "DEF")) for i in range(10)}
        checks = {n: {"D" if n.startswith("甲") else "A"} for n in rows}
        rows["例外"] = set("AD")
        model, _ = fit_experiences(rows, checks=checks)
        trace = {}
        answer = model.answer(question("AD"), trace=trace)
        self.assertGreater(min(trace["pairs"][0]["direct"]), 0.8)
        self.assertEqual(trace["pairs"][0]["basis"], "witness")
        self.assertEqual(answer["evidence_state"], "supported")

    def test_explicit_absences_can_be_forgotten_and_restored(self):
        memory = self.root / "edit" / "memory"
        session = LearningSession(LiveWeights(memory, "synthetic"))
        session.handle("。".join(REPORTS + ABSENCES))
        before = memory.read_bytes()
        self.assertEqual(session.handle("/忘记 " + ABSENCES[0])["event"], "forgotten")
        edited = self.root / "edited"
        learn_experiences(memory, edited, evidence=True)
        self.assertEqual(load_evidence(edited).answer(question("AI"))["evidence_state"], "insufficient")
        self.assertEqual(self.model.answer(question("AI"))["evidence_state"], "exclusive")
        self.assertEqual(session.handle("/撤销")["event"], "undone")
        self.assertEqual(before, memory.read_bytes())
        restored = self.root / "restored"
        learn_experiences(memory, restored, evidence=True)
        self.assertEqual(load_evidence(restored).answer(question("AI")), self.model.answer(question("AI")))

    def test_cold_training_and_reading_have_no_teacher_or_source_dependency(self):
        from experiments.concept_cold import cold_answers, isolated_fit
        folder = self.root / "alone"
        folder.mkdir()
        memory = folder / "memory"
        memory.write_bytes(self.source.read_bytes())
        snapshot = self.root / "reader" / "snapshot"
        report = isolated_fit(memory, snapshot, evidence=True)
        self.assertEqual(report["source_sha256"], self.written["after"])
        queries = [question(f) for f in ("AB", "ABEF", "AI", "EI", "A", "AE")] + [
            "《交1》可能属于哪几类？", "/GPT 2+3"]
        self.assertEqual(cold_answers(snapshot, queries, evidence=True), [self.model.answer(q) for q in queries])
