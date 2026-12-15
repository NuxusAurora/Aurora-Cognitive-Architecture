"""Extra observations can invalidate an apparent opposition without adding a witness."""
from pathlib import Path
import tempfile
import unittest

import torch

from brain.evidence_weights import load_evidence
from brain.experience_training import fit_experiences
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from experiments.concept_cold import cold_answers, isolated_fit
from experiments.evidence_audit import exact
from experiments.evidence_cases import panel
from experiments.experience_cases import thin


def query(a, b):
    return f"《未见》有{a}、{b}，可能属于哪几类？"


class Corroboration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dispersed_negative_measurements_do_not_explain_one_another(self):
        # Four A, four B. Eight further measured works have neither.
        rows = {str(i): {"公共"} for i in range(16)}
        for i in range(8):
            rows[str(i)].add("甲" if i < 4 else "乙")
        checks = {name: {"甲", "乙"} - row for name, row in rows.items()}
        first, _ = fit_experiences(rows, checks=checks)
        self.assertEqual(first.answer(query("甲", "乙"))["evidence_state"], "exclusive")
        cautious, info = fit_experiences(rows, checks=checks, corroborate=True)
        self.assertEqual(cautious.answer(query("甲", "乙"))["evidence_state"], "insufficient")
        self.assertEqual(cautious.answer(query("甲", "公共"))["evidence_state"], "supported")
        self.assertGreaterEqual(info["pruned_counters"], 2)
        # The only difference is whether the other eight were explicitly checked.
        targeted = {n: r for n, r in checks.items() if len(r) == 1}
        other, _ = fit_experiences(rows, checks=targeted, corroborate=True)
        self.assertEqual(other.answer(query("甲", "乙"))["evidence_state"], "exclusive")
        for key, value in cautious.state_dict().items():
            if key != "counter":
                self.assertTrue(value.equal(other.state_dict()[key]), key)

    def test_several_disjoint_alternatives_predict_all_measured_absences(self):
        values = "甲乙丙丁"
        rows = {str(i): {values[i % 4], "公共"} for i in range(20)}
        checks = {name: set(values) - row for name, row in rows.items()}
        net, _ = fit_experiences(rows, checks=checks, corroborate=True)
        for i, a in enumerate(values):
            for b in values[i + 1:]:
                self.assertEqual(net.answer(query(a, b))["evidence_state"], "exclusive")
        rows["例外"] = set("甲乙")
        other, _ = fit_experiences(rows, checks=checks, corroborate=True)
        self.assertEqual(other.answer(query("甲", "乙"))["evidence_state"], "supported")

    def test_sparse_shared_member_recovers_from_its_other_positive_cues(self):
        rows, checks, probes = panel(105301, 8, 1)["both"]
        rows = thin(rows, 135301, .2)
        q = next(q for q in probes if q.name == "90098928" and q.kind == "single")
        first, _ = fit_experiences(rows, checks=checks)
        self.assertFalse(exact(q, first.answer(q.text())))
        other, info = fit_experiences(rows, checks=checks, corroborate=True)
        self.assertTrue(exact(q, other.answer(q.text())))
        self.assertGreater(info["gain"], info["pre_recovery_gain"])

    def test_weak_shared_context_needs_additional_corroboration(self):
        from brain.evidence_objective import corroborated_units
        # A stochastic router must not create two votes by splitting a single cue.
        p = torch.tensor([[1., 1., 1., 0., 0.], [1., 1., 1., 0., 0.]])
        h = torch.tensor([[.5, .5]] * 3 + [[.1, .1]])
        self.assertFalse(corroborated_units(h, p).any())
        h[-1] = .5
        self.assertTrue(corroborated_units(h, p).all())
        self.assertEqual(corroborated_units(h[:, :0], p[:0]).numel(), 0)

    def test_detached_file_does_not_need_the_calibration_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source" / "memory"
            trainer = root / "fit" / "memory"
            snapshot = root / "cold" / "snapshot"
            session = LearningSession(LiveWeights(source, "synthetic"))
            events = [f"我测试了《甲{i}》的{'联机、配音' if i < 4 else '剪辑、字幕'}" for i in range(8)]
            events += [f"我测试了《甲{i}》确认不支持{'剪辑' if i < 4 else '联机'}" for i in range(8)]
            self.assertEqual(session.handle("。".join(events))["event"], "learned")
            trainer.parent.mkdir()
            trainer.write_bytes(source.read_bytes())
            report = isolated_fit(trainer, snapshot, evidence=True, corroborate=True)
            self.assertTrue(report["corroborate"])
            qs = [query("联机", "剪辑"), query("剪辑", "字幕")]
            answers = cold_answers(snapshot, qs, evidence=True)
            self.assertEqual([a["evidence_state"] for a in answers], ["exclusive", "supported"])
            self.assertEqual([load_evidence(snapshot).answer(q) for q in qs], answers)
            self.assertEqual(source.read_bytes(), trainer.read_bytes())

    def test_recheck_is_specific_to_an_evidence_fit(self):
        with self.assertRaisesRegex(ValueError, "evidence"):
            fit_experiences({}, corroborate=True)
        from main import parser, run
        for flags in ([], ["--self-supervised"], ["--self-supervised", "--refine"]):
            args = parser().parse_args(["consolidate-concepts", "new", "--corroborate", *flags])
            with self.assertRaisesRegex(ValueError, "evidence"):
                run(args)
