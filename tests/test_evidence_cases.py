"""Contracts for anonymous material and failures observed on development subjects."""
import unittest

import torch

from brain.experience_training import fit_experiences
from experiments.evidence_cases import panel


class EvidenceCases(unittest.TestCase):
    def test_exception_demo_uses_only_training_rows_and_two_new_positives(self):
        from experiments.evidence_exception import statements
        from brain.concept_paths import reports
        from brain.evidence_objective import absence_reports
        rows = {"甲": {"E", "X"}, "乙": {"M"}, "丙": {"M", "E", "Y"}}
        folds = {"甲": 1, "乙": 1, "丙": 0}
        before, after = statements(rows, folds, {"E": "产卵", "M": "哺乳"})
        events = [(line, True) for line in before]
        self.assertEqual(reports(events)[0], {"甲": {"产卵", "X"}, "乙": {"哺乳"}})
        self.assertEqual(absence_reports(events), {"甲": {"哺乳"}, "乙": {"产卵", "X"}})
        self.assertEqual(after, ["我测试了《鸭嘴兽》的产卵、哺乳"])
        self.assertNotIn("Y", "".join(before + after))

    def test_external_extra_labels_are_removed_before_anonymization_and_splitting(self):
        from experiments.evidence_external import material
        records = [[str(i), *(["0"] * 16), str(i % 2)] for i in range(12)]
        for i, row in enumerate(records):
            row[13] = str(i % 3)
        original = material(records, multiple=True)
        for i, row in enumerate(records):
            row[5], row[6], row[-1] = str(i % 2), str(int(i % 3 == 0)), str(i % 4)
        altered = material(records, multiple=True)
        self.assertNotEqual(original[1], altered[1])
        for i in (0, 2, 3):
            self.assertEqual(original[i], altered[i])

    def test_rejecting_everything_cannot_pass_the_conflict_or_overlap_tests(self):
        from experiments.evidence_audit import scores
        probes = panel(3101)["both"][2]
        refusal = {"kind": "unknown", "reason": "insufficient_cues",
                   "evidence_state": "insufficient", "findings": []}
        result, errors = scores(probes, [refusal] * len(probes))
        for kind in ("single", "multi", "conflict", "direct", "partial"):
            self.assertEqual(result[kind]["exact"], 0)
            self.assertIn(kind, errors)
        self.assertEqual(result["insufficient"]["exact"], result["insufficient"]["total"])

    def test_controls_preserve_the_positive_matrix_and_hide_both_direct_checks(self):
        variants = panel(3102)
        rows, negatives, probes = variants["both"]
        self.assertEqual(rows, variants["untested"][0])
        self.assertEqual(rows, variants["one_way"][0])
        self.assertEqual(rows, variants["swap"][0])
        self.assertEqual([q.text() for q in probes], [q.text() for q in variants["untested"][2]])
        for q in probes:
            if q.kind == "conflict":
                for name, row in rows.items():
                    if row.intersection(q.cues):
                        self.assertFalse(negatives.get(name, set()).intersection(q.cues))
            if q.kind == "multi":
                self.assertFalse(any(len(row.intersection(q.cues)) > 1 for row in rows.values()))
                left, right = map(set, q.groups)
                self.assertTrue(left & right and left - right and right - left)

    def test_sparse_features_remain_attached_to_crossing_contexts(self):
        torch.set_num_threads(1)
        for seed, kind in [(3102, "conflict"), (3112, "triple")]:
            with self.subTest(seed=seed):
                rows, checks, probes = panel(seed, triple=kind == "triple")["both"]
                model, _ = fit_experiences(rows, checks=checks)
                for q in probes:
                    if q.kind != kind:
                        continue
                    result = model.answer(q.text())
                    self.assertEqual(result["evidence_state"], q.state, q.text())
                    self.assertEqual(tuple(tuple(f["peers"]) for f in result["findings"]), q.groups)

    def test_explicit_checks_can_overrule_a_shared_context(self):
        torch.set_num_threads(1)
        rows, _, probes = panel(3102)["both"]
        target = next(q for q in probes if q.kind == "single")
        a, b = target.cues
        left = {n: {b} for n, fs in rows.items() if a in fs}
        right = {n: {a} for n, fs in rows.items() if b in fs}
        for checks, state in ((left, "insufficient"), ({**left, **right}, "exclusive")):
            with self.subTest(state=state):
                model, _ = fit_experiences(rows, checks=checks)
                trace = {}
                result = model.answer(target.text(), trace=trace)
                self.assertGreater(trace["pairs"][0]["shared"], 0.8)
                self.assertEqual(result["evidence_state"], state)
                self.assertFalse(result["findings"])
