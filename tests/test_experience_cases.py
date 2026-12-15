"""Gold paths are independent of the memory, dictionary and acceptance logic."""
from collections import Counter
import subprocess
import sys
import unittest


class ExperienceCases(unittest.TestCase):
    def test_context_check_never_uses_probes_to_fit_and_is_reproducible(self):
        import torch
        from brain.experience_training import _observations
        from experiments.experience_cases import controls, worlds
        from experiments.experience_context import fit_context
        torch.set_num_threads(1)
        rows, probes = worlds(3900, ((6, 6), (6, 6)), 3)["original"]
        _, cues, x = _observations(rows)
        saved = x.clone()
        random_state = torch.get_rng_state()
        first, second = fit_context(x), fit_context(x)
        self.assertTrue(x.equal(saved))
        self.assertTrue(random_state.equal(torch.get_rng_state()))
        self.assertEqual(first.coefficients.tolist(), second.coefficients.tolist())
        self.assertGreater(float(first.coefficients[0]), 0)
        self.assertTrue(all(first.accepts([cues.index(f) for f in q.features]) for q in probes))
        for q in controls(rows, probes):
            if q.kind in ("sibling", "other_root"):
                self.assertFalse(first.accepts([cues.index(f) for f in q.features]))

    def test_context_check_handles_direct_support_and_missing_evidence(self):
        import torch
        from brain.concept_paths import reports
        from brain.experience_training import _observations
        from experiments.experience_context import fit_context
        from test_hierarchy import LINES
        _, cues, x = _observations(reports([(s, True) for s in LINES])[0])
        check = fit_context(x)
        for pair in [("导航", "离线"), ("联机", "匹配"), ("登录", "收藏", "联机")]:
            self.assertTrue(check.accepts([cues.index(f) for f in pair]))
        self.assertFalse(check.accepts([0]))
        self.assertFalse(check.accepts([0, 0]))
        with self.assertRaises(ValueError):
            fit_context(torch.ones(3, 6))

    def test_external_split_keeps_duplicates_together_and_is_blind_to_type(self):
        from experiments.experience_external import _auc, split

        def record(name, bit, legs, kind):
            row = ["0"] * 16
            row[bit], row[12] = "1", str(legs)
            return [name, *row, kind]

        records = [record("a", 0, 2, "1"), record("b", 0, 2, "1"),
                   record("c", 1, 0, "2"), record("b", 1, 0, "3"),
                   record("d", 1, 4, "2")]
        rows, labels, folds, legs = split(records)
        new_rows, new_labels, reassigned, other = split([r[:-1] + ["x"] for r in records])
        self.assertNotEqual(labels, new_labels)
        self.assertEqual((rows, folds, legs), (new_rows, reassigned, other))
        self.assertEqual(len(legs), 3)
        self.assertTrue(all(len(row) == 2 and len(row & legs) == 1 for row in rows.values()))
        self.assertEqual(len({folds[n] for n in list(rows)[:4]}), 1)
        self.assertEqual(_auc({"a": 1, "b": 1, "c": 0}, {"a"}), 0.75)

    def test_wrong_path_and_early_stop_count_separately(self):
        from brain.concept_paths import path_finding
        from experiments.concept_cases import Case
        from experiments.experience_audit import first_error, scores
        case = Case("fine", "new", ("a", "b"), (("one", "two", "three", "four"), ("one", "two", "three")))
        answer = {"kind": "answer", "findings": [path_finding(case.name, case.path[-1:], case.features)]}
        refused = {"kind": "unknown", "findings": []}
        summary = scores([case] * 3, [answer, refused, refused],
                         ["matched", "incompatible", "insufficient_cues"])["fine"]
        self.assertEqual(summary, dict(total=3, exact=0, wrong=1, refused=2,
                                       right_last_wrong_path=1, critic_rejected=1))
        self.assertEqual(first_error([case] * 2, [refused, answer])["observed"], case.path[-1:])
        self.assertIsNone(first_error([case], [refused]))
        with self.assertRaises(AssertionError):
            scores([case], [])

    @unittest.skipUnless(sys.platform == "win32", "Windows platform fallback")
    def test_isolated_windows_probe_without_wmi_or_shell(self):
        from experiments.concept_cold import _GUARD
        # Simulate an unavailable WMI service in the disposable interpreter.
        preamble = """
import platform
def unavailable(*args):
    raise OSError('no WMI')
platform._wmi_query = unavailable
"""
        assertions = """
assert platform.machine()
for event in ('subprocess.Popen', 'socket.connect', 'sqlite3.connect'):
    try:
        sys.audit(event)
    except AssertionError as exc:
        assert str(exc) == event
    else:
        raise AssertionError('unguarded ' + event)
"""
        child = subprocess.run([sys.executable, "-I", "-B", "-c", preamble + _GUARD + assertions],
                               capture_output=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_marginals_and_cold_pairs_survive_parent_and_cue_switches(self):
        from experiments.experience_cases import worlds
        variants = worlds(3900, ((6, 8), (6, 8)), 3)
        old, base = variants["original"]
        self.assertEqual({q.kind for q in base}, {"parent", "fine", "gap_parent", "gap_fine"})
        for rows, cases in variants.values():
            self.assertEqual(Counter(f for row in rows.values() for f in row),
                             Counter(f for row in old.values() for f in row))
            self.assertEqual({k: len(r) for k, r in rows.items()}, {k: len(r) for k, r in old.items()})
            self.assertEqual([q.text() for q in cases], [q.text() for q in base])
            for q in cases:
                self.assertNotIn(q.name, rows)
                self.assertFalse(any(set(q.features) <= r for r in rows.values()))
                union = {n for n, row in rows.items() if row.intersection(q.features)}
                if q.path:
                    if q.kind.startswith("gap"):
                        self.assertLess(union, set(q.path[-1]))
                    else:
                        self.assertEqual(union, set(q.path[-1]))
        for q, moved, broken in zip(base, variants["parents"][1], variants["cues"][1]):
            self.assertNotEqual(q.path[0], moved.path[0])
            if q.kind.endswith("fine"):
                self.assertEqual(q.path[-1], moved.path[-1])
                self.assertFalse(broken.path)

    def test_conflicting_controls_have_the_same_single_feature_frequencies(self):
        from experiments.experience_cases import controls, worlds
        rows, probes = worlds(3901, ((6, 8), (6, 8)), 3)["original"]
        cases = controls(rows, probes)
        for kind in ("sibling", "other_root"):
            for j in (0, 1):
                self.assertEqual(Counter(q.features[j] for q in probes if q.kind.endswith("fine")),
                                 Counter(q.features[j] for q in cases if q.kind == kind))
        for q in cases:
            if q.kind in ("sibling", "other_root"):
                self.assertFalse(any(set(q.features) <= row for row in rows.values()))
                self.assertFalse(q.path)
