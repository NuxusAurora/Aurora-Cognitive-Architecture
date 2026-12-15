import tempfile
import unittest
from pathlib import Path

import torch

from brain.binding import BindingReadout
from brain.consolidation import consolidate
from brain.cortex import ReplayGroup
from brain.replay_cues import enriched_cues
from brain.runtime import open_brain, parameter_answer
from experiments.study_metrics import fixture, load_probes
from test_memory import FixtureEncoder


class BindingTests(unittest.TestCase):
    def test_enriched_replay_does_not_contain_a_held_out_question(self):
        for split in ("dev", "confirm", "replica-a", "replica-b"):
            fixture_data, _ = fixture(split, "probes")
            probes = load_probes(fixture_data)
            groups = [ReplayGroup(p.subject, p.relation, {}) for p in probes if p.timeline]
            queries = {c.text for c in enriched_cues(groups)}
            self.assertFalse(queries & {p.text for p in probes})

    def test_extension_preserves_axes_unknown_routes_and_unwritten_cells(self):
        head = BindingReadout(["乙"], ["色"], [("蓝", True)], 4)
        with torch.no_grad():
            head.subject_router.weight.fill_(2)
            head.relation_router.bias[-1] = 4
            head.bindings.fill_(7)
        new = head.extend(["甲"], ["城"], [("白", True)])
        s, r, v = new.subjects.index("乙"), new.relations.index("色"), new.labels.index(("蓝", True))
        self.assertEqual(new.bindings[s, r, v].item(), 7)
        self.assertEqual(new.bindings[new.subjects.index("甲"), r, v].item(), -3)
        self.assertTrue(torch.equal(new.subject_router.weight[-1], head.subject_router.weight[-1]))
        self.assertEqual(new.relation_router.bias[-1].item(), 4)

    def test_switch_recipe_snapshot_ablate_roll_back_and_resume(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(Path(folder), enc) as (fast, versions):
            for text in ["青崖的代号是夜莺。", "青崖喜欢纸牌。", "桦池的代号是流沙。"]:
                fast.remember(text, source="test")
            linear = consolidate(enc, fast.ledger, versions)
            self.assertEqual(linear["status"], "promoted")
            trained = consolidate(enc, fast.ledger, versions, recipe="binding")
            self.assertEqual(trained["status"], "promoted", trained)
            self.assertGreater(trained["metrics"]["parameter_delta_l2"]["bindings"], 0)
            snap = versions.load()
            self.assertEqual(snap.recipe, "binding")
            self.assertEqual(versions.versions()[-1]["format"], 2)
            queries = ["青崖的代号是什么？"]
            features = enc.encode(queries)
            self.assertEqual([label for label, _ in snap.head.classify(features, texts=queries)[0]], [("夜莺", True)])
            s, r = snap.head.subjects.index("桦池"), snap.head.relations.index("喜欢")
            self.assertTrue((snap.head.bindings[s, r] == -3).all())
            with torch.no_grad():
                snap.head.bindings.zero_()
            self.assertEqual(snap.head.classify(features, texts=queries), [[]])
            self.assertEqual(parameter_answer(enc, versions, "青崖的代号是什么？")["findings"][0]["value"], "夜莺")
            self.assertEqual(consolidate(enc, fast.ledger, versions)["status"], "unchanged")
            versions.rollback(linear["active"])
            self.assertEqual(versions.load().recipe, "linear")
            versions.rollback(trained["active"])
            self.assertEqual(versions.load().recipe, "binding")

    def test_shared_value_traces_only_the_predicted_binding(self):
        torch.set_num_threads(1)
        enc = FixtureEncoder()
        with tempfile.TemporaryDirectory() as folder, open_brain(Path(folder), enc) as (fast, versions):
            for who in ("青崖", "桦池"):
                fast.remember(f"{who}喜欢纸牌。", source=who)
            fast.remember("纸牌属于桌游。", source="目录")
            self.assertEqual(consolidate(enc, fast.ledger, versions, recipe="binding")["status"], "promoted")
            first = parameter_answer(enc, versions, "青崖喜欢什么？")["findings"]
            second = parameter_answer(enc, versions, "桦池喜欢什么？")["findings"]
            chain = parameter_answer(enc, versions, "桦池喜欢什么？", then="类别")["findings"]
            self.assertEqual((first[0]["training_sources"], second[0]["training_sources"]), ([1], [2]))
            self.assertEqual(second[0]["source_scope"], "learned_binding")
            self.assertEqual(chain[0]["training_sources"], [2, 3])
