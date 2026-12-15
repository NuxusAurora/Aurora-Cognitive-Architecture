"""Exercise the parts that must remain separate: hierarchy, votes, evidence and publication."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from brain.concept_paths import resolve
from brain.encounters import EVENTS
from brain.explanation import explain
from brain.hierarchy import hierarchy, paths_by_feature
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.memory_language import display


LEFT = ("北辰", "星岚", "浮桥", "苍山")
RIGHT = ("晨光", "日落", "晴空", "晚风")
OUTSIDE = ("川流", "林间", "清泉")
PARENT = tuple(sorted(LEFT + RIGHT))
OVERVIEW = "我测试过的作品可以怎么分层？"
FINE = "《海岸》有匹配、联机，可能属于哪个大类和小类？"
BROAD = "《海岸》有登录、收藏，可能属于哪个大类和小类？"
CONFLICT = "《海岸》有联机、配音，可能属于哪个大类和小类？"
LINES = tuple(f"我测试了《{name}》的登录、收藏、存档、组队、{suffix}"
              for name, suffix in zip(LEFT, ("匹配", "匹配", "联机", "联机"))) + tuple(
    f"我完成了《{name}》的登录、收藏、字幕、配音" for name in RIGHT) + tuple(
    f"我测试了《{name}》的导航、离线" for name in OUTSIDE)


class HierarchyTests(unittest.TestCase):
    def test_large_child_private_features_are_not_reported_as_parent_anchors(self):
        rows = {label + str(i): set(cues) for label, count, cues in
                (("a", 4, "ABXY"), ("b", 8, "CDXY"), ("c", 4, "EF")) for i in range(count)}
        parent, = [b for b in hierarchy(rows) if len(b.path[-1]) == 12]
        self.assertEqual(set(parent.core), {"X", "Y"})

    def test_incomplete_profiles_use_replicated_cues_and_never_bridge_by_voting_twice(self):
        rows = {label + str(i): set(cues) for label, cues in
                (("a", "AB"), ("b", "CD"), ("c", "EF")) for i in range(6)}
        for i in range(3):
            rows[f"a{i}"].add("J")
            rows[f"a{i+3}"].add("K")
        rows["a0"].remove("A")
        rows["a5"].remove("K")
        index = paths_by_feature(hierarchy(rows))
        self.assertEqual(index["J"], (tuple(f"a{i}" for i in range(6)),))
        self.assertEqual(index["K"], index["J"])
        # An extra work with two supported cues from two different branches
        # cannot be assigned to either. Unrelated leaves must still survive.
        for key, cues in (("a", "PQ"), ("b", "RS")):
            for i in range(4):
                rows[f"{key}{i + 1}"].add(cues[i // 2])
        rows["noise"] = set("PQRS")
        groups = hierarchy(rows)
        self.assertFalse(any("noise" in g.path[-1] for g in groups))
        self.assertEqual(sorted(len(g.path[-1]) for g in groups), [6, 6, 6])

    def test_equal_or_unequal_groups_sharing_one_cue_never_get_a_parent(self):
        for size in (4, 8, 13):
            rows = {label + str(i): set(cues) for label, count, cues in
                    (("a", 4, "ABX"), ("b", size, "CDX"), ("c", 5, "EF")) for i in range(count)}
            tree = hierarchy(rows)
            self.assertEqual(sorted(len(b.path[-1]) for b in tree), sorted([4, size, 5]))
            self.assertNotIn("X", paths_by_feature(tree))

    def test_large_middle_group_must_not_bridge_unrelated_ends(self):
        # X,Y cover A+B, U,V cover B+C. Both cover 80% of the merged component.
        rows = {label + str(i): set(cues) for label, count, cues in
                (("a", 5, "ABXY"), ("b", 15, "CDXYUV"), ("c", 5, "EFUV"), ("d", 5, "GH"))
                for i in range(count)}
        for universal in (set(), {"context"}):
            profiles = {n: row | universal for n, row in rows.items()}
            tree = hierarchy(profiles)
            self.assertTrue(any("d0" in node.path[-1] for node in tree))
            self.assertFalse(any({"a0", "c0"}.issubset(node.path[-1]) for node in tree))

    def test_extra_names_for_one_cut_do_not_outvote_a_different_cut(self):
        rows = {str(i): set("ABCDxy" if i < 3 else "EFGHxy" if i < 6 else "IJ") for i in range(9)}
        for i in "012345":
            rows[i].add("K" if i in "014" else "L")
        self.assertEqual(sorted(len(n.path[-1]) for n in hierarchy(rows)), [3, 6])

    def test_restricted_view_of_a_wider_cue_is_still_counterevidence(self):
        rows = {str(i): set("ABxy" if i < 3 else "CDxy" if i < 6 else "EF") for i in range(9)}
        for i in "012345678":
            rows[i].add("K" if i in "0147" else "L")
        self.assertEqual(sorted(len(n.path[-1]) for n in hierarchy(rows)), [3, 6])

    def test_more_cross_cutting_than_local_evidence_prevents_a_spurious_split(self):
        profiles = {str(i): set("ABxy" if i < 3 else "CDxy" if i < 6 else "EF") for i in range(9)}
        baseline = hierarchy(profiles)
        self.assertEqual(sorted(len(node.path[-1]) for node in baseline), [3, 3, 3, 6])
        # Three different cuts contradict the initially plausible AB/CD split.
        for j, left in enumerate(("013", "024", "125")):
            for i in "012345":
                profiles[i].add(f"{j}-{int(i in left)}")
        self.assertEqual(sorted(len(n.path[-1]) for n in hierarchy(profiles)), [3, 6])

    def test_unbalanced_nested_partitions_and_no_global_parent(self):
        rows = {str(i): set("all") for i in range(20)}
        for start, end, cues in [(0, 17, "pq"), (0, 10, "rs"), (0, 4, "AB"), (4, 7, "CD"),
                                 (7, 10, "EF"), (10, 17, "GH"), (17, 20, "IJ")]:
            for i in range(start, end):
                rows[str(i)].update(cues)
        index = paths_by_feature(hierarchy(rows))
        self.assertEqual([len(s) for s in index["A"]], [17, 10, 4])
        self.assertEqual([len(s) for s in index["C"]], [17, 10, 3])
        self.assertNotIn("a", index)
        self.assertEqual(index, paths_by_feature(hierarchy(dict(reversed(rows.items())))))
        self.assertEqual(resolve({f: index[f] for f in "rsA"}), index["r"])
        self.assertFalse(resolve({f: index[f] for f in "ABC"}))

    def test_background_singletons_and_unfinished_splits(self):
        self.assertFalse(hierarchy({str(i): set("AB") for i in range(6)}))
        rows = {str(i): set("xy" if i < 7 else "CD") for i in range(10)}
        for i in range(6):
            rows[str(i)].update("AB" if i < 3 else "EF")
        self.assertEqual(sorted(len(n.path[-1]) for n in hierarchy(rows)), [3, 7])
        with self.assertRaises(ValueError):
            hierarchy({"a": {str(i) for i in range(65)}})
        with self.assertRaises(ValueError):
            hierarchy({str(i): set("xy") for i in range(129)})


class HierarchySessionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "memory.safetensors"
        self.store = LiveWeights(self.path, "synthetic")
        self.chat = LearningSession(self.store, Mock(side_effect=AssertionError("unexpected call")))
        self.assertEqual(self.chat.handle("。".join(LINES))["event"], "learned")

    def test_ask_discover_and_explain_two_levels_then_broad_only(self):
        before = self.path.read_bytes()
        overview = self.chat.handle(OVERVIEW)
        self.assertEqual(overview["event"], "query")
        self.assertEqual({tuple(f["peers"]) for f in overview["result"]["findings"]},
                         {PARENT, tuple(sorted(LEFT)), tuple(sorted(RIGHT)), tuple(sorted(OUTSIDE))})
        self.assertIn("第 2 层", display(overview))
        for question, expected in [(FINE, [list(PARENT), sorted(LEFT)]), (BROAD, [list(PARENT)])]:
            report = explain(self.path, question)
            answer = self.chat.handle(question)
            self.assertEqual(report["answer"], answer["result"])
            self.assertEqual(report["answer"]["findings"][0]["path"], expected)
            self.assertIn("推测", display(answer))
            self.assertEqual(report["decision"]["rule"], "context_hierarchy")
            self.assertEqual(report["focus"]["key"], EVENTS)
            self.assertEqual({f["value"] for f in report["sources"]["facts"]}, set(LINES[:8]))
            self.assertTrue(all(f["origin"] == "local_record" for f in report["sources"]["facts"]))
        trace = explain(self.path, CONFLICT)
        self.assertEqual(trace["answer"]["kind"], "unknown")
        self.assertEqual(trace["decision"]["stop"], "conflicting_groups")
        self.assertEqual(self.path.read_bytes(), before)

    def test_existing_target_never_votes_for_itself_and_undo_restores_source(self):
        line = "我测试了《海岸》的联机、匹配"
        self.chat.handle(line)
        query = "《海岸》可能属于哪个大类和小类？"
        report = explain(self.path, query)
        self.assertNotIn("海岸", report["decision"]["induction"]["training"])
        self.assertEqual(report["answer"]["findings"][0]["peers"], sorted(LEFT))
        self.assertIn(line, [f["value"] for f in report["sources"]["facts"]])
        before = self.path.read_bytes()
        self.assertEqual(self.chat.handle("/忘记 " + line)["event"], "forgotten")
        self.assertEqual(self.store.read().answer(query)["kind"], "unknown")
        self.assertEqual(self.chat.handle("/撤销")["event"], "undone")
        self.assertEqual(self.path.read_bytes(), before)
        model = self.store.read()
        with patch.object(model, "read", return_value=None):
            self.assertEqual(model.answer(FINE)["kind"], "unknown")
