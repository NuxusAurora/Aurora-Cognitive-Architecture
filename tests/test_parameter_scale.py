"""Isolated scaling controls. No checkpoint download and no GPU required."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

from safetensors.torch import load
import torch

from brain.content import ContentNetwork, PagedMemory
from brain.weights import load_weights, weight_bytes
from experiments import backbone_scale, memory_scale, memory_scale_trace
from experiments.native_scoring import QUESTIONS
from tools.fetch_model import MODELS


class MemoryScaleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_intermediate_widths_are_opt_in_and_round_trip_independently(self):
        widths = list(range(224, 384, 32))
        self.assertTrue(set(widths).isdisjoint(memory_scale.WIDTHS))
        args = ["scale", "--mode", "single", "--counts", "60", "--seeds", "33",
                "--widths", *map(str, widths)]
        stream = StringIO()
        with patch("sys.argv", args), redirect_stdout(stream):
            memory_scale.main()
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([r["width"] for r in rows], widths)
        self.assertEqual(len({r["payload_symbols"] for r in rows}), 1)
        self.assertTrue(all(r["exact"] and r["parameters"] == 516 * r["width"] + 259 for r in rows))

    def test_same_material_reloaded_at_two_widths_and_existing_policy(self):
        small, wide, normal = (memory_scale.sample(60, 1212, width) for width in (192, 384, None))
        for row in (small, wide, normal):
            self.assertTrue(row["exact"])
            self.assertEqual((row["active_exact"], row["empty_errors"]), (6, 0))
            self.assertEqual(row["payload_symbols"], small["payload_symbols"])
            self.assertEqual(row["tensor_bytes"], 2 * row["parameters"])
        self.assertEqual((small["parameters"], wide["parameters"]), (99331, 198403))
        self.assertEqual((normal["arm"], normal["parameters"]), ("paged", small["parameters"]))

    def test_experiment_cannot_be_published_or_mistaken_for_a_daily_file(self):
        model = ContentNetwork(hidden_size=384, dense=True)
        data = memory_scale.trial_bytes(model)
        self.assertTrue(all(t.dtype == torch.float16 for t in load(data).values()))
        restored = memory_scale.read_trial(data, 384)
        self.assertTrue(torch.equal(restored.hidden, model.hidden.half().float()))
        with self.assertRaises(ValueError):
            weight_bytes(PagedMemory([restored]))
        with tempfile.TemporaryDirectory() as folder:
            path = memory_scale.transfer(Path(folder), data)
            with self.assertRaises(ValueError):
                load_weights(path)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_incomplete_field_order_polarity_and_empty_errors_all_fail(self):
        expected = {"a": [("甲", True), ("乙", True)], "b": [("丙", False)], "c": [("丁", False)], "d": []}
        reader = Mock(keys=tuple(expected))
        reader.read.side_effect = [list(reversed(expected["a"])), [("丙", True)], None, None]
        row = memory_scale.score(reader, expected)
        self.assertFalse(row["exact"])
        self.assertEqual((row["wrong"], row["unreadable"], row["empty_errors"]), (2, 1, 1))
        with self.assertRaises(AssertionError):
            memory_scale.score(reader, {"a": []})

    def test_temporary_subjects_are_released_after_evaluation_failure(self):
        created = []
        original = memory_scale.transfer

        def track(root, data):
            created.append(root)
            return original(root, data)

        with patch.object(memory_scale, "transfer", track), \
                patch.object(memory_scale, "score", side_effect=RuntimeError("read failed")):
            with self.assertRaisesRegex(RuntimeError, "read failed"):
                memory_scale.sample(60, 33, 192)
        self.assertEqual(len(created), 1)
        self.assertFalse(created[0].exists())

    def test_step_budget_is_reported_and_short_training_is_not_an_exact_read(self):
        limited = memory_scale.sample(60, 33, 192, steps=1)
        self.assertEqual((limited["limit"], limited["steps"]), (1, 1))
        self.assertFalse(limited["exact"])
        self.assertGreater(limited["unreadable"], 0)
        with self.assertRaises(ValueError):
            memory_scale.sample(60, 33, None, steps=1)

    def test_appends_branch_from_the_same_snapshot_and_match_normal_updates(self):
        from experiments.memory_scale_updates import append_trials
        small, wide = (append_trials(33, width, count=60) for width in (192, 384))
        self.assertTrue(small["checked_against_learn"])
        self.assertFalse(wide["checked_against_learn"])
        for panel in (small, wide):
            rows = panel["trials"]
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({row["key"] for row in rows}), 6)
            self.assertTrue(all(row["records"] == 61 and row["exact"] for row in rows))
            self.assertTrue(all(row["steps"] <= 180 and row["empty_errors"] == 0 for row in rows))
        self.assertEqual([r["payload_symbols"] for r in small["trials"]],
                         [r["payload_symbols"] for r in wide["trials"]])
        with self.assertRaisesRegex(ValueError, "normal page budget"):
            append_trials(33, 384, count=660)

    def test_append_cli_can_select_a_width_from_the_capacity_follow_up(self):
        from experiments import memory_scale_updates as updates
        trial = updates.append_trials
        stream = StringIO()
        with patch("sys.argv", ["append", "--widths", "224"]), patch.object(updates, "SEEDS", (33,)), \
                patch.object(updates, "append_trials", side_effect=lambda s, w: trial(s, w, count=60)), \
                redirect_stdout(stream):
            updates.main()
        report = json.loads(stream.getvalue())
        self.assertEqual((report["width"], report["seed"]), (224, 33))
        self.assertTrue(all(r["exact"] for r in report["trials"]))

    def test_failed_continuation_spends_only_the_remaining_budget_on_a_fresh_fit(self):
        from experiments import memory_scale_updates as updates
        original, fresh = object(), object()
        failed = {"checks": {"known": False}, "steps": 35}
        passed = {"checks": {"known": True}, "steps": 65}
        with patch.object(updates, "fit_fields", side_effect=[(None, failed), (fresh, passed)]) as fit:
            model, steps, rebuilt, valid = updates.continue_fit({}, original, 384)
        self.assertEqual((model, steps, rebuilt, valid), (fresh, 100, True, True))
        self.assertEqual(fit.call_args_list[0].args[1], 35)
        self.assertIs(fit.call_args_list[0].kwargs["previous"], original)
        self.assertEqual(fit.call_args_list[1].args[1], 145)
        self.assertNotIn("previous", fit.call_args_list[1].kwargs)
        self.assertTrue(all(c.kwargs["hidden_size"] == 384 and c.kwargs["dense"] for c in fit.call_args_list))

    def test_summary_keeps_failures_but_excludes_early_refusals_from_read_times(self):
        rows = [dict(arm="single", width=192, count=60, seed=33, limit=180, parameters=99331,
                     steps=180, fit_s=10, read_ms=1, exact=False),
                dict(arm="single", width=192, count=60, seed=1212, limit=180, parameters=99331,
                     steps=80, fit_s=4, read_ms=40, exact=True)]
        def summarize(sample):
            return memory_scale.summarize(sample, [60], [33, 1212], [192], 180)
        group, = summarize(rows)
        self.assertEqual((group["passed"], group["total"], group["read_ms"]), (1, 2, 40))
        for invalid in (rows[:-1], rows * 2, [rows[0], {**rows[1], "limit": 30}]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_wide_copy_keeps_rules_provenance_and_reversible_intervention_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            fields, source = memory_scale_trace.material(Path(folder))
        result = memory_scale_trace.run(384, fields, details=True)
        self.assertTrue(result["verified"])
        self.assertTrue(source["revision"]["input_matches"])
        self.assertEqual(result["detached"]["history"], "unavailable")
        self.assertEqual(len(result["detached"]["facts"]), 2)
        self.assertEqual(result["traces"]["rejected"]["decision"]["stop"], "no_supported_category_match")
        for trace in result["traces"].values():
            focus = trace["focus"]
            self.assertEqual(len(focus["neurons"]), 384)
            self.assertLessEqual(focus["error"], focus["tolerance"])
        trial = result["interventions"]["positive"]
        self.assertEqual(trial["before"], trial["restored"])
        self.assertEqual(trial["changed"]["target"]["answer"]["kind"], "unknown")
        self.assertEqual(trial["changed"]["control"]["answer"], trial["before"]["control"]["answer"])
        self.assertEqual(result["categories"]["before_observation"], [])
        self.assertIn(memory_scale_trace.NEW, result["categories"]["with"])
        self.assertNotIn(memory_scale_trace.NEW, result["categories"]["without"])
        self.assertEqual(result["taught"]["signals"], 38)
        self.assertEqual(result["taught"]["choices"]["n"], 48)
        self.assertEqual(result["taught"]["choices"]["foils"], 24)
        self.assertEqual(result["taught"], source["taught"])


class BackboneScaleTests(unittest.TestCase):
    def test_recheck_balances_positions_and_moves_only_the_instruction(self):
        from experiments import backbone_ledger as ledger
        last, first = ledger.questions(), ledger.questions(instruction_first=True)
        self.assertEqual(len(last), 96 * 3)
        self.assertEqual(len({q for _, q, _ in last}), len(last))
        self.assertTrue({q for _, q, _ in last}.isdisjoint(q for _, q, _ in backbone_scale.short_questions()))
        positions = Counter()
        for index in range(0, len(last), 3):
            group = last[index:index + 3]
            self.assertEqual([kind for kind, _, _ in group], ["revision", "unchanged", "unknown"])
            head = group[0][1].split("号。后来")[0]
            pairs = re.findall(r"(.)组是(\d+)", head)
            names = [name for name, _ in pairs]
            self.assertEqual(len(set(names)), 3)
            changed, number = re.search(r"后来(.)组改为(\d+)号", group[0][1]).groups()
            keys = [re.search(r"(.)组现在是几号", prompt)[1] for _, prompt, _ in group]
            self.assertEqual(changed, keys[0])
            self.assertNotIn(keys[2], names)
            positions[names.index(changed), names.index(keys[1])] += 1
            self.assertEqual([answer for _, _, answer in group], [number, dict(pairs)[keys[1]], "未知"])
        self.assertEqual(positions, Counter({(i, j): 16 for i in range(3) for j in range(3) if i != j}))
        instruction = "只写数字，没有记录只写未知。"
        self.assertEqual(first, [(k, instruction + q.removesuffix(instruction), a) for k, q, a in last])

    def test_recheck_rejects_blanket_unknown_and_unfinished_answers(self):
        from experiments import backbone_ledger as ledger
        rows = ledger.questions()[:6]
        replies = [{"text": text, "ended": True} for _, _, text in rows]
        replies[0]["text"] = "未知。"
        replies[2]["ended"] = False
        report = ledger.score(rows, replies)
        self.assertEqual((report["false_unknown"], report["complete"], report["tables"]), (1, 1, 2))
        self.assertEqual(report["scores"]["unknown"]["correct"], 1)
        self.assertEqual(report["scores"]["unknown"]["unfinished"], 1)
        self.assertEqual(ledger.score(rows, [{"text": "未知", "ended": True}] * 6)["complete"], 0)
        with self.assertRaises(ValueError):
            ledger.score(rows[:-1], replies[:-1])

    def test_full_fast_panel_extends_the_same_people_and_scores_both_questions(self):
        from experiments import fast_capacity as fast
        self.assertEqual(fast.ALL_QUERY_SIZES, (384, 672))
        for seed in fast.SEEDS["confirm"]:
            items = fast.corpus(seed, 672)
            self.assertEqual(len({(x.subject, x.relation) for x in items}), 672)
            self.assertEqual(items[:384], fast.corpus(seed, 384))
        keys = torch.eye(72)
        queries = keys.repeat_interleave(2, dim=0)
        queries[-1] = keys[0]
        with patch.object(fast, "inputs", return_value=(keys, queries)), \
                patch.object(fast, "ALL_QUERY_SIZES", (72,)):
            sample, = fast.study_seed(None, 71, (72,))
            full = fast.study(Mock(), "confirm", all_queries=True)
        self.assertEqual(sample["methods"]["competitive8"]["count"], 128)
        self.assertNotIn("missed_queries", sample["methods"]["competitive8"])
        total = full["aggregate"][72]["competitive8"]
        self.assertEqual((total["count"], total["top1"]), (432, 429))
        for seed in full["seeds"].values():
            self.assertEqual(seed[0]["methods"]["competitive8"]["missed_queries"], [143])

    def test_pin_sharded_weights_separately_from_default(self):
        original, wide = (MODELS[name][2] for name in ("qwen2.5-0.5b-instruct", "qwen2.5-3b-instruct"))
        self.assertIn("model.safetensors", original)
        self.assertNotIn("model.safetensors", wide)
        self.assertIn("model.safetensors.index.json", wide)
        self.assertEqual(sum(len(checksum) == 64 for checksum in wide.values()), 2)
        self.assertEqual(wide["tokenizer.json"], original["tokenizer.json"])
        self.assertNotEqual(wide["LICENSE"], original["LICENSE"])

    def test_fixed_panels_keep_related_questions_and_unknowns_separate(self):
        rows = backbone_scale.short_questions()
        self.assertEqual(rows, backbone_scale.short_questions())
        self.assertEqual(len(set(q for _, q, _ in rows)), len(rows))
        self.assertEqual([(q, a) for _, q, a in rows[:8]], list(QUESTIONS))
        self.assertEqual(Counter(k for k, _, _ in rows), dict(original=8, revision=16, unchanged=16,
                                                              unknown=16, link=16, arithmetic=16))
        for i in range(8, len(rows), 5):
            revised, kept, unknown = rows[i:i+3]
            tables = set()
            for _, question, expected in (revised, kept, unknown):
                original, change, request = question.split("。", 2)
                tables.add((original, change))
                numbers = dict(re.findall(r"(.)组是(\d+)号", original))
                numbers.update(re.findall(r"(.)组改为(\d+)号", change))
                self.assertEqual(numbers.get(request[0], "未知"), expected)
            self.assertEqual(len(tables), 1)
            self.assertEqual(unknown[-1], "未知")
            self.assertNotEqual(revised[-1], kept[-1])

    def test_incomplete_completion_and_extra_text_are_not_exact(self):
        sample = backbone_scale.short_questions()[:3]
        outputs = [{"text": "8", "ended": False}, {"text": "北京。", "ended": True},
                   {"text": "答案是足", "ended": True}]
        result, cases = backbone_scale.grade(sample, outputs)
        self.assertEqual(result["original"], {"correct": 1, "total": 3, "unfinished": 1})
        self.assertEqual([row["hit"] for row in cases], [False, True, False])
        with self.assertRaises(ValueError):
            backbone_scale.grade(sample, outputs[:-1])

    def test_trainable_baseline_is_refused(self):
        encoder = Mock()
        encoder.describe.return_value = {"trainable_backbone_parameters": 1}
        with self.assertRaisesRegex(ValueError, "frozen"):
            backbone_scale.run(encoder, None)
        encoder.encode.assert_not_called()

    def test_report_pairing_requires_unchanged_material_and_matching_runtime(self):
        first = {"model": {"parameters": 10, "signature": "A", "device": "cuda", "dtype": "fp16",
                           "torch": "test", "trainable_backbone_parameters": 0, "unchanged": True},
                 "materials_sha256": "setA", "taught": {"sha256": "memory"}}
        second = {**first, "model": {**first["model"], "parameters": 20, "signature": "B"}}
        backbone_scale.check_pair(first, second)
        for invalid in (first, {**second, "materials_sha256": "setB"},
                        {**second, "taught": {"sha256": "other"}},
                        {**second, "model": {**second["model"], "device": "cpu"}},
                        {**second, "model": {**second["model"], "unchanged": False}}):
            with self.assertRaises(ValueError):
                backbone_scale.check_pair(first, invalid)

    def test_paired_gains_do_not_hide_losses_or_unmatched_questions(self):
        before = {"a": False, "b": True, "c": False, "d": True}
        after = {"d": True, "c": True, "b": False, "a": True}
        self.assertEqual(backbone_scale.paired(before, after),
                         {"before": 2, "after": 3, "gain": 2, "loss": 1, "total": 4})
        with self.assertRaises(ValueError):
            backbone_scale.paired(before, {"other": True})

    def test_each_comparison_is_against_the_smallest_with_foils_separate(self):
        def report(size, hit, reject):
            decision = "next" if hit else None
            foil = None if reject else "brief"
            return {
                "model": {"parameters": size, "signature": str(size), "device": "cpu",
                          "dtype": "fp32", "torch": "test", "trainable_backbone_parameters": 0,
                          "unchanged": True},
                "materials_sha256": "same",
                "language": {"cases": [{"question": "题", "hit": hit}]},
                "taught": {"sha256": "same", "cases": {
                    "正例": {"expected": "next", "chat": decision, "candidate": "brief"},
                    "反例": {"expected": "other", "chat": foil}}},
                "replay": {"cases": [{"text": "正例", "wanted": "next", "full": decision},
                                     {"text": "反例", "wanted": "other", "full": foil}]},
            }
        base, middle, large = report(1, False, True), report(2, True, False), report(3, True, True)
        a, b = backbone_scale.compare([base, middle, large])["comparisons"]
        for k in ("short", "taught", "replay"):
            self.assertEqual(a[k]["gain"], 1)
            self.assertEqual(b[k], a[k])
            self.assertEqual(b[k]["total"], 1)
        for k in ("taught_rejections", "replay_rejections"):
            self.assertEqual((a[k]["loss"], b[k]["loss"], b[k]["gain"]), (1, 0, 0))
        large["replay"]["cases"].append(large["replay"]["cases"][0])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            backbone_scale.compare([base, large])
