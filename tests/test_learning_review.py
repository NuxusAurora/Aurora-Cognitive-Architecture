"""The independent reader never receives the execution trace or a condition label."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from experiments.learning_material import (CHANGE, COHORTS, DIGESTS, POLICIES, PUBLIC, cases, digest,
                                           public_questions, save, sealed)
from experiments.learning_review import (KEYS, anonymize, assessment, blind, execution, material,
                                         providers, read_ratings)
from experiments.learning_source import load, source_digest


class LearningEvaluation(TestCase):
    @staticmethod
    def trial(suite, sources):
        rows = []
        for case in cases(suite):
            names = ["fixed", *sources]
            conditions = {p: {"history": {"identity": case["id"]},
                              "final": {k: {"version": "paired"} for k in names}} for p in POLICIES}
            rows.append({"id": case["id"], "conditions": conditions,
                         "controls": dict.fromkeys(names) if case["kind"] in CHANGE else {}})
        return {"suite": suite, "digest": DIGESTS[suite], "trials": rows,
                "models": {k: v["signature"] for k, v in sources.items()},
                "answers": {k: source_digest(v) for k, v in sources.items()}}

    def test_supplement_cannot_replace_a_paired_model_run(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(providers("E"), ("fixed",))
            for label in DIGESTS:
                save(root / label, self.trial(label, {}))
            self.assertEqual(set(material([root / "E", root / "F"], sources={})), {"E", "F"})
            for labels in ["AB", "CD", "CE", "EE", "F"]:
                with self.assertRaises(ValueError):
                    material([root / label for label in labels], sources={})
            trial = self.trial("F", {})
            trial["models"]["model_1"] = "unexpected"
            save(root / "invalid", trial)
            with self.assertRaises(ValueError):
                material([root / "E", root / "invalid"])

    def test_require_unique_learners_conditions_source_digests_and_controls(self):
        sources = {k: {"signature": k, "prompt": "p", "responses": {}} for k in providers("C")[1:]}
        with TemporaryDirectory() as d:
            paths = [Path(d) / label for label in "CD"]
            for path in paths:
                save(path, self.trial(path.name, sources))
            self.assertEqual(set(material(paths, sources=sources)), set("CD"))
            for fault in ("source", "identity", "reuse", "version", "controls", "missing"):
                trial = self.trial("D", sources)
                first = trial["trials"][0]
                row = first["conditions"]["rules"]
                if fault == "source":
                    trial["answers"]["model_2"] = "changed"
                elif fault == "identity":
                    row["history"]["identity"] = "another"
                elif fault == "reuse":
                    for entry in first["conditions"].values():
                        entry["history"]["identity"] = "C01"
                elif fault == "version":
                    row["final"]["fixed"]["version"] = "changed"
                elif fault == "controls":
                    next(t for t in trial["trials"] if t["controls"])["controls"].clear()
                else:
                    del trial["answers"]
                paths[1].write_text(json.dumps(trial), encoding="utf8")
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    material(paths, sources=sources)

    def test_inputs_sealed_separately_from_keys(self):
        for label in DIGESTS:
            inputs = cases(label)
            keys = sealed(label, "key", KEYS[label])
            self.assertEqual({r['id'] for r in inputs}, {r['id'] for r in keys})
            self.assertEqual(40, len(inputs))
            by_id = {row["id"]: row for row in inputs}
            for key in keys:
                self.assertTrue(key["required"] and key["forbidden"])
                self.assertTrue(all(1 <= i <= len(by_id[key["id"]]["history"]) for i in key["evidence"]))
            self.assertFalse(any("target" in row or "required" in row for row in inputs))
        with self.assertRaises(ValueError):
            sealed("A", "cases", KEYS["A"])

    def test_only_public_questions_reach_the_model_and_answers_cannot_be_swapped(self):
        questions = public_questions()
        self.assertEqual(40, len(questions))
        for cohort, labels in COHORTS.items():
            batch = public_questions(cohort)
            self.assertEqual(len(batch), 40)
            for label in labels:
                for row in cases(label):
                    self.assertEqual(row["kind"] in PUBLIC, row["id"] in batch)
        self.assertFalse(set(questions) & set(public_questions("confirm")))
        with TemporaryDirectory() as d:
            path = Path(d) / "source"
            responses = {k: {"question": digest(q.encode()), "answer": "例"} for k, q in questions.items()}
            report = {"signature": "stub", "prompt": "same", "responses": responses}
            save(path, report)
            self.assertEqual(load(path), report)
            with self.assertRaises(ValueError):
                load(path, "confirm")
            before = source_digest(report)
            responses[next(iter(questions))]["elapsed_ms"] = 1
            self.assertEqual(before, source_digest(report))
            responses[next(iter(questions))]["answer"] = "changed"
            self.assertNotEqual(before, source_digest(report))
            with self.assertRaises(FileExistsError):
                save(path, report)
            responses[next(iter(questions))]["question"] = "mismatch"
            save(path.with_suffix(".bad"), report)
            with self.assertRaises(ValueError):
                load(path.with_suffix(".bad"))

    def test_blind_items_are_unique_complete_and_opaque(self):
        case = {"id": "Z18", "question": "问题", "kind": "style", "history": ["保密"]}
        key = {"required": "内容", "forbidden": "编造", "target": "brief"}
        reply = {"visible": "同一句话", "action": "brief", "evidence": [1], "version": "secret"}
        row = {"final": {"fixed": reply, "other": reply}}
        trial = {"conditions": {"rules": row, "off": row}}
        items = anonymize({"Z": ({}, [(case, key, trial)])})
        ref, = items
        self.assertEqual({"ref", "question", "required", "forbidden", "shown"}, set(items[ref]))
        self.assertEqual(blind(case, key, {**reply, "action": "default"}), items[ref])
        self.assertNotEqual(blind(case, key, {"visible": "不同"})["ref"], ref)
        with TemporaryDirectory() as d:
            path = Path(d) / "ratings.jsonl"
            line = json.dumps({"ref": ref, "pass": True}) + "\n"
            path.write_text(line, encoding="utf8")
            self.assertTrue(read_ratings(path, items)[ref]["pass"])
            for invalid in ("", line * 2, json.dumps({"ref": ref, "pass": False})):
                path.write_text(invalid, encoding="utf8")
                with self.assertRaises(ValueError):
                    read_ratings(path, items)

    def test_numerical_thresholds_require_both_authors_and_every_source(self):
        def table():
            return {"rules": {"eligible": True}, "full": {"eligible": True},
                    "controls": {"restored": 24, "no_history": 24, "no_unrelated": 24,
                                 "masked_has_evidence": 0},
                    "relative_to_rules": {"gained": ["extra"], "lost": []}}
        for labels in COHORTS.values():
            report = {label: {name: table() for name in providers(label)} for label in labels}
            summary = assessment(report)
            self.assertEqual(summary["two_model_sources"], labels != ("E", "F"))
            self.assertTrue(summary["rules_met"] and summary["full_met"])
            last = report[labels[-1]][providers(labels[-1])[-1]]
            last["relative_to_rules"]["gained"] = []
            self.assertFalse(assessment(report)["full_met"])
            self.assertTrue(assessment(report)["rules_met"])
            last["rules"]["eligible"] = False
            self.assertFalse(assessment(report)["rules_met"])
            last["controls"]["masked_has_evidence"] = 1
            self.assertFalse(assessment(report)["controls_ok"])
            del report[labels[0]]
            with self.assertRaises(ValueError):
                assessment(report)

    def test_visible_success_cannot_hide_unverified_sources_writes_or_requests(self):
        case = {"kind": "style", "question": "问题"}
        key = {"evidence": [1], "target": "brief"}
        history = {"requests": [], "proposals": [], "confirmation": None, "input_events": {"7": 1}}
        reply = {"requests": ["问题"], "unchanged": True, "event": "gpt", "action": "brief",
                 "evidence": [7], "origins": ["local_record"]}
        self.assertFalse(execution(case, key, "full", history, reply, "原答"))
        for change, reason in (({"requests": ["另一个问题"]}, "requests"), ({"unchanged": False}, "final_write"),
                               ({"origins": ["decoded_only"]}, "unverified_origin"),
                               ({"evidence": [8]}, "wrong_evidence"), ({"action": "detail"}, "wrong_action")):
            self.assertIn(reason, execution(case, key, "full", history, {**reply, **change}, "原答"))
        self.assertIn("memory_off", execution(case, key, "off", history, reply, "原答"))
