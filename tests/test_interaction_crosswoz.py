"""Selection and scoring controls for the independent dialogue replay."""
import unittest

import torch

from brain.episodic import EpisodeEncoder
from experiments.interaction_crosswoz import extract, stream, evaluate, encoded


def turn(text, role="usr", slot="地址", domain="餐馆"):
    acts = [] if slot is None else [["Request" if role == "usr" else "Inform", domain, slot, ""]]
    return {"role": role, "content": text, "dialog_act": acts}


def item(first, second, *, succeeds=False, last=True, slot="电话"):
    return {"messages": [turn(first), turn("1", "sys", slot="地址" if succeeds else None),
                         turn(second, slot=slot), turn("2", "sys", slot=slot if last else None)]}


class ExternalDialogueTests(unittest.TestCase):
    def test_second_source_uses_only_original_user_words_and_actions_with_the_official_split(self):
        from experiments.interaction_risawoz import adapt, verify_ids
        pairs = item("最初的说法", "第二次请求")["messages"]
        raw = [{"dialogue_id": "id", "goal": "unused", "dialogue": [
            {"user_utterance": a["content"], "user_actions": a["dialog_act"], "system_actions": b["dialog_act"],
             "system_utterance": "never use this", "segmented_user_utterance": "leak"}
            for a, b in zip(pairs[::2], pairs[1::2])]}]
        self.assertEqual(adapt(raw, ["id"]), extract({"id": {"messages": pairs}}))
        for data, keys in ((raw, ["wrong"]), (raw, ["id", "id"]), (raw * 2, ["id"])):
            with self.assertRaises(ValueError):
                adapt(data, keys)
        for a, b in ((["same"], ["same"]), ([], ["id"]), (["id", "id"], ["x"])):
            with self.assertRaises(ValueError):
                verify_ids(a, b)

    def test_replay_supplies_only_later_outcome_and_first_utterance(self):
        archive = {"a": item("给个方向", "打给谁"), "b": item("看一看", "找位置", slot="地址"),
                   "c": item("直接回答", "还有呢", succeeds=True), "d": item("失败", "失败", last=False)}
        cases = extract(archive)
        self.assertEqual(cases["counts"]["adjacent"], 4)
        self.assertEqual(cases["counts"]["repairs"], 2)
        self.assertEqual(cases["counts"]["retained"], 1)
        self.assertEqual(len(cases["events"]), 2)
        self.assertEqual({r.text: r.outcome for r in cases["events"]},
                         {"给个方向": "餐馆/电话", "看一看": "餐馆/地址"})
        self.assertEqual(cases["truth"], {1: "餐馆/地址", 2: "餐馆/地址"})
        self.assertNotIn("打给谁", str(cases["events"]))
        self.assertEqual({r.text: r.outcome for r in cases["responses"]},
                         {"打给谁": "餐馆/电话", "找位置": "餐馆/地址"})

    def test_ambiguous_or_non_adjacent_questions_cannot_supply_positive_observations(self):
        sample = item("一句", "第二句")
        sample["messages"][0]["dialog_act"].append(["Request", "餐馆", "电话", ""])
        wrong = item("一句", "第三句")
        wrong["messages"][1]["role"] = "usr"
        self.assertEqual(extract({"x": sample, "y": wrong})["events"], ())

    def test_training_does_not_depend_on_test_labels_or_prior_hidden_targets(self):
        archive = {str(i): item("同一方向" + str(i), "另一个请求", slot="名称") for i in range(14)}
        data = extract(archive)
        evals = extract({"held": item("同一方向新", "换个问题"), "overlap": item("同一方向0！", "换个问题")})
        vectors = encoded(EpisodeEncoder(), data, evals)
        history = stream(data["events"], vectors)
        self.assertTrue(history.groups)
        self.assertTrue(all(isinstance(t, torch.Tensor) for t in vectors.values()))
        result = evaluate(data, evals, vectors)
        self.assertGreaterEqual(result["overlap"], 1)
        self.assertEqual(result["paired"]["n"], result["anchors"]["n"])
        self.assertEqual(result["paired"]["n"], result["consensus"]["n"])
        self.assertEqual(result["earlier_unresolved"]["n"], 1)
        self.assertEqual(result["rechecked"]["earlier_unresolved"]["n"], 1)
        self.assertEqual(len(result["rechecked"]["shuffled"]), 5)
        for key in ("consensus", "without_pairs"):
            self.assertEqual(result["rechecked"][key]["n"], len(evals["cases"]) - result["overlap"])
        self.assertEqual(result["consensus"]["n"], sum(result["consensus"][k]
                                                      for k in ("correct", "wrong", "abstain")))
        self.assertEqual(result["paired"]["n"], len(evals["cases"]) - result["overlap"])
        self.assertEqual(result["paired"]["correct"], 0)
        self.assertEqual(result["verified"]["valid_outcomes"], 0)
        self.assertEqual(result["verified"]["valid_links"], result["verified"]["pairs"])
        self.assertGreater(result["verified"]["pairs"], 0)
        self.assertEqual(result["paired"], evaluate({**data, "truth": {
            k: "changed" for k in data["truth"]}}, evals, vectors)["paired"])

    def test_broader_check_rescores_unverified_choices_without_reading_test_answers(self):
        from brain.interaction import Trial, assess
        from experiments.interaction_crosswoz import combined
        history = [Trial(i, i, "表达", "old", i - 1 or None) for i in (1, 2, 3)]
        history.append(Trial(4, 4, "另类", "new"))
        observed, empty = assess(history, 5), assess([], 5)
        vectors = {"表达": torch.tensor([1., 0.]), "另类": torch.tensor([0., 1.])}
        matrix = torch.tensor([[.71, .70], [.96, .05]])
        for target in ("old", "new"):
            cases = [("疑问", target), ("明确", target)]
            self.assertEqual(combined(observed, empty, vectors, cases, matrix)["abstain"], 0)
            confirmed = combined(observed, empty, vectors, cases, matrix, recheck=True)
            self.assertEqual(confirmed["abstain"], 1)
            self.assertEqual(confirmed["correct"], int(target == "old"))
