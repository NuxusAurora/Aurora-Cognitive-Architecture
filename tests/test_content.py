"""Content must survive the loss of every training artifact except numeric parameters."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save

from brain.consolidation import consolidate
from brain.content import ContentNetwork, MAX_SYMBOLS
from brain.content_training import fit_content
from brain.dialogue import chat_weights
from brain.episodic import EpisodeEncoder
from brain.persistence import ConcurrentUpdate
from brain.personal import PERSONAL_KEYS
from brain.runtime import ask, open_brain, parameter_answer
from brain.weights import export_weights, load_weights
from experiments.concept_cold import _GUARD
from main import parser, run


def cli(*args):
    with redirect_stdout(StringIO()) as output:
        code = run(parser().parse_args(list(map(str, args))))
    if code:
        raise AssertionError(output.getvalue())
    return json.loads(output.getvalue())


def cold_chat(path, questions, *, learn=False):
    # Only questions go to this interpreter. No expected answers, ID maps or state paths.
    # Use the same no-shell Windows version probe as the concept cold reader.
    code = _GUARD + """
sys.path.insert(0, sys.argv.pop(1))
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
for name in ('brain.ledger', 'brain.persistence', 'brain.checkpoints', 'brain.consolidation',
             'brain.runtime', 'brain.backbone', 'brain.language',
             'transformers', 'codex_qa'):
    sys.modules[name] = None
if '--learn' not in sys.argv:
    sys.modules['brain.content_training'] = None
    sys.modules['brain.live_weights'] = None
from main import parser, run
raise SystemExit(run(parser().parse_args()))
"""
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run([sys.executable, "-I", "-B", "-c", code, root, "--weights", path.name,
                              "chat", "--offline", "--jsonl", *(["--learn"] if learn else [])], cwd=path.parent,
                             input="\n".join(questions) + "\n/退出\n", encoding="utf-8",
                             capture_output=True, timeout=60)
    if process.returncode:
        raise AssertionError(process.stderr)
    return [json.loads(line) for line in process.stdout.splitlines()]


class ContentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.encoder = EpisodeEncoder()

    def test_cold_restart_only_four_tensors_no_data_no_network(self):
        path = self.root / "portable" / "memory.safetensors"
        token = "Ω" + secrets.token_hex(12) + "🍀"
        with tempfile.TemporaryDirectory() as training:
            args = ("--memory-only", "--state", training)
            for text in ("我喜欢星际争霸。", f"我的代号是{token}。", "我们一起调试了记忆系统。"):
                cli(*args, "remember", text, "--source", "private-lab-session")
            self.assertEqual(cli(*args, "consolidate")["status"], "promoted")
            self.assertEqual(cli(*args, "export-weights", path)["checkpoint"], 1)
        self.assertFalse(Path(training).exists())
        self.assertEqual(list(path.parent.iterdir()), [path])
        raw = path.read_bytes()
        for value in ("星际争霸", token, "调试", "private-lab-session"):
            self.assertNotIn(value.encode(), raw)
        with safe_open(path, framework="pt") as file:
            self.assertIsNone(file.metadata())
            self.assertEqual({k: tuple(file.get_tensor(k).shape) for k in file.keys()},
                             {"hidden": (192, 256), "output": (259, 192), "offset": (192,), "bias": (259,)})
            self.assertTrue(all(file.get_tensor(k).dtype == torch.float32 for k in file.keys()))
        rows = cold_chat(path, ["我喜欢什么？", "我的代号是什么？", "我们上次做了什么？",
                                "我的生日是什么？", "意大利的首都是哪里？", "/GPT 1+2", "我喜欢五子棋。"])
        self.assertTrue(rows[0]["weights_only"])
        self.assertFalse(rows[0]["gpt_enabled"])
        self.assertEqual([r["result"]["findings"][0]["value"] for r in rows[1:4]],
                         ["星际争霸", token, "我们一起调试了记忆系统"])
        self.assertTrue(all(r["result"]["kind"] == "unknown" for r in rows[4:6]))
        self.assertEqual([r["event"] for r in rows[6:]], ["help", "help", "end"])
        self.assertEqual(load_weights(path).answer("我喜欢什么游戏？")["kind"], "unknown")
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_same_ids_different_games_and_output_ablation(self):
        models = []
        for game in ("星际争霸", "围棋"):
            with tempfile.TemporaryDirectory() as d, open_brain(d, self.encoder) as (fast, store):
                fast.remember(f"我喜欢{game}。", source="test")
                fast.remember("我们一起去了书店。", source="test")
                self.assertEqual(consolidate(self.encoder, fast.ledger, store)["status"], "promoted")
                self.assertEqual(store.load().source_ids, {1, 2})
                self.assertNotIn(game, json.dumps(store.versions(), ensure_ascii=False))
                models.append(store.load().head)
        self.assertFalse(torch.equal(models[0].output, models[1].output))
        self.assertEqual([m.read(("用户", "喜欢")) for m in models], [[("星际争霸", True)], [("围棋", True)]])
        for model in models:
            with torch.no_grad():
                model.output.zero_()
                model.bias.zero_()
            self.assertEqual(model.answer("我喜欢什么游戏？")["kind"], "unknown")
        self.assertEqual(ContentNetwork().answer("我喜欢什么游戏？")["kind"], "unknown")

    def test_four_rounds_of_random_content_across_all_supported_fields(self):
        actors = {"用户": "我", "ACA": "你", "我们": "我们"}
        prompts = {}
        for key in PERSONAL_KEYS:
            who, field = actors[key[0]], key[1]
            if field == "经历":
                prompts[key] = (f"{who}昨天参加了", f"{who}做过什么？")
            elif field == "喜欢":
                prompts[key] = (f"{who}喜欢", f"{who}喜欢什么？")
            else:
                prompts[key] = (f"{who}的{field}是", f"{who}的{field}是什么？")
        learned = {}
        snapshots = []
        with tempfile.TemporaryDirectory() as d:
            for size in (4, 12, 24, len(PERSONAL_KEYS)):
                with open_brain(d, self.encoder) as (fast, store):
                    for key in PERSONAL_KEYS[len(learned):size]:
                        nonce = f"桦{secrets.token_hex(7)}🌱"
                        text = prompts[key][0] + nonce
                        fast.remember(text, source="synthetic")
                        learned[key] = text if key[1] == "经历" else nonce
                    result = consolidate(self.encoder, fast.ledger, store)
                    self.assertEqual(result["status"], "promoted", result)
                    path = self.root / f"{size}.safetensors"
                    export_weights(store.load().head, path)
                    snapshots.append((path, learned.copy()))
        for path, expected in snapshots:
            model = load_weights(path)
            for key, (_, question) in prompts.items():
                values = [f["value"] for f in model.answer(question)["findings"]]
                self.assertEqual(values, [expected[key]] if key in expected else [], (path, key))

    def test_replay_retains_current_facts_negation_and_chronology(self):
        path = self.root / "snapshot.safetensors"
        with open_brain(self.root, self.encoder) as (fast, store):
            for i, text in enumerate(("我喜欢围棋。", "我喜欢围棋。", "我喜欢星际争霸。",
                                      "我的昵称是甲。", "我们一起去了书店。"), 1):
                fast.remember(text, source="a", occurred=i)
            consolidate(self.encoder, fast.ledger, store)
            for i, text in enumerate(("我不喜欢围棋。", "我的昵称是乙。", "我们一起去了书店。",
                                      "我们一起完成了任务。"), 6):
                fast.remember(text, source="b", occurred=i)
            fast.remember("我们一起去了公园。", source="late", occurred=1)
            fast.remember("我的昵称是丙。", source="late", occurred=2)
            fast.remember("我的昵称是丁。", source="weak", confidence=0.2)
            result = consolidate(self.encoder, fast.ledger, store)
            self.assertEqual(result["status"], "promoted")
            self.assertEqual(consolidate(self.encoder, fast.ledger, store)["status"], "unchanged")
            export_weights(store.load().head, path)
            store.rollback(1)
            self.assertEqual(parameter_answer(self.encoder, store, "我的昵称是什么？")["findings"][0]["value"], "甲")
            self.assertEqual(ask(self.encoder, fast, store, "我的昵称是什么？")["findings"][0]["value"], "乙")
            store.rollback(2)
        model = load_weights(path)
        self.assertEqual(model.read(("用户", "昵称")), [("乙", True)])
        self.assertEqual(set(model.read(("用户", "喜欢"))), {("星际争霸", True), ("围棋", False)})
        self.assertFalse(model.answer("我还喜欢围棋吗？")["findings"][0]["positive"])
        self.assertEqual(model.answer("我还喜欢麻将吗？")["kind"], "unknown")
        self.assertEqual([f["value"] for f in model.answer("我们做过什么？")["findings"]],
                         ["我们一起去了公园", "我们一起去了书店", "我们一起去了书店", "我们一起完成了任务"])
        self.assertEqual(model.answer("我们上次做了什么？")["findings"][0]["value"], "我们一起完成了任务")
        self.assertEqual(model.answer("你喜欢什么？")["kind"], "unknown")

    def test_legacy_upgrade_and_failed_candidate_leave_recoverable_versions(self):
        with open_brain(self.root, self.encoder) as (fast, store):
            fast.remember("我喜欢折纸。", source="lab")

            def train(**kw):
                return consolidate(self.encoder, fast.ledger, store, **kw)

            self.assertEqual(train(recipe="linear")["active"], 1)
            with self.assertRaises(ValueError):
                export_weights(store.load().head, self.root / "legacy")
            self.assertEqual(train()["active"], 2)
            self.assertEqual(store.load().recipe, "content")
            fast.remember("我喜欢画画。", source="lab")
            failed = train(steps=1)
            self.assertEqual((failed["status"], failed["active"]), ("rejected", 2))
            with self.assertRaises(ValueError):
                store.rollback(failed["candidate"])
            self.assertEqual(store.load().head.read(("用户", "喜欢")), [("折纸", True)])
            store.rollback(1)
            self.assertEqual(store.load().recipe, "linear")
            store.rollback(2)
            self.assertEqual(train()["status"], "promoted")
            fast.remember("我的计划是" + "a" * MAX_SYMBOLS, source="lab")
            with self.assertRaises(ValueError):
                train()
            self.assertEqual(store.load().version, 4)

    def test_during_training_a_concurrent_write_invalidates_the_candidate(self):
        with open_brain(self.root, self.encoder) as (fast, store):
            fast.remember("我喜欢折纸。", source="lab")

            def write(*args):
                fast.remember("我不喜欢折纸。", source="lab")
                return fit_content(*args)

            with patch("brain.consolidation.fit_content", side_effect=write), self.assertRaises(ConcurrentUpdate):
                consolidate(self.encoder, fast.ledger, store)
            self.assertEqual(store.versions(), [])
            consolidate(self.encoder, fast.ledger, store)
            self.assertEqual(store.load().head.read(("用户", "喜欢")), [("折纸", False)])

    def test_online_general_answers_never_write_back_or_send_a_private_query(self):
        path = self.root / "weights.safetensors"
        with open_brain(self.root, self.encoder) as (fast, store):
            fast.remember("我的朋友是青原。", source="lab")
            consolidate(self.encoder, fast.ledger, store)
            export_weights(store.load().head, path)
        model = load_weights(path)
        gpt = Mock(return_value="我喜欢蓝色。")
        lines = "我的朋友是谁？\n青原最近怎么样？\n/问 意大利的首都是哪里？\n6*7\n我喜欢什么？\n/退出\n"
        output = StringIO()
        chat_weights(model, StringIO(lines), output, gpt=gpt)
        gpt.assert_called_once_with("6*7")
        self.assertIn("已学　青原", output.getvalue())
        self.assertNotIn("来源", output.getvalue())
        self.assertEqual(model.answer("我喜欢什么？")["kind"], "unknown")
        self.assertEqual(cli("--weights", path, "ask", "我的朋友是谁？")["findings"][0]["value"], "青原")
        with self.assertRaises(ValueError):
            cli("--weights", path, "remember", "我喜欢蓝色。", "--source", "demo")

    def test_export_never_overwrites_and_invalid_files_are_rejected(self):
        path = self.root / "saved.safetensors"
        path.write_bytes(b"mine")
        model = ContentNetwork()
        with self.assertRaises(FileExistsError):
            export_weights(model, path)
        self.assertEqual(path.read_bytes(), b"mine")
        self.assertEqual(list(self.root.iterdir()), [path])
        state = model.state_dict()
        for data in (b"bad", save(state, metadata={"value": "hidden text"}),
                     save({**state, "extra": torch.zeros(3)}), save({**state, "bias": torch.zeros(1)}),
                     save({**state, "bias": torch.full_like(state["bias"], float("nan"))})):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                load_weights(path)
