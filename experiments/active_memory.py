"""Exercise the real offline CLI from independent weight copies. All artifacts are temporary."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from brain.content import PagedMemory
from brain.explanation import explain
from brain.exploration import find_inquiry, question
from brain.live_session import LearningSession
from brain.live_weights import LiveWeights
from brain.neural_trace import mask_columns
from brain.weights import load_weights
from .concept_cold import _GUARD, cold_answers, isolated_fit


_DRIVER = _GUARD + """
sys.path.insert(0, sys.argv.pop(1))
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
for name in ('brain.ledger', 'brain.checkpoints', 'brain.runtime', 'brain.backbone',
             'brain.language', 'transformers', 'codex_qa', 'experiments'):
    sys.modules[name] = None
from main import parser, run
raise SystemExit(run(parser().parse_args()))
"""

WORDS = ("存档", "联机", "语音", "匹配", "分屏")
FIRST = "《海岸》有联机吗？"
CONTROL = "我喜欢什么？"


def _scene(anchor):
    lines = ["我喜欢苹果"]
    for name, bits in zip("甲乙丙丁", ("11110", "11100", "10001", "10000")):
        for digit, sign in (("1", "有"), ("0", "没有")):
            terms = "、".join(w for w, b in zip(WORDS, bits) if b == digit)
            lines.append(f"我观察到《{name}》{sign}{terms}")
    return "。".join(lines + [f"我观察到《海岸》有{anchor}"])


def _learn(path, sentence):
    reply = LearningSession(LiveWeights(path, "训练")).handle(sentence)
    if reply["event"] != "learned":
        raise AssertionError(reply)
    return path.read_bytes()


def _isolated(directory, data):
    directory.mkdir()
    path = directory / "memory.safetensors"
    path.write_bytes(data)
    return path


def _cli(path, *args, lines=()):
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", _DRIVER, root, "--weights", path.name, *args],
                          cwd=path.parent, input="\n".join(lines), capture_output=True, encoding="utf8", timeout=120)
    if proc.returncode:
        raise AssertionError(proc.stderr or proc.stdout)
    if args[0] != "chat":
        return json.loads(proc.stdout)
    start, *turns, end = [json.loads(line) for line in proc.stdout.splitlines()]
    if start["gpt_enabled"] or end["event"] != "end" or len(turns) != len(lines) - 1:
        raise AssertionError("unexpected response stream")
    return start, turns


def _selection(model, *, challenge=False):
    try:
        issue, stop = find_inquiry(model, challenge=challenge)
        return question(issue) if issue else stop
    except ValueError:
        return "unreliable_field"


@torch.inference_mode()
def _ablate(path, units, *, challenge=False, expected="unmeasured"):
    """Reapply exactly the instrumented units to the proposal, separately from fact recall."""
    raw = path.read_bytes()
    probe = explain(path, FIRST, intervene=True, control=CONTROL, units=units)
    focus, cut = probe["focus"], probe["intervention"]
    reconstructed = math.fsum(u["activation"] * (u["first_weight"] - u["second_weight"])
                              for u in focus["neurons"]) + focus["first_bias"] - focus["second_bias"]
    error = abs(reconstructed - focus["margin"])
    if error > focus["tolerance"] or probe["decision"]["stop"] != expected:
        raise AssertionError("invalid baseline or decomposition")
    model = deepcopy(load_weights(path))
    page = model.pages[focus["page"]] if isinstance(model, PagedMemory) else model
    proposals = mask_columns(page.output, cut["units"], lambda: _selection(model, challenge=challenge))
    if proposals[0] != FIRST or raw != path.read_bytes() or cut["before"] != cut["restored"]:
        raise AssertionError("lost baseline")
    measures = [cut[k] for k in ("before", "changed", "restored")]
    return {"encoding": focus["encoding"], "page": focus["page"], "position": focus["position"],
            "top_two": [focus["first"], focus["second"]], "width": len(focus["neurons"]),
            "masked": cut["units"], "error": error, "proposals": proposals,
            "target_margin": [m["target"]["fixed_margin"] for m in measures],
            "target_reason": [m["target"]["answer"]["reason"] for m in measures],
            "control_margin": [m["control"]["fixed_margin"] for m in measures],
            "control_unchanged": measures[0]["control"]["answer"] == measures[1]["control"]["answer"],
            "restored": True}


def _verify_source(path, question_text, *, reply=None, reference=None):
    evidence = explain(path, question_text, verify_input=reply)["sources"]
    fact, = evidence["facts"]
    if fact["origin"] != "local_record" or evidence["history"] != "local_chain":
        raise AssertionError(evidence)
    record = fact["revision"]
    if reply is not None:
        if record["source"] != "本人" or not record["elicited"] or not fact["input_matches"]:
            raise AssertionError(record)
    elif record["source"] != "复查簿" or record["reference_sha256"] != sha256(reference).hexdigest():
        raise AssertionError(record)


def _branch(root, initial, positive):
    """The only human feedback tokens are two signs, no title or attribute names."""
    root.mkdir()
    answer, other, next_feature = ("有", "没有", "匹配") if positive else ("没有", "有", "分屏")
    questions = [FIRST, f"《海岸》有{next_feature}吗？", "《海岸》有语音吗？", "《海岸》有独有项吗？"]
    expected = ["observed", "checked_absent"] if positive else ["checked_absent", "observed"]
    expected.extend(["unmeasured", "unmeasured"])
    live = _isolated(root / "person", initial)
    header, (first, second) = _cli(live, "chat", "--learn", "--active", "--budget", "2", "--source", "本人",
                                    "--offline", "--jsonl", lines=(answer, other, "/退出"))
    prompts = [header["inquiry"], first["inquiry"]]
    if ([x["question"] for x in prompts] != questions[:2] or second.get("inquiry_stop") != "budget"
            or "inquiry" in second or [x["recheck"]["result"]["reason"] for x in (first, second)] != expected[:2]):
        raise AssertionError("live loop did not adapt or persisted an unintended answer")
    for query, sign in zip(questions, (answer, other)):
        _verify_source(live, query, reply=sign)

    auto = _isolated(root / "learner", initial)
    review = _learn(root / "source" / "memory", f"我观察到《海岸》{answer}联机。"
                    f"我观察到《海岸》{other}{next_feature}。我观察到《海岸》有语音、独有项。我的昵称是无关记录")
    source = _isolated(root / "reviewed", review)
    run = _cli(auto, "explore", "--reviewed", source, "--source", "复查簿", "--budget", "2")
    if (run["acquired"] != 2 or source.read_bytes() != review
            or [x["question"] for x in run["steps"]] != questions[:2]
            or [x["recheck"] for x in run["steps"]] != expected[:2]
            or any(x["basis"] != y["basis"] for x, y in zip(run["steps"], prompts))):
        raise AssertionError("reviewed round diverged from identical live observations")
    for query in questions[:2]:
        _verify_source(auto, query, reference=review)
    detached = _isolated(root / "read", auto.read_bytes())
    for path in (_isolated(root / "read-person", live.read_bytes()), detached):
        model = load_weights(path)
        if ([model.answer(q)["reason"] for q in questions] != expected or model.read(("用户", "昵称"))
                or model.answer(CONTROL)["findings"][0]["value"] != "苹果"):
            raise AssertionError("wrong sign, source leak or collateral damage")

    _, turns = _cli(detached, "chat", "--offline", "--jsonl", lines=(*questions, "/退出"))
    evidence = explain(detached, FIRST)["sources"]
    if ([t["result"]["reason"] for t in turns] != expected or evidence["history"] != "unavailable"
            or evidence["facts"][0]["origin"] != "decoded_only"):
        raise AssertionError("single-file migration changed evidence")
    dual = root / "dual" / "details.safetensors"
    train = _isolated(root / "fit", detached.read_bytes())
    fit = isolated_fit(train, dual, evidence=True, corroborate=True, details=True)
    if fit["status"] != "published":
        raise AssertionError(fit)
    if [r["reason"] for r in cold_answers(dual, questions, details=True)] != expected:
        raise AssertionError("detached detail channel failed")
    _cli(auto, "chat", "--learn", "--offline", "--jsonl", lines=("/撤销", "/退出"))
    if auto.read_bytes() != initial:
        raise AssertionError("one undo did not restore the initial weights")
    return {"questions": questions[:2], "feedback": [answer, other], "reasons": expected,
            "observed_reduction_bits": [t["recheck"]["reduction_bits"] for t in (first, second)],
            "first_basis": prompts[0]["basis"], "chat_and_reference_agree": True,
            "origins_verified": True, "detached_history": evidence["history"],
            "dual_agrees": True, "restored": True}


def run(root):
    initial = _learn(root / "train" / "main", _scene("存档"))
    ablated = _learn(root / "train" / "unrelated", _scene("跳跃"))
    baseline = _isolated(root / "baseline", initial)
    no_anchor = _isolated(root / "no-anchor", ablated)
    plan = _cli(baseline, "explore")
    without = _cli(no_anchor, "explore")
    if (without["steps"] or plan["steps"][0]["question"] != FIRST or baseline.read_bytes() != initial
            or no_anchor.read_bytes() != ablated or list(baseline.parent.iterdir()) != [baseline]):
        raise AssertionError("preview mutated memory or ignored the anchor")
    results = {"anchor_removed": without["stop"], "initial_sha256": sha256(initial).hexdigest(),
               "interventions": [_ablate(baseline, units) for units in ([0], None)]}
    for label, sign in (("yes", True), ("no", False)):
        branch = _branch(root / label, initial, sign)
        if branch.pop("first_basis") != plan["steps"][0]["basis"]:
            raise AssertionError("the first question depended on a later answer")
        results[label] = branch
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory)), ensure_ascii=False, allow_nan=False))
