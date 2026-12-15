"""Replay two independent histories. No personal files, language model or network needed."""
from pathlib import Path
import shutil
import tempfile

import torch

from brain.discovery_session import DiscoverySession
from brain.episodic import EpisodeEncoder
from brain.meaning_session import MeaningSession
from brain.service_store import ServiceStore
from .interaction_material import CHOICES, REPORT


ATTEMPTS = ("翻翻手账", "翻翻手账看看书签", "看看书签")
NOVEL = "再看看书签"
UPDATE = "我们只测了重启，网络还没测。"
START = 1780315200


def _subject(root, followups):
    source = root / "train" / "memory"
    path = root / "eval" / "memory"
    now = START

    def visit(file=path, *, enabled=True):
        store = ServiceStore(file, "offline-demo", read_only=not enabled)
        cls = DiscoverySession if enabled else MeaningSession
        client = cls(store, EpisodeEncoder(), clock=lambda: now)
        client.start()
        return client

    def say(client, text, event):
        answer = client.handle(text)
        if not answer or answer["event"] != event:
            raise AssertionError((text, event, answer))
        return answer

    say(visit(source), REPORT, "learned")
    outcomes = []
    for day, (first, second) in enumerate(zip(ATTEMPTS, followups)):
        now = START + day * 86400 + 10
        client = visit(source)
        say(client, first, "uncertain")
        now += 5
        result = say(client, second, "progress")
        outcomes.append(result["interaction"]["matched"])
        client.handle("/退出")
    now += 86400
    original = source.read_bytes()
    path.parent.mkdir(parents=True)
    shutil.copyfile(source, path)
    initial = say(visit(enabled=False), NOVEL, "uncertain")
    client = visit()
    before = client.store.view()
    first = say(client, NOVEL, "proposal")
    why = say(client, "/依据", "explanation")["message"].splitlines()[0]
    display = say(client, "/采用", "progress")["message"]
    repeat = say(visit(), NOVEL, "proposal")
    client.store.verify(before)
    say(client, "/忘表达 " + ATTEMPTS[1], "forgotten")
    forgotten = say(visit(), NOVEL, "uncertain")
    say(client, "/撤销", "undone")
    restored = say(client, NOVEL, "proposal")
    if say(client, "确认", "progress")["message"].splitlines()[-1] != display:
        raise AssertionError("confirmation changed the proposed action")
    direct = [say(visit(), NOVEL, "progress")["message"] for _ in range(3)]
    say(client, UPDATE, "learned")
    changed = say(visit(), NOVEL, "progress")["message"]
    say(client, "/撤销", "undone")
    undone = say(visit(), NOVEL, "progress")["message"]
    return {"attempts": ATTEMPTS, "followups": followups, "novel": NOVEL,
            "initial": initial["event"], "outcomes": outcomes, "demonstrations": len(before.profile.select("meaning")),
            "first": first["event"], "display": display, "repeat": repeat["event"], "why": why,
            "direct": direct, "new_report": changed, "undone": undone, "forgotten": forgotten["event"],
            "restored": restored["event"], "source_unchanged": original == source.read_bytes()}


def replay(root):
    return [_subject(root / str(i), followups)
            for i, followups in enumerate((CHOICES["next"], CHOICES["status"]))]


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        results = replay(Path(directory))
    print("离线演示使用两个临时主体和模拟日期，结束后清除。")
    print("两人都先说「" + REPORT + "」")
    for n, text in enumerate(ATTEMPTS):
        a, b = (r["followups"][n] for r in results)
        print(f"第 {n+1} 天，听到「{text}」后没有给出建议。甲改问「{a}」  乙改问「{b}」")
    print(f"第 4 天，两人第一次说「{NOVEL}」。关闭改口学习时都没听懂。")
    for label, row in zip(("甲", "乙"), results):
        print(f"\n{label}  {row['why']}")
        print("仅采用一次后，" + row["display"] + "再问仍需确认。")
        print("遗忘第二天的说法后，建议消失。撤销遗忘后，建议恢复。")
        print(f"本人确认后，新开 {len(row['direct'])} 次会话都直接回答「{row['direct'][0]}」")
        print(f"更新为「{UPDATE}」后，回答「{row['new_report']}」")
        print(f"撤销更新后，回答「{row['undone']}」")


if __name__ == "__main__":
    main()
