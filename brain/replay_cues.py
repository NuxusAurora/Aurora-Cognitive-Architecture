"""Counterfactual cue/target pairs created only from the current replay vocabulary."""
from dataclasses import dataclass
from itertools import product

from .domain import training_cues


@dataclass(frozen=True)
class Cue:
    text: str
    subject: str | None
    relation: str | None
    answers: frozenset


# Small input lexicon shared across people. All values and bindings come from experience.
ALIASES = {
    "喜欢": ("偏爱的游戏", "平时爱玩哪款", "游戏喜好", "最中意的作品"),
    "代号": ("呼号", "行动编号", "联络称谓", "行动时的别名"),
    "驻地": ("驻扎地点", "驻守位置", "工作地点", "常驻的地方"),
    "类别": ("所属类型", "归类", "种类", "游戏分类"),
}


def variants(subject, relation):
    cues = list(training_cues(subject, relation))
    aliases = ALIASES.get(relation, (relation,))
    for alias in aliases:
        cues.extend((f"查询{subject}的{alias}。", f"谈到{alias}，{subject}对应什么？"))
    return list(dict.fromkeys(cues))


def unfamiliar_subjects(subjects):
    names = {"陌生来访者", "远途访客"}
    for i, name in enumerate(subjects):
        glyph = "棠砾翊淮穹绫锴渚"[i % 8]
        names.update((name[:-1] + "隅", name[:-1] + glyph, glyph + name[1:], name + glyph, glyph + name))
        if len(name) > 2:
            names.add(name[:-1])
            names.add(name[:1] + glyph + name[2:])
    return sorted(names - set(subjects))


def enriched_cues(groups):
    targets = {(g.subject, g.relation): frozenset(g.answers) for g in groups}
    subjects = sorted({s for s, _ in targets})
    relations = sorted({r for _, r in targets})
    samples = []
    # Unobserved crossed pairs teach that recognizing both keys does not establish a fact.
    for subject, relation in product(subjects, relations):
        for text in variants(subject, relation):
            samples.append(Cue(text, subject, relation, targets.get((subject, relation), frozenset())))
    unknown_relations = {"未登记编号", "出生年份", "本月配额", "座位颜色"} - set(relations)
    for idx, (subject, relation) in enumerate(product(unfamiliar_subjects(subjects), relations)):
        cues = variants(subject, relation)
        for text in (cues[0], cues[1], cues[2 + idx % (len(cues) - 2)]):
            samples.append(Cue(text, None, relation, frozenset()))
    for subject, relation in product(subjects, sorted(unknown_relations)):
        for text in variants(subject, relation):
            samples.append(Cue(text, subject, None, frozenset()))
    # Keep gold router targets valid if a custom relation is later registered.
    for relation, pattern in (("语言", "{}日常说哪种语言？"), ("出生年份", "{}是哪年出生的？"),
                              ("乐器", "{}平常演奏哪件乐器？"), ("老师", "谁教过{}？"),
                              ("同学", "{}和谁同过班？"), ("亲属", "哪一位跟{}有亲属关系？"),
                              ("出发时间", "{}何时出发？"), ("座位", "谁坐在{}的旁边？")):
        if relation not in relations:
            for subject in subjects:
                samples.append(Cue(pattern.format(subject), subject, None, frozenset()))
    return samples
