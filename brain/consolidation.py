"""Translate current trusted facts into replay, then evaluate before atomic promotion."""
from collections import defaultdict
import json

from .cortex import BINDING_RECIPES, RECIPES, Readout, ReplayGroup, fit, passes_gate
from .content_training import fit_content
from .domain import current_support
from .episodic import EpisodeEncoder
from .personal import personal_claim
from .persistence import ConcurrentUpdate


def replay_groups(events, previous_ids, limit=None, *, addresses=False):
    if addresses:
        # Independently verify provenance and the original observation before replay.
        events = [e for e in events if e.trusted and personal_claim(e.text) == e.claim]
    protected = {(e.claim.subject, e.claim.relation) for e in events
                 if e.claim and e.id in previous_ids}
    slots = current_support(events, separate_experiences=addresses)
    grouped = defaultdict(list)
    for support in slots.values():
        event = support[-1]
        key = (event.claim.subject, event.claim.relation)
        if max(e.importance for e in support) >= 0.45 or key in protected:
            grouped[key].extend(support)
    fresh = sorted((k for k in grouped if k not in protected),
                   key=lambda k: (-max(e.importance for e in grouped[k]), k))
    chosen = protected | set(fresh if limit is None else fresh[:limit])
    groups = []
    for (subject, relation), facts in sorted(grouped.items()):
        if (subject, relation) in chosen:
            answers = defaultdict(list)
            for event in facts:
                label = (event.id, True) if addresses else (event.claim.value, event.claim.positive)
                answers[label].append(event.id)
            groups.append(ReplayGroup(subject, relation, dict(answers)))
    return groups


def training_lineage(groups):
    lineage = defaultdict(list)
    for group in groups:
        for label, event_ids in group.answers.items():
            lineage[json.dumps(label, ensure_ascii=False)] += event_ids
    return dict(lineage)


def binding_lineage(groups):
    return {json.dumps((g.subject, g.relation, *label), ensure_ascii=False): ids
            for g in groups for label, ids in g.answers.items()}


def changed_value_groups(previous, recipe, groups):
    if previous.recipe != recipe or not previous.slot_lineage:
        return None
    if ({g.subject for g in groups} != set(previous.head.subjects)
            or {g.relation for g in groups} != set(previous.head.relations)):
        return None
    prior = defaultdict(dict)
    for token, ids in previous.slot_lineage.items():
        subject, relation, value, polarity = json.loads(token)
        prior[subject, relation][value, polarity] = sorted(ids)
    present = {(g.subject, g.relation) for g in groups}
    if not set(prior) <= present:
        return None
    return [g for g in groups if prior[g.subject, g.relation] !=
            {label: sorted(ids) for label, ids in g.answers.items()}] or None


def consolidate(encoder, ledger, store, *, steps=180, limit=None, recipe=None, update_mode=None):
    addresses = isinstance(encoder, EpisodeEncoder)
    if addresses and (recipe not in (None, "content", "linear") or update_mode not in (None, "full")):
        raise ValueError("纯记忆模式只支持内容或旧版编号的全量重放。")
    if limit is not None and limit <= 0:
        raise ValueError("Replay group limit must be positive")
    previous = store.load()
    if recipe is None:
        recipe = "content" if addresses else previous.recipe
    if recipe not in RECIPES and not (addresses and recipe == "content"):
        raise ValueError(f"Unknown replay recipe {recipe!r}")
    if update_mode is None:
        update_mode = previous.update_mode if recipe == previous.recipe else "full"
    if update_mode not in {"full", "local"} or (update_mode == "local" and recipe not in BINDING_RECIPES):
        raise ValueError("Local value updates require a binding readout")
    with ledger.transaction():
        watermark = ledger.watermark()
        events = ledger.history()
        groups = replay_groups(events, previous.source_ids, limit, addresses=addresses)
    ids = {i for g in groups for i in g.ids}
    if not groups or (ids == previous.source_ids and recipe == previous.recipe and update_mode == previous.update_mode):
        return {"status": "unchanged", "active": previous.version}
    slots, lineage = binding_lineage(groups), training_lineage(groups)
    if (recipe == previous.recipe and update_mode == previous.update_mode and previous.slot_lineage
            and slots.keys() == previous.slot_lineage.keys()):
        with ledger.transaction():
            if ledger.watermark() != watermark:
                raise ConcurrentUpdate("Observations changed before evidence publication; retry consolidation")
            version = store.publish_evidence(previous, lineage, slots)
        return {"status": "evidence_updated", "active": version, "material_version": previous.material_version}
    if recipe == "content":
        # Address groups govern selection/provenance only. Labels for the MLP are bytes.
        candidate, metrics = fit_content(events, ids, steps)
    else:
        local = changed_value_groups(previous, recipe, groups) if update_mode == "local" else None
        base = Readout([], encoder.dim) if previous.recipe == "content" else previous.head
        candidate, metrics = fit(encoder, base, groups, previous.source_ids, steps, recipe=recipe,
                                 changed_groups=local)
    metrics["requested_update"] = update_mode
    with ledger.transaction():
        if ledger.watermark() != watermark:
            raise ConcurrentUpdate("Observations changed during training; retry consolidation")
        version = store.publish(previous, candidate, lineage, metrics, slot_lineage=slots)
        accepted = passes_gate(metrics)
    return {"status": "promoted" if accepted else "rejected", "candidate": version,
            "active": version if accepted else previous.version, "metrics": metrics}
