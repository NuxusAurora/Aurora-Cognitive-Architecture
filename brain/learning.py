"""Self-replay from portable weights. No file access, conversation logs or external model."""
from copy import deepcopy

from .associations import emerging_patterns
from .content import MAX_PAGES, MAX_SYMBOLS, PagedMemory
from .content_codec import MAX_EXPANDED, encode, payload
from .content_training import fit_fields
from .encounters import EVENTS, cue_targets
from .personal import PERSONAL_KEYS
from .preferences import DENSE_KEYS, PREFERENCES, QUALIFIERS, SERVICE_KEYS, revise_qualifiers
from .routines import LIVE_KEYS, revise_habits


# Leave headroom below the single-network stress test. Each field also needs its END.
PAGE_PAYLOAD = 8192
COMPACT_AT = 1024


def recover(model):
    """Do not train on partial output, including a failed decode of a nominally empty slot."""
    if model is None:
        return {key: [] for key in PERSONAL_KEYS}
    fields = {}
    for key in model.keys:
        values = model.read(key)
        if values is None:
            raise ValueError("原权重存在无法可靠还原的字段，已停止更新。")
        fields[key] = values
    if model.dense:
        for page in model.pages if isinstance(model, PagedMemory) else [model]:
            events = page.read(EVENTS) if isinstance(model, PagedMemory) else fields[EVENTS]
            if any(page.predict(k)[0] != seq for k, seq in cue_targets(events).items()):
                raise ValueError("记忆线索未能完整恢复，已停止更新。")
    return fields


def blank_model():
    model, report = fit_fields(recover(None), 180, allow_empty=True)
    if not all(report["checks"].values()):
        raise ValueError("空记忆校验失败，已取消撤销。")
    return model.eval()


def _apply(values, edit):
    if edit.forget:
        return [pair for pair in values if edit.value and pair[0] != edit.value]
    if not edit.value.strip():
        raise ValueError("记忆内容不能为空。")
    pair = (edit.value, edit.positive)
    if edit.key[1] == "经历":
        return [*values, pair]
    if edit.key[1] == "习惯":
        return revise_habits(values, *pair)
    if edit.key[1] == "喜欢":
        if any(value == edit.value for value, _ in values):
            return [pair if old[0] == edit.value else old for old in values]
        return [*values, pair]
    return [pair]


def _cost(key, values, dense):
    data = payload(values)
    if len(data) > MAX_EXPANDED:
        return PAGE_PAYLOAD + 1
    count = len(encode(data, dense)) - 1
    if count + 1 > MAX_SYMBOLS:
        return PAGE_PAYLOAD + 1
    if key == EVENTS and dense:
        for target in cue_targets(values).values():
            if len(target) > MAX_SYMBOLS:
                return PAGE_PAYLOAD + 1
            count += len(target)
    return count


def _partition(fields, dense):
    """Split only between values. Measure encoded prefixes, not the original UTF-8 length."""
    pages = [{key: [] for key in fields}]
    total = 0
    for key in sorted(fields, key=lambda k: k[1] != "经历"):
        values = fields[key]
        start = 0
        while start < len(values):
            end = len(values)
            cost = _cost(key, values[start:], dense)
            if total + cost > PAGE_PAYLOAD:
                low, high, cost = start, end, 0
                while high - low > 1:
                    mid = (low + high) // 2
                    size = _cost(key, values[start:mid], dense)
                    if total + size <= PAGE_PAYLOAD:
                        low, cost = mid, size
                    else:
                        high = mid
                end = low
            pages[-1][key] = values[start:end]
            if end == start and not total:
                raise ValueError("单条记忆已超过分段上限，保留原权重。")
            total += cost
            start = end
            if end < len(values):
                if len(pages) >= MAX_PAGES:
                    raise ValueError("已达到分段上限，保留原权重。")
                pages.append({k: [] for k in fields})
                total = 0
    return pages


def _fit_page(fields, previous, steps, forgetting, dense):
    # Reserve the rest of the budget for a fresh fit if the old parameters interfere.
    budget = min(35, steps) if previous is not None else steps
    candidate, report = fit_fields(fields, budget, previous=previous, allow_empty=forgetting, dense=dense)
    rebuilt = not all(report["checks"].values()) and budget < steps
    if rebuilt:
        candidate, report = fit_fields(fields, steps - budget, dense=dense)
    if not all(report["checks"].values()):
        raise ValueError("新权重未通过逐项回忆检查，已保留原记忆。")
    return candidate.eval(), report["steps"] + (budget if rebuilt else 0), rebuilt


def learn(model, edits, *, steps=180, compact=False, service=None, rebuild=False):
    """Recheck all content, train changed pages only and publish them together."""
    original = recover(model)
    if model is not None and (model.keys == SERVICE_KEYS) != (service is not None):
        raise ValueError("学习主体版本不匹配。v0.3 请用 --personalize，旧版请保留原入口。")
    fields = {key: original.get(key, []) for key in (SERVICE_KEYS if service is not None else DENSE_KEYS)}
    if service is not None:
        if service.keys() != set(SERVICE_KEYS) - set(DENSE_KEYS):
            raise ValueError("缺少学习主体字段。")
        fields.update(service)
    for edit in edits:
        if edit.key not in LIVE_KEYS:
            raise ValueError("不支持的个人记忆字段。")
        if edit.key == PREFERENCES:
            fields[QUALIFIERS] = revise_qualifiers(fields[QUALIFIERS], edit)
        fields[edit.key] = _apply(fields[edit.key], edit)
    changed = [key for key in fields if fields[key] != original.get(key, [])]
    if not changed and not (compact and model is not None and not model.dense and any(fields.values())):
        return None, {}
    raw_size = sum(len(payload(values)) for values in fields.values())
    dense = (service is not None or compact or raw_size >= COMPACT_AT or (model is not None and model.dense)
             or bool(fields[QUALIFIERS]) or bool(cue_targets(fields[EVENTS])))
    if not dense:
        del fields[QUALIFIERS]
    chunks = _partition(fields, dense)
    paged = (dense or isinstance(model, PagedMemory) or len(chunks) > 1
             or any(key[1] == "习惯" for key in changed))
    if not paged:
        fields = {key: fields[key] for key in PERSONAL_KEYS}
        chunks = [fields]
    old = list(model.pages) if isinstance(model, PagedMemory) else ([] if model is None else [model])
    forgetting = rebuild or any(edit.forget for edit in edits)
    report = {"fields": changed, "steps": 0, "replayed": sum(bool(v) for v in original.values()),
              "continued": False, "rebuilt": False, "checked": len(fields),
              "pages": len(chunks), "reused": 0, "raw_symbols": raw_size,
              "cues": sum(len(cue_targets(chunk[EVENTS])) for chunk in chunks) if dense else 0,
              "encoded_symbols": sum(_cost(k, v, dense) for chunk in chunks for k, v in chunk.items())}
    trained = []
    for i, chunk in enumerate(chunks):
        previous = old[i] if i < len(old) and old[i].keys == tuple(chunk) and old[i].dense == dense else None
        if previous is not None and len(old) > 1 and recover(previous) == chunk:
            trained.append(deepcopy(previous))
            report["reused"] += 1
            continue
        if forgetting:
            previous = None
        page, count, rebuilt = _fit_page(chunk, previous, steps, forgetting, dense)
        report["steps"] += count
        report["rebuilt"] |= rebuilt
        report["continued"] |= previous is not None and not rebuilt
        trained.append(page)
    candidate = PagedMemory(trained).eval() if paged else trained[0]
    if paged and recover(candidate) != fields:
        raise ValueError("分段回忆与预期不一致，保留原记忆。")
    if dense and EVENTS in changed and not forgetting:
        report["insights"] = emerging_patterns(model, candidate, edits)
    return candidate, report
