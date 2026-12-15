"""Fit tied Qwen vocabulary rows without changing the tokenizer or the generation path."""
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from brain.replay_cues import ALIASES
from .native_controls import CALIBRATION
from .native_matrix import EXPANDED, FIELDS, MATCHED, REDUCED, ROW_RECIPE, embedding_weight
from .token_replay import replay_pools


STEPS = 100
PER_STEP = (17, 4, 7, 8)
RATE = 0.00055
RANK = 200
BOUNDED_RANK = 280
MAX_RMS = 0.008
ANSWER_RMS = 0.005
REDUCED_RMS = 0.0045
CONTEXT_RMS = 0.0035
UNKNOWN_WEIGHT = 0.65
CHAT_MARKERS = ("未知", "<|im_start|>", "<|im_end|>", "assistant")
EXPANDED_FORMS = (EXPANDED, REDUCED)
WITH_FIELDS = (FIELDS, *EXPANDED_FORMS)
MATCHED_FORMS = (MATCHED, *WITH_FIELDS)


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


@torch.no_grad()
def calibrate(model, tokenizer, *, bounded=False):
    """Protect common input tokens and leading directions of ordinary LM output features."""
    ids = [encode(tokenizer, text) for text in CALIBRATION]
    locked = {i for seq in ids for i in seq}
    for punctuation in ("！、!", "!", "、"):
        locked.update(encode(tokenizer, punctuation))
    hidden = []
    for start in range(0, len(ids), 8):
        batch = [torch.tensor(s) for s in ids[start:start+8]]
        x = pad_sequence(batch, batch_first=True, padding_value=tokenizer.pad_token_id).to(model.device)
        # Right padding cannot influence preceding outputs of a causal transformer.
        h = model.base_model(input_ids=x, use_cache=False).last_hidden_state
        hidden.append(h[x != tokenizer.pad_token_id].float().cpu())
    basis = torch.linalg.svd(torch.cat(hidden), full_matrices=False).Vh
    rank = BOUNDED_RANK if bounded else RANK
    return locked, basis[:rank].to(model.device)


def select_rows(tokenizer, groups, locked, *, include_fields=False):
    strings = list(CHAT_MARKERS)
    if include_fields:
        for relation in sorted({g.relation for g in groups}):
            strings.extend((relation, *ALIASES.get(relation, ())))
    # A shared character inside a person's name remains trainable. Otherwise the two
    # members of a close-name pair may have only their common surname left to train.
    names = {i for g in groups for i in encode(tokenizer, g.subject)}
    for group in groups:
        strings.append(group.subject)
        strings.extend(("" if p else "!") + v for v, p in group.answers)
    return sorted(({i for s in strings for i in encode(tokenizer, s)} - locked) | names)


def change_limits(tokenizer, groups, rows, *, by_position=False, reduced=False):
    """Allow larger movements for entity discrimination and chat transitions."""
    keys = {i for group in groups for i in encode(tokenizer, group.subject)}
    keys.update(i for marker in CHAT_MARKERS for i in encode(tokenizer, marker))
    mask = torch.tensor([i in keys for i in rows.tolist()], device=rows.device)
    limits = torch.where(mask, MAX_RMS, REDUCED_RMS if reduced else ANSWER_RMS)
    if by_position:
        # Use the first token of the value itself, even for a negative fact.
        starts = {encode(tokenizer, value)[0] for g in groups for value, _ in g.answers}
        leading = torch.tensor([i in starts for i in rows.tolist()], device=rows.device)
        limits = torch.where(mask | leading, limits, CONTEXT_RMS)
    return limits[:, None]


def replay_batches(tokenizer, groups, number, *, recipe=ROW_RECIPE):
    rng = random.Random(89 + number)
    pools = replay_pools(groups, matched=recipe in MATCHED_FORMS, expanded=recipe in EXPANDED_FORMS)
    if not pools[0]:
        raise ValueError("No eligible token replay")
    batches = [[sample for pool, count in zip(pools, PER_STEP, strict=True)
                if pool for sample in rng.choices(pool, k=count)] for _ in range(STEPS)]
    answers = {q: a for batch in batches for q, a in batch}
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                             add_generation_prompt=True) for q in answers]
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    encoded = {}
    for (question, answer), prompt in zip(answers.items(), ids, strict=True):
        completion = encode(tokenizer, answer) + [tokenizer.eos_token_id]
        encoded[question] = (torch.tensor(prompt + completion[:-1]),
                             torch.tensor([-100] * (len(prompt) - 1) + completion))
    for batch in batches:
        inputs, labels = zip(*(encoded[q] for q, _ in batch))
        x = pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_token_id)
        y = pad_sequence(labels, batch_first=True, padding_value=-100)
        yield x, y, sum(a == "未知" for _, a in batch)


def tied_loss(model, weight, rows, master, mapping, inputs, targets, *, unknown_id=None):
    # A single FP32 master copy of the active rows supplies both sides of the tie.
    # Gather before forward to avoid allocating a full vocabulary-sized Adam state.
    local = mapping[inputs]
    values = master.to(weight.dtype)
    embedded = torch.where((local >= 0).unsqueeze(-1), values[local], weight[inputs])
    h = model.base_model(inputs_embeds=embedded, use_cache=False).last_hidden_state
    selected = targets != -100
    h = h[selected]
    logits = F.linear(h, weight)
    logits[:, rows] = F.linear(h, values)
    if unknown_id is None:
        return F.cross_entropy(logits.float(), targets[selected])
    # The fixed tokenizer represents the entire refusal by one token. Weight both
    # this token and its stop, without penalizing longer answers containing it.
    losses = F.cross_entropy(logits.float(), targets[selected], reduction="none")
    refusal = (targets == unknown_id).any(1) & (selected.sum(1) == 2)
    weights = torch.where(refusal[:, None].expand_as(targets)[selected], UNKNOWN_WEIGHT, 1.0)
    return (losses * weights).sum() / weights.sum()


@torch.no_grad()
def constrain(master, initial, basis, limits=None):
    # Bound the cumulative change since the original model, not just this round's step.
    delta = master - initial
    delta -= delta @ basis.T @ basis
    size = delta.square().mean(1, keepdim=True).sqrt()
    if limits is None:
        scale = MAX_RMS / size.clamp_min(MAX_RMS)
    else:
        scale = limits / torch.maximum(size, limits)
    master.copy_(initial + delta * scale)


def fit_rows(model, tokenizer, groups, number, original, calibration, *, recipe=ROW_RECIPE):
    weight = embedding_weight(model)
    locked, basis = calibration
    fields = recipe in WITH_FIELDS
    bounded = recipe != ROW_RECIPE
    chosen = select_rows(tokenizer, groups, locked, include_fields=fields)
    rows = torch.tensor(chosen, dtype=torch.long, device=model.device)
    if not len(rows):
        raise ValueError("No editable token rows")
    initial = original[rows].float()
    limits = None
    unknown_id = None
    if bounded:
        limits = change_limits(tokenizer, groups, rows, by_position=fields, reduced=recipe == REDUCED)
        unknown_id, = encode(tokenizer, "未知")
    master = weight[rows].float().requires_grad_()
    mapping = torch.full((len(weight),), -1, device=model.device, dtype=torch.long)
    mapping[rows] = torch.arange(len(rows), device=model.device)
    optimizer = torch.optim.Adam([master], lr=RATE)
    losses = []
    examples = refusals = tokens = 0
    batches = replay_batches(tokenizer, groups, number, recipe=recipe)
    for step, (inputs, targets, unknown) in enumerate(batches):
        examples += len(inputs)
        refusals += unknown
        tokens += int((targets != -100).sum())
        optimizer.zero_grad(set_to_none=True)
        loss = tied_loss(model, weight, rows, master, mapping, inputs.to(model.device), targets.to(model.device),
                         unknown_id=unknown_id)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite token replay loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([master], 1., error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = RATE * min(1., .15 + 2.5 * (STEPS - 1 - step) / STEPS)
        optimizer.step()
        constrain(master, initial, basis, limits)
        losses.append(loss.detach())
    with torch.no_grad():
        weight.index_copy_(0, rows, master.to(weight.dtype))
    return rows, {"examples": examples, "unknown_examples": refusals, "answer_tokens": tokens,
                  "steps": len(losses), "batch_loss": [losses[0].item(), losses[-1].item()],
                  "active_rows": len(rows), "protected_rank": len(basis)}
