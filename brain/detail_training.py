"""Bind each reported attribute to its own object, independently of grouping."""
import torch
from torch.nn import functional as F

from .concept_symbols import END, HIDDEN_SIZES, LIMIT, letter_inputs
from .dual_weights import MAX_RECALL_ERROR, DetailHead, DualMemory, name_kernel


def _alphabet(values, offset):
    symbols = [*"\0".join(values).encode(), END]
    if len(symbols) > LIMIT:
        raise ValueError("细节名称或属性的拼写长度超出上限。")
    return letter_inputs(offset, len(symbols)), torch.tensor(symbols)


def _targets(profiles, checks):
    names = sorted(profiles.keys() | checks.keys())
    terms = sorted(set().union(*profiles.values(), *checks.values()))
    if not names or not terms:
        raise ValueError("请先记录至少一项对象属性。")
    rows = []
    for name in names:
        positive, negative = profiles.get(name, set()), checks.get(name, set())
        if positive & negative:
            raise ValueError(f"《{name}》同一功能既有肯定记录又被明确否定，请先核对原记忆。")
        if len(positive) > 64:
            raise ValueError("每个对象最多 64 项肯定属性。")
        rows.append([int(f in positive) - int(f in negative) for f in terms])
    return names, terms, torch.tensor(rows, dtype=torch.float32)


@torch.inference_mode()
def verify_details(model, profiles, checks):
    names, terms, expected = _targets(profiles, checks)
    actual = model.detail.read()
    if actual is None or actual.names != names or actual.terms != terms:
        raise ValueError("未能完整恢复细节词表，已取消导出。")
    error = float((actual.scores - expected).abs().max())
    if error > MAX_RECALL_ERROR or actual.profiles(1) != profiles or actual.profiles(-1) != checks:
        raise ValueError("细节核对失败，已取消导出。")
    return error


def fit_details(general, profiles, checks, steps):
    if steps < 1:
        raise ValueError("训练步数必须为正。")
    names, terms, signed = _targets(profiles, checks)
    titles, left = _alphabet(names, 0)
    attributes, right = _alphabet(terms, LIMIT)
    positions, labels = torch.cat([titles, attributes]), torch.cat([left, right])
    width = next((w for w in HIDDEN_SIZES if len(labels) <= 16 * w), HIDDEN_SIZES[-1])
    detail = DetailHead(len(names), len(terms), width)
    # Solve K W^T = Y for a distributed linear readout, with no label supervision.
    # Zero is a third target (unmeasured), never an explicit negative.
    with torch.no_grad():
        solution = torch.linalg.solve(name_kernel(names).double(), signed.double())
        detail.binding.copy_(solution.T)
    optimizer = torch.optim.Adam([detail.hidden, detail.offset, detail.letters, detail.bias], lr=.012)
    for step in range(1, steps + 1):
        logits = detail.spell(positions)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 5 == 0 and float(logits.detach().softmax(1).gather(1, labels[:, None]).min()) >= .98:
            break
    model = DualMemory(general, detail.half().float()).eval()
    error = verify_details(model, profiles, checks)
    return model, {"format": model.format, "detail_steps": step, "detail_works": len(names),
                   "detail_features": len(terms), "observed": int((signed > 0).sum()),
                   "checked": int((signed < 0).sum()), "unmeasured": int((signed == 0).sum()),
                   "singletons": int(((signed > 0).sum(0) == 1).sum()),
                   "max_detail_error": error, "general_available": general is not None,
                   "parameters": sum(p.numel() for p in model.parameters())}
