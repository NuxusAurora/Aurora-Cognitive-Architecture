"""Exact decomposition and reversible column interventions for linear readouts."""
import math


def threshold_margin(value, threshold, activity, weights):
    """Compare a linear score (row 1) to a fixed threshold (row 0)."""
    import torch
    return linear_margin(value.new_tensor([threshold, float(value)]), activity,
                         torch.stack([torch.zeros_like(weights), weights]), value.new_tensor([threshold, 0.]))


def linear_margin(logits, h, output, bias):
    first = int(logits.argmax())
    rest = logits.clone()
    rest[first] = -math.inf
    second = int(rest.argmax())
    bias = bias.tolist()
    units = []
    for i, activation in enumerate(h.tolist()):
        a, b = float(output[first, i]), float(output[second, i])
        units.append({"unit": i, "activation": activation, "first_weight": a, "second_weight": b,
                      "contribution": activation * (a - b)})
    margin = float(logits[first]) - float(logits[second])
    total = math.fsum(u["contribution"] for u in units) + bias[first] - bias[second]
    tolerance = 1e-4 + abs(margin) * 1e-5
    if abs(total - margin) > tolerance:
        raise ValueError("输出分差与逐单元复算不一致。")
    return {"first": first, "second": second, "first_logit": float(logits[first]),
            "second_logit": float(logits[second]), "first_bias": bias[first], "second_bias": bias[second],
            "margin": margin, "reconstructed": total, "error": abs(margin - total),
            "tolerance": tolerance, "neurons": units}


def select_units(focus, units, width):
    if not units:
        units = []
        gain = 0.0
        for row in sorted(focus["neurons"], key=lambda r: -r["contribution"]):
            if row["contribution"] <= 0:
                break
            units.append(row["unit"])
            gain += row["contribution"]
            if gain > focus["margin"]:
                break
    if not units or len(set(units)) != len(units) or min(units) < 0 or max(units) >= width:
        raise ValueError("请选择有效且不重复的神经元。")
    return units


def mask_columns(output, units, measure):
    """The caller owns the private copy. Restore even when measurement fails."""
    before = measure()
    saved = output.clone()
    try:
        output[..., units] = 0
        changed = measure()
    finally:
        output.copy_(saved)
    restored = measure()
    if restored != before:
        raise ValueError("恢复后的分数或答案与原模型不一致。")
    return before, changed, restored
