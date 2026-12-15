"""Local competition on numerical fast-memory keys, before projection into address codes."""
MIN_ACTIVATION = 0.035
FAST_METHODS = ("hebb", "competitive8")
DEFAULT_FAST_METHOD = "competitive8"


def competitive_activation(similarity, gains):
    """Columns are queries; preserve equal winners and ignore connections below the read threshold."""
    import torch

    live = gains > MIN_ACTIVATION
    positives = similarity.clamp_min(0) * live[:, None]
    if int(live.sum()) <= 8:
        return positives
    ranked = similarity.masked_fill(~live[:, None], -torch.inf).topk(9, dim=0).values
    peak, floor = ranked[0], ranked[-1]
    span = peak - floor
    contrast = (similarity - floor).clamp_min(0) / span.clamp_min(1e-6) * peak.clamp_min(0)
    # A repeated observation can have exactly the same key as many other sources.
    # Keep all tied winners so use frequency and connection gain can distinguish them.
    ties = torch.where(similarity >= peak - 1e-6, positives, 0.0)
    return torch.where(span > 1e-6, contrast * live[:, None], ties)
