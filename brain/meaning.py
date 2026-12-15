"""Learn a local inner product and action readout from paired expressions and demonstrations."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


MIN_SCORE = .35
MIN_MARGIN = .18


def _matrix(rows, width):
    if (rows.ndim != 2 or rows.shape[1] != width or not rows.is_floating_point()
            or not torch.isfinite(rows).all()):
        raise ValueError("表达向量的宽度或数值无效。")
    return rows.detach().to(device="cpu", dtype=torch.float64)


def _differences(pairs, width):
    if not width or pairs.ndim != 3 or pairs.shape[1:] != (2, width):
        raise ValueError("同义关系需要两条相同宽度的向量。")
    left, right = _matrix(pairs.flatten(0, 1), width).view(-1, 2, width).unbind(1)
    return 3 * (left - right)


def _inverse(rows):
    gram = rows @ rows.T
    gram.diagonal().add_(0.2)
    return torch.cholesky_inverse(torch.linalg.cholesky(gram))


@dataclass(frozen=True)
class PairMetric:
    """Inner product induced by the pair penalty, independent of all action labels.

    R = 3(A-B). By Woodbury, M = (I + RᵀR/0.2)⁻¹ = I - RᵀHR.
    Fitting the joint action objective is kernel ridge with kernel X M Xᵀ.
    Only the comparison view normalizes this inner product to a cosine.
    """

    rows: torch.Tensor
    inverse: torch.Tensor

    def _project(self, vectors):
        x = _matrix(vectors, self.rows.shape[1])
        factors = (x @ self.rows.T) @ self.inverse
        projected = x - factors @ self.rows
        norm2 = (x * projected).sum(1)
        if (norm2 <= 0).any() or not torch.isfinite(norm2).all():
            raise ValueError("表达缺少可比较的方向。")
        return x, projected, norm2, factors

    def similarity(self, left, right):
        _, xm, xx, _ = self._project(left)
        y, _, yy, _ = self._project(right)
        return ((xm @ y.T) / xx.sqrt()[:, None] / yy.sqrt()).clamp(-1, 1)

    def without_each(self, pair):
        """Exact cosine after separately omitting each training pair, including re-normalization."""
        (x, _), (_, ym), (xx, yy), factors = self._project(pair)
        a, b = factors / self.inverse.diagonal().sqrt()
        return ((x @ ym + a * b) / (xx + a.square()).sqrt() / (yy + b.square()).sqrt()).clamp(-1, 1)


def fit_metric(pairs):
    rows = _differences(pairs, pairs.shape[-1] if pairs.ndim else 0)
    return PairMetric(rows, _inverse(rows))


@dataclass(frozen=True)
class AssociationHead:
    """One hidden activation per observation, in demonstration then pair order."""

    rows: torch.Tensor
    output: torch.Tensor
    bias: torch.Tensor
    inverse: torch.Tensor

    def activity(self, queries):
        return _matrix(queries, self.rows.shape[1]) @ self.rows.T

    def scores(self, queries):
        return F.linear(self.activity(queries), self.output, self.bias)

    def deletion_effects(self, query, first, second):
        """Change in a fixed margin if each observation is omitted and the head refit.

        For H = (XXᵀ + λI)⁻¹, deleting i subtracts H[:,i] / H[i,i]
        times dual row i from the full solution (block matrix inverse).
        """
        h, = self.activity(query)
        return (h @ self.inverse / self.inverse.diagonal()) * (self.output[first] - self.output[second])

    def held_out_scores(self, actions):
        """For each demonstration, predict it without any labels of its own class.

        The block deletion identity gives the same result as refitting once
        per class. Unlabelled pair penalties are retained in every refit.
        """
        held_out = F.one_hot(actions, self.output.shape[0]).to(self.output)
        for action in actions.unique():
            index, = torch.where(actions == action)
            block = self.inverse[index[:, None], index]
            held_out[index] -= torch.linalg.solve(block, self.output[:, index].T)
        return held_out


def fit_associations(features, actions, classes, pairs=None):
    """Minimize ||XW-Y||² + 9 ||(A-B)W||² + 0.2 ||W||².

    A pair has a zero target for the *difference*, never a synthetic action.
    Solve in observation space so a new association can change previously
    learned connections without a feature-width square matrix or an optimizer.
    """
    if (features.ndim != 2 or not features.shape[1] or type(classes) is not int or classes < 2
            or actions.shape != (len(features),) or actions.dtype != torch.long
            or ((actions < 0) | (actions >= classes)).any()):
        raise ValueError("需要有效的表达示范和行为编号。")
    width = features.shape[1]
    rows = _matrix(features, width)
    targets = F.one_hot(actions.cpu(), classes).double()
    if pairs is not None:
        rows = torch.cat((rows, _differences(pairs, width)))
        targets = F.pad(targets, (0, 0, 0, len(pairs)))
    inverse = _inverse(rows)
    weights = inverse @ targets
    if not torch.isfinite(weights).all():
        raise ValueError("未得到有效的行为权重。")
    return AssociationHead(rows, weights.T.contiguous(), rows.new_zeros(classes), inverse)
