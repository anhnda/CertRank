"""Baseline rankings. Mỗi ranker trả về list feature, quan trọng nhất trước.

Với sufficiency, prefix k là tập GIỮ; với necessity, prefix k là tập XÓA.
"""
from __future__ import annotations

import torch

from .setfn import (DTYPE, all_masks, banzhaf, bits_matrix, full_mask, minimal_sets,
                    popcount_table, shapley)


def rank_by_score(score) -> list:
    s = [float(x) for x in score]
    return sorted(range(len(s)), key=lambda i: (-s[i], i))


def greedy_forward(Lobj: torch.Tensor, n: int, tol: float = 1e-12, tiebreak: torch.Tensor | None = None) -> list:
    """Forward selection: mỗi bước thêm t làm Lobj(A+t) nhỏ nhất.

    Tie (|Δ| <= tol): nếu có `tiebreak` thì chọn t làm tiebreak(A+t) nhỏ nhất, sau đó index nhỏ.
    Cần thiết cho supremum semantics: R có plateau (mọi S ⊆ argmin g có R(S) = R(∅)).
    """
    A, order = 0, []
    for _ in range(n):
        best_t, best_val, best_tb = None, None, None
        for t in range(n):
            if (A >> t) & 1:
                continue
            S = A | (1 << t)
            val = float(Lobj[S])
            tb = float(tiebreak[S]) if tiebreak is not None else 0.0
            if best_val is None or val < best_val - tol:
                best_t, best_val, best_tb = t, val, tb
            elif abs(val - best_val) <= tol and tiebreak is not None and tb < best_tb - tol:
                best_t, best_val, best_tb = t, val, tb
        order.append(best_t)
        A |= 1 << best_t
    return order


def shapley_scores(v, n):
    return shapley(v, n)


def banzhaf_scores(v, n):
    return banzhaf(v, n)


def occlusion_scores(L, n):
    """Individual necessity ν_i = L(N∖i) (fixed-context occlusion)."""
    full = full_mask(n)
    return [float(L[full ^ (1 << i)]) for i in range(n)]


def single_scores(L, n):
    """Leave-one-in: v({i}) = L(∅) - L({i})."""
    return [float(L[0] - L[1 << i]) for i in range(n)]


def lime_scores(g: torch.Tensor, n: int, kernel_width: float = 0.25, ridge: float = 1e-8):
    """LIME (kernel của lime_image) nhưng tính CHÍNH XÁC trên toàn bộ 2^n mask, không sampling.

    distance = cosine distance tới mask toàn 1;  weight = sqrt(exp(-d^2 / width^2)).
    Weighted least squares với ridge rất nhỏ (không phạt intercept).
    """
    X = bits_matrix(n)
    k = popcount_table(n).to(DTYPE)
    d = 1.0 - torch.sqrt(k / n)
    w = torch.sqrt(torch.exp(-(d ** 2) / kernel_width ** 2))
    X1 = torch.cat([torch.ones(X.shape[0], 1, dtype=DTYPE), X], dim=1)
    A = X1.T @ (w[:, None] * X1)
    rhs = X1.T @ (w * g.to(DTYPE))
    reg = torch.eye(n + 1, dtype=DTYPE) * ridge * float(A.diagonal().mean())
    reg[0, 0] = 0.0
    beta = torch.linalg.solve(A + reg, rhs)
    return beta[1:]


def explanation_scores(sat: torch.Tensor, n: int):
    """Score_i = Σ_{S minimal thỏa, i ∈ S} 1/|S|. Trả về (scores, số tập minimal)."""
    mins = minimal_sets(sat, n)
    idx = all_masks(n)[mins]
    if idx.numel() == 0:
        return torch.zeros(n, dtype=DTYPE), 0
    X = bits_matrix(n)[idx]
    size = popcount_table(n)[idx].clamp(min=1).to(DTYPE)
    return (X / size[:, None]).sum(0), int(idx.numel())


def axp_scores(L, n, eps):
    """AXp (abductive): S subset-minimal với L(S) <= ε."""
    return explanation_scores(L <= eps, n)


def cxp_scores(L, n, eps):
    """CXp (contrastive): D subset-minimal với L(N∖D) > ε."""
    full = full_mask(n)
    idx = all_masks(n)
    return explanation_scores(L[idx ^ full] > eps, n)


def random_rank(n: int, seed: int) -> list:
    gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    return torch.randperm(n, generator=gen).tolist()
