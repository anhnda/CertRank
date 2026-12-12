"""Certificate profile U_k, pairwise bottleneck B, safest-first ranking (C1), subset DP (P2).

E[i, j] = e_ij >= 0  là chi phí khi dùng i (được chọn) thay cho j (thay thế).
C(A, B) = min_σ Σ_{i ∈ A∖B} e_{i σ(i)},  σ: A∖B -> B∖A song ánh.
U(A)   = max_{|B| = |A|} C(A, B)   =>   0 <= Reg(A) <= U(A) cho MỌI set function (telescoping).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


class CertificateComputer:
    """Tính U(A) có cache theo mask. Dùng chung cho mọi ranking trên cùng một (semantic, objective)."""

    def __init__(self, E):
        E = np.asarray(E, dtype=float)
        if E.ndim != 2 or E.shape[0] != E.shape[1]:
            raise ValueError("E must be square")
        if (E < -1e-12).any():
            raise ValueError("exchange costs must be nonnegative (pass [M]_+)")
        self.E = np.maximum(E, 0.0)
        self.n = E.shape[0]
        self._cache: dict[int, float] = {}

    def upper(self, A_mask: int) -> float:
        A_mask = int(A_mask)
        hit = self._cache.get(A_mask)
        if hit is not None:
            return hit
        n, E = self.n, self.E
        A = [i for i in range(n) if (A_mask >> i) & 1]
        out = [i for i in range(n) if not (A_mask >> i) & 1]
        k = len(A)
        rmax = min(k, n - k)
        best = 0.0
        if rmax >= 1:  # đổi 1 phần tử: max_{a∈A, b∉A} e_ab
            best = max(best, float(E[np.ix_(A, out)].max()))
        if rmax >= 2:  # đổi 2 phần tử: assignment 2x2 có dạng đóng
            pa = np.array(list(itertools.combinations(A, 2)))
            pb = np.array(list(itertools.combinations(out, 2)))
            c1 = E[pa[:, 0][:, None], pb[:, 0][None, :]] + E[pa[:, 1][:, None], pb[:, 1][None, :]]
            c2 = E[pa[:, 0][:, None], pb[:, 1][None, :]] + E[pa[:, 1][:, None], pb[:, 0][None, :]]
            best = max(best, float(np.minimum(c1, c2).max()))
        for r in range(3, rmax + 1):  # tổng quát: Hungarian
            for D1 in itertools.combinations(A, r):
                rows = E[list(D1)]
                for D2 in itertools.combinations(out, r):
                    sub = rows[:, list(D2)]
                    ri, ci = linear_sum_assignment(sub)
                    c = float(sub[ri, ci].sum())
                    if c > best:
                        best = c
        self._cache[A_mask] = best
        return best


def bottleneck(E, perm) -> float:
    """B(π) = max_{p<q} e_{π_p π_q}."""
    E = np.asarray(E, dtype=float)
    best = 0.0
    perm = list(perm)
    for p in range(len(perm)):
        for q in range(p + 1, len(perm)):
            best = max(best, float(E[perm[p], perm[q]]))
    return best


def _better(a, b, tol):
    if a[0] < b[0] - tol:
        return True
    if a[0] > b[0] + tol:
        return False
    return a[1] < b[1] - tol


def safest_first(E, tol: float = 1e-12) -> list:
    """C1: lặp chọn argmin_i max_{j ∈ R∖i} e_ij (tie: tổng hàng nhỏ hơn, rồi index nhỏ hơn).

    Tối ưu cho bài toán bottleneck min_π B(π).
    """
    E = np.asarray(E, dtype=float)
    n = E.shape[0]
    remaining = list(range(n))
    order = []
    while remaining:
        best_key, best_i = None, None
        for i in remaining:
            others = [j for j in remaining if j != i]
            if others:
                row = E[i, others]
                key = (float(row.max()), float(row.sum()))
            else:
                key = (0.0, 0.0)
            if best_key is None or _better(key, best_key, tol):
                best_key, best_i = key, i
        order.append(best_i)
        remaining.remove(best_i)
    return order


def optimal_W_dp(cert: CertificateComputer, n: int, tol: float = 1e-12):
    """P2: W* = min_π max_k U(A_k) bằng subset DP  F(S) = max{U(S), min_i F(S∖i)}.

    Cần U(S) cho mọi S (≈ C(2n, n) assignments) -> chỉ dùng với n nhỏ (mặc định n <= 10).
    """
    N = 1 << n
    F = np.empty(N)
    F[0] = 0.0
    for S in range(1, N):
        best = math.inf
        m = S
        while m:
            low = m & -m
            best = min(best, F[S ^ low])
            m ^= low
        F[S] = max(cert.upper(S), best)
    S, rev = N - 1, []
    while S:
        bi, bv = None, math.inf
        m = S
        while m:
            low = m & -m
            val = F[S ^ low]
            if val < bv - tol:
                bv, bi = val, low
            m ^= low
        rev.append(bi.bit_length() - 1)
        S ^= bi
    return float(F[N - 1]), rev[::-1]
