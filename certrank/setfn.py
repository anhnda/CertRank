"""Set-function utilities on full 2**n tables (bitmask indexing).

Quy ước dùng xuyên suốt package
-------------------------------
* feature i  <->  bit i ;  coalition S  <->  integer mask  sum(1 << i for i in S)
* một *table* là tensor 1-D độ dài 2**n với  t[S] = giá trị tại coalition S
* mọi phân tích chạy trên CPU, float64 (n <= 14 -> 16384 entries)

Ký hiệu khớp với báo cáo
------------------------
* g(S)  = G(1_S)                       insertion oracle trên mask nhị phân
* b     = g(N)
* R(S)  = b - min_{T ⊇ S} g(T)          downward residual, supremum semantics (BẢN NHỊ PHÂN)
* s(S)  = b - g(S)                      signed insertion loss
* h(S)  = R(S) - s(S) >= 0
* "loss table" L tổng quát (R hoặc s, hoặc bản deletion); game v = L(∅) - L
* M[i, j] = max_{T ⊆ N∖{i,j}} [L(T+i) - L(T+j)]      (= b_ij trong báo cáo)
* E = [M]_+ ;  E[i, j] = e_ij = chi phí (excess loss) khi dùng i thay cho j
* a_ij = M[j, i]
* i ▷_{η,κ} j  <=>  M[i, j] <= η  và  M[j, i] > κ
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

DTYPE = torch.float64


# ----------------------------------------------------------------------------- masks
def full_mask(n: int) -> int:
    return (1 << n) - 1


def mask_of(items) -> int:
    m = 0
    for i in items:
        m |= 1 << int(i)
    return m


def items_of(mask: int, n: int) -> list:
    mask = int(mask)
    return [i for i in range(n) if (mask >> i) & 1]


@lru_cache(maxsize=None)
def all_masks(n: int) -> torch.Tensor:
    return torch.arange(1 << n, dtype=torch.long)


@lru_cache(maxsize=None)
def popcount_table(n: int) -> torch.Tensor:
    pc = torch.zeros(1, dtype=torch.long)
    for _ in range(n):
        pc = torch.cat([pc, pc + 1])
    return pc


@lru_cache(maxsize=None)
def masks_without(n: int, bits: tuple) -> torch.Tensor:
    """Mọi mask không chứa bit nào trong `bits` (tức là T ⊆ N ∖ bits)."""
    idx = all_masks(n)
    keep = torch.ones(1 << n, dtype=torch.bool)
    for b in bits:
        keep &= ((idx >> int(b)) & 1) == 0
    return idx[keep]


@lru_cache(maxsize=None)
def masks_with(n: int, bit: int) -> torch.Tensor:
    idx = all_masks(n)
    return idx[((idx >> int(bit)) & 1) == 1]


@lru_cache(maxsize=None)
def bits_matrix(n: int) -> torch.Tensor:
    """(2**n, n) float64; hàng S là vector chỉ thị 1_S."""
    idx = all_masks(n)
    return ((idx[:, None] >> torch.arange(n)) & 1).to(DTYPE)


# --------------------------------------------------------------- zeta-type transforms
def _zeta(t: torch.Tensor, n: int, op, direction: str) -> torch.Tensor:
    if t.shape[-1] != (1 << n):
        raise ValueError(f"table length {t.shape[-1]} != 2**{n}")
    m = t.clone().contiguous()
    for i in range(n):
        v = m.view(*m.shape[:-1], -1, 2, 1 << i)  # axis -2 = bit i
        if direction == "superset":
            v[..., 0, :] = op(v[..., 0, :], v[..., 1, :])
        else:
            v[..., 1, :] = op(v[..., 1, :], v[..., 0, :])
    return m


def superset_min(t: torch.Tensor, n: int) -> torch.Tensor:
    """out[S] = min_{T ⊇ S} t[T]   — O(n 2^n)."""
    return _zeta(t, n, torch.minimum, "superset")


def subset_max(t: torch.Tensor, n: int) -> torch.Tensor:
    """out[S] = max_{T ⊆ S} t[T]."""
    return _zeta(t, n, torch.maximum, "subset")


def subset_or(t: torch.Tensor, n: int) -> torch.Tensor:
    """out[S] = OR_{T ⊆ S} t[T]."""
    return _zeta(t.bool(), n, torch.logical_or, "subset")


# ------------------------------------------------------------------------- semantics
@dataclass
class Semantics:
    n: int
    g: torch.Tensor  # G(1_S)
    b: float         # G(1_N)
    R: torch.Tensor  # supremum residual (binary)
    s: torch.Tensor  # insertion loss b - g
    h: torch.Tensor  # R - s >= 0

    def loss(self, sem: str) -> torch.Tensor:
        if sem == "sup":
            return self.R
        if sem == "ins":
            return self.s
        raise ValueError(sem)


def semantics_from_g(g, n: int) -> Semantics:
    g = torch.as_tensor(g).to(DTYPE).flatten()
    if g.numel() != (1 << n):
        raise ValueError(f"g has {g.numel()} entries, expected 2**{n}")
    b = float(g[-1])
    m = superset_min(g, n)
    return Semantics(n=n, g=g, b=b, R=b - m, s=b - g, h=g - m)


def loss_from_game(v: torch.Tensor) -> torch.Tensor:
    """Toy games được cho dưới dạng retention game v; loss L(S) = v(N) - v(S), L(N) = 0."""
    v = v.to(DTYPE)
    return v[-1] - v


def game_from_loss(L: torch.Tensor) -> torch.Tensor:
    return L[0] - L


# ------------------------------------------------------------------- semivalues/gains
def marginal_gains(v: torch.Tensor, n: int):
    """List theo i của (gains_i, sizes_i), gains_i = v(T+i) - v(T) với T ⊆ N∖i."""
    pc = popcount_table(n)
    out = []
    for i in range(n):
        T = masks_without(n, (i,))
        out.append((v[T | (1 << i)] - v[T], pc[T]))
    return out


def shapley(v: torch.Tensor, n: int) -> torch.Tensor:
    w_by_size = torch.tensor([1.0 / (n * math.comb(n - 1, s)) for s in range(n)], dtype=DTYPE)
    phi = torch.zeros(n, dtype=DTYPE)
    for i, (gain, size) in enumerate(marginal_gains(v, n)):
        phi[i] = (w_by_size[size] * gain).sum()
    return phi


def banzhaf(v: torch.Tensor, n: int) -> torch.Tensor:
    phi = torch.zeros(n, dtype=DTYPE)
    for i, (gain, _) in enumerate(marginal_gains(v, n)):
        phi[i] = gain.mean()
    return phi


# ---------------------------------------------------------------- exchange / relation
def exchange_matrix(L: torch.Tensor, n: int) -> torch.Tensor:
    """M[i, j] = max_{T ⊆ N∖{i,j}} [L(T+i) - L(T+j)]  (signed; = b_ij). Đường chéo = 0."""
    M = torch.zeros((n, n), dtype=DTYPE)
    for i in range(n):
        for j in range(i + 1, n):
            T = masks_without(n, (i, j))
            diff = L[T | (1 << i)] - L[T | (1 << j)]
            M[i, j] = diff.max()
            M[j, i] = (-diff).max()
    return M


def strict_relation(M: torch.Tensor, eta: float, kappa: float) -> torch.Tensor:
    """S[i, j] = (i ▷_{η,κ} j) = (b_ij <= η) & (a_ij > κ),  b_ij = M[i,j], a_ij = M[j,i]."""
    S = (M <= eta) & (M.T > kappa)
    d = torch.arange(M.shape[0])
    S[d, d] = False
    return S


def is_acyclic(adj) -> bool:
    A = np.asarray(adj, dtype=bool)
    n = A.shape[0]
    indeg = A.sum(0).astype(int)
    stack = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    while stack:
        u = stack.pop()
        seen += 1
        for w in np.nonzero(A[u])[0]:
            indeg[w] -= 1
            if indeg[w] == 0:
                stack.append(int(w))
    return seen == n


def complete_order(adj):
    """Nếu relation complete (mỗi cặp đúng một chiều) và transitive thì trả về thứ tự, ngược lại None."""
    A = np.asarray(adj, dtype=bool)
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] == A[j, i]:
                return None
    order = sorted(range(n), key=lambda i: (-int(A[i].sum()), i))
    for p in range(n):
        for q in range(p + 1, n):
            if not A[order[p], order[q]]:
                return None
    return order


def count_order_violations(adj, perm) -> int:
    """Số cặp i ▷ j mà ranking đặt j trước i."""
    A = np.asarray(adj, dtype=bool)
    pos = {f: p for p, f in enumerate(perm)}
    ii, jj = np.nonzero(A)
    return int(sum(1 for i, j in zip(ii, jj) if pos[int(i)] > pos[int(j)]))


# --------------------------------------------------------------------- optimisation
def best_by_size(L: torch.Tensor, n: int, minimize: bool = True, tol: float = 1e-9) -> dict:
    """Theo từng k: giá trị tối ưu, một argopt, số tập tối ưu (trong tol), giá trị tốt nhì."""
    pc = popcount_table(n)
    sign = 1.0 if minimize else -1.0
    opt, arg, nopt, second = [], [], [], []
    for k in range(n + 1):
        idx = (pc == k).nonzero(as_tuple=True)[0]
        vals = sign * L[idx]
        j = int(torch.argmin(vals))
        best = float(vals[j])
        opt.append(sign * best)
        arg.append(int(idx[j]))
        nopt.append(int((vals <= best + tol).sum()))
        rest = vals[vals > best + tol]
        second.append(sign * float(rest.min()) if rest.numel() else float("nan"))
    return dict(opt=torch.tensor(opt, dtype=DTYPE), arg=arg, nopt=nopt, second=second)


# ----------------------------------------------------------------------- diagnostics
def second_differences(v: torch.Tensor, n: int, tol: float = 1e-9):
    """λ_obs = max_{S,i,j} [v(S+i+j) - v(S+i) - v(S+j) + v(S)]_+  và tỉ lệ bộ ba vi phạm (> tol).

    Với bảng nhị phân đầy đủ, λ_obs = 0  <=>  v submodular. (Đối chiếu với định nghĩa λ trong notes.)
    """
    lam, pos, tot = 0.0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            T = masks_without(n, (i, j))
            bi, bj = 1 << i, 1 << j
            dd = v[T | bi | bj] - v[T | bi] - v[T | bj] + v[T]
            lam = max(lam, float(dd.max()))
            pos += int((dd > tol).sum())
            tot += int(dd.numel())
    return max(lam, 0.0), (pos / tot if tot else 0.0)


def monotonicity_violations(g: torch.Tensor, n: int, tol: float = 1e-9):
    """Tỉ lệ cặp (S, i∉S) có g(S+i) < g(S) - tol, và mức sụt lớn nhất."""
    worst, viol, tot = 0.0, 0, 0
    for i in range(n):
        T = masks_without(n, (i,))
        drop = g[T] - g[T | (1 << i)]
        worst = max(worst, float(drop.max()))
        viol += int((drop > tol).sum())
        tot += int(drop.numel())
    return (viol / tot if tot else 0.0), max(worst, 0.0)


def minimal_sets(sat: torch.Tensor, n: int) -> torch.Tensor:
    """Bool table: S thỏa và không có tập con thực sự nào thỏa (subset-minimal, không cần monotone)."""
    sat = sat.bool()
    any_sub = subset_or(sat, n)
    proper = torch.zeros_like(sat)
    for i in range(n):
        S = masks_with(n, i)
        proper[S] = proper[S] | any_sub[S ^ (1 << i)]
    return sat & ~proper


def redundancy_degree(L: torch.Tensor, n: int, A: int, eps: float) -> int:
    """r_ε(A) = min{|D| : D ⊆ N∖A, L(N∖D) >= L(A) - ε}."""
    idx = all_masks(n)
    full = full_mask(n)
    pc = popcount_table(n)
    A = int(A)
    ok = ((idx & A) == 0) & (L[idx ^ full] >= float(L[A]) - eps)
    return int(pc[ok].min())


def deletion_witness_Rm(R: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """C26: R_m(S) = max_{D ⊆ N∖S, |D|<=m} R(N∖D)  (<= R(S) vì R antitone).

    Chỉ cần các residual R(N∖D), |D| <= m; trên mask nhị phân, R(N∖D) cần g tại {N∖D' : D' ⊆ D},
    nên tổng chi phí là Σ_{r<=m} C(n, r) point queries cho MỌI S cùng lúc.
    """
    idx = all_masks(n)
    full = full_mask(n)
    pc = popcount_table(n)
    w = torch.full_like(R, float("-inf"))
    small = pc <= m
    w[small] = R[idx[small] ^ full]
    best_over_D = subset_max(w, n)        # best_over_D[X] = max_{D ⊆ X, |D|<=m} R(N∖D)
    return best_over_D[idx ^ full]        # đánh giá tại X = N∖S


def deletion_witness_lower(R: torch.Tensor, s: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """C28: lower[S] = max{ R_m(S), [s(S)]_+ }."""
    return torch.maximum(deletion_witness_Rm(R, n, m), s.clamp(min=0.0))
