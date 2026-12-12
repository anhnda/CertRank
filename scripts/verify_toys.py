#!/usr/bin/env python
"""Bước 0: kiểm chứng ĐỘC LẬP các construction số trong báo cáo.

Không cần model, không cần GPU:   python scripts/verify_toys.py
Mỗi claim in [PASS]/[FAIL]; exit code 1 nếu có FAIL.

Phủ: D2, D2-S, D2(c), D3 (gains, d, (min,max), relation, optimum, Shapley/Banzhaf, ma trận e,
C1, profile U, B*/W*), G1 (D3×3/2 và synergy game), G2-A/G2-B, ví dụ semantics §5.4,
họ P/Q (công thức f, e_ji = 1/2, C10 exact).
KHÔNG phủ: Q8′ (báo cáo không đủ chi tiết để dựng lại), D2(c) stratified (đang [MỞ]).
"""
from __future__ import annotations

import itertools
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from certrank.certificates import CertificateComputer, bottleneck, safest_first
from certrank.rankers import greedy_forward
from certrank.setfn import (DTYPE, banzhaf, best_by_size, complete_order, exchange_matrix,
                            full_mask, game_from_loss, items_of, loss_from_game, mask_of,
                            masks_without, monotonicity_violations, popcount_table,
                            second_differences, semantics_from_g, shapley, strict_relation)

TOL = 1e-9


# ============================================================================ helpers
class Report:
    def __init__(self):
        self.passed = 0
        self.failed = []

    def section(self, title):
        print(f"\n=== {title} ===")

    def check(self, name, cond, detail=""):
        ok = bool(cond)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))
        if ok:
            self.passed += 1
        else:
            self.failed.append(name)


def game(names, table):
    """Bảng v từ dict {"": .., "i": .., "ij": .., "N": ..}; mỗi ký tự là một feature."""
    n = len(names)
    v = torch.full((1 << n,), float("nan"), dtype=DTYPE)
    for key, val in table.items():
        m = full_mask(n) if key == "N" else mask_of(names.index(ch) for ch in key)
        v[m] = float(val)
    missing = ["".join(names[i] for i in items_of(m, n)) or "∅"
               for m in range(1 << n) if math.isnan(float(v[m]))]
    if missing:
        raise ValueError(f"thiếu giá trị cho: {missing}")
    return v


def game_from_fn(names, fn):
    n = len(names)
    v = torch.empty(1 << n, dtype=DTYPE)
    for m in range(1 << n):
        z = {names[i]: float((m >> i) & 1) for i in range(n)}
        v[m] = fn(z)
    return v


def gains_by_size(v, n, i):
    pc = popcount_table(n)
    T = masks_without(n, (i,))
    gains = (v[T | (1 << i)] - v[T]).tolist()
    out = {}
    for t, gv in zip(T.tolist(), gains):
        out.setdefault(int(pc[t]), []).append(round(gv, 9))
    return {s: sorted(vals) for s, vals in sorted(out.items())}


def uniform_dist(v, n, i):
    return sorted(x for vals in gains_by_size(v, n, i).values() for x in vals)


def stratified_dist(v, n, i):
    """Size-stratified (permutation-chain): mỗi tầng s có mass 1/n, chia đều trong tầng."""
    dist = {}
    for s, vals in gains_by_size(v, n, i).items():
        w = Fraction(1, n * math.comb(n - 1, s))
        for x in vals:
            dist[x] = dist.get(x, Fraction(0)) + w
    return dist


def d_named(v, names, x, y, Ts):
    """d_xy(T) = v(T+x) - v(T+y) theo danh sách T (chuỗi ký tự)."""
    ix, iy = names.index(x), names.index(y)
    out = []
    for T in Ts:
        mT = mask_of(names.index(ch) for ch in T)
        out.append(round(float(v[mT | (1 << ix)] - v[mT | (1 << iy)]), 9))
    return out


def d_all(v, n, x, y):
    T = masks_without(n, tuple(sorted((x, y))))
    return v[T | (1 << x)] - v[T | (1 << y)]


def permute_game(v, n, perm):
    """w(S) = v({perm[p] : p ∈ S})."""
    w = torch.empty_like(v)
    for m in range(1 << n):
        w[m] = v[mask_of(perm[p] for p in items_of(m, n))]
    return w


def regrets(L, n, perm):
    best = best_by_size(L, n, tol=TOL)
    out, A = [], 0
    for k in range(n + 1):
        if k:
            A |= 1 << perm[k - 1]
        out.append(round(float(L[A] - best["opt"][k]), 9))
    return out


def U_profile(E, n, perm, cert=None):
    """(U_1, ..., U_n)."""
    cert = cert or CertificateComputer(E)
    out, A = [], 0
    for k in range(1, n + 1):
        A |= 1 << perm[k - 1]
        out.append(round(cert.upper(A), 9))
    return out


def semivalue_frac(v, n, kind):
    vals = [Fraction(int(round(float(x)))) for x in v]
    phi = []
    for i in range(n):
        tot = Fraction(0)
        for m in range(1 << n):
            if (m >> i) & 1:
                continue
            s = bin(m).count("1")
            if kind == "shapley":
                w = Fraction(math.factorial(s) * math.factorial(n - s - 1), math.factorial(n))
            else:
                w = Fraction(1, 2 ** (n - 1))
            tot += w * (vals[m | (1 << i)] - vals[m])
        phi.append(tot)
    return phi


# ============================================================================== D2
def check_D2(rep):
    rep.section("D2 (n=3): G = max(z_i, 2 z_j max(z_i, z_c))")
    names, n = "ijc", 3
    i, j, c = 0, 1, 2
    v = game(names, {"": 0, "i": 1, "j": 0, "c": 0, "ij": 2, "ic": 1, "jc": 2, "N": 2})
    vf = game_from_fn(names, lambda z: max(z["i"], 2 * z["j"] * max(z["i"], z["c"])))
    rep.check("bảng v khớp biểu thức G trên các đỉnh nhị phân", torch.allclose(v, vf))
    rep.check("uniform gain distributions của i, j bằng nhau",
              uniform_dist(v, n, i) == uniform_dist(v, n, j), f"{uniform_dist(v, n, i)}")
    rep.check("stratified gain distributions của i, j bằng nhau",
              stratified_dist(v, n, i) == stratified_dist(v, n, j))
    w = permute_game(v, n, [j, i, c])
    same = all(uniform_dist(v, n, t) == uniform_dist(w, n, t)
               and stratified_dist(v, n, t) == stratified_dist(w, n, t) for t in range(n))
    rep.check("model mirror (i<->j) là game khác nhưng cùng labelled distributions",
              same and not torch.allclose(v, w))
    L = loss_from_game(v)
    best = best_by_size(L, n, tol=TOL)
    rep.check("budget 1: optimum duy nhất là {i}", best["nopt"][1] == 1 and best["arg"][1] == mask_of([i]))
    d = d_all(v, n, i, j)
    rep.check("a_ij = b_ij = 1 (▷ im lặng)",
              abs(float(d.max()) - 1) < TOL and abs(float((-d).max()) - 1) < TOL)
    phi, bz = shapley(v, n), banzhaf(v, n)
    gam_i, gam_j = max(uniform_dist(v, n, i)), max(uniform_dist(v, n, j))
    rep.check("Shapley, Banzhaf, γ đều tie giữa i và j",
              abs(float(phi[i] - phi[j])) < TOL and abs(float(bz[i] - bz[j])) < TOL and gam_i == gam_j)


# ============================================================================ D2-S
def check_D2S(rep):
    rep.section("D2-S (n=4): size-conditioned distributions không đủ")
    names, n = "ijab", 4
    v = game(names, {"": 0, "i": 1, "j": 1, "a": 1, "b": 0, "ij": 2, "ia": 3, "ib": 1, "ja": 2, "jb": 2,
                     "ab": 1, "ija": 3, "ijb": 2, "iab": 3, "jab": 3, "N": 4})
    gi, gj = gains_by_size(v, n, 0), gains_by_size(v, n, 1)
    rep.check("size-conditioned gain distributions của i, j bằng nhau", gi == gj, f"{gi}")
    best = best_by_size(loss_from_game(v), n, tol=TOL)
    rep.check("budget 2: optimum duy nhất {i,a}", best["nopt"][2] == 1 and best["arg"][2] == mask_of([0, 2]))


# ============================================================================ D2(c)
def check_D2c(rep):
    rep.section("D2(c) (n=4, uniform, đạt dấu bằng N′)")
    names, n = "ijab", 4
    I, J, A, B = 0, 1, 2, 3
    v = game(names, {"": 0, "i": 0, "j": 1, "a": 1, "b": 0, "ij": 2, "ia": 4, "ib": 0, "ja": 1, "jb": 1,
                     "ab": 2, "ija": 4, "ijb": 2, "iab": 4, "jab": 5, "N": 7})
    ui, uj = uniform_dist(v, n, I), uniform_dist(v, n, J)
    rep.check("uniform gains i = j = {0,0,1,1,2,2,3,3}", ui == uj == [0, 0, 1, 1, 2, 2, 3, 3], f"i={ui}, j={uj}")
    d = d_named(v, names, "i", "j", ["", "a", "b", "ab"])
    rep.check("d_ij trên (∅,a,b,ab) = (-1,+3,-1,-1)", d == [-1, 3, -1, -1], f"{d}")
    L = loss_from_game(v)
    M = exchange_matrix(L, n)
    for kappa in (1.0, 2.0, 2.999):
        rep.check(f"i ▷_(1,{kappa}) j", bool(strict_relation(M, 1.0, kappa)[I, J]))
    rep.check("KHÔNG có i ▷_(1,3) j (κ ∈ [1,3) là đúng biên)", not bool(strict_relation(M, 1.0, 3.0)[I, J]))
    rep.check("N′ đạt dấu bằng: a_ij = (2^(n-2)-1)·η = 3 với η = 1", abs(float(M[J, I]) - 3) < TOL)
    order = complete_order(strict_relation(M, 1.0, 1.0))
    rep.check("tại (1,1) relation complete: a ▷ i ▷ j ▷ b", order == [A, I, J, B], f"order={order}")
    best = best_by_size(L, n, tol=TOL)
    rep.check("budget 2: optimum duy nhất {i,a}", best["nopt"][2] == 1 and best["arg"][2] == mask_of([I, A]))
    perm = safest_first(M.clamp(min=0).numpy())
    rep.check("certification ranking (C1): prefix 2 = {i,a}, regret 0",
              set(perm[:2]) == {I, A} and regrets(L, n, perm)[2] == 0, f"perm={perm}")


# ============================================================================== D3
D3_TABLE = {"": 0, "i": 0, "j": 0, "a": 6, "b": 0, "c": 0, "ij": 8, "ia": 16, "ib": 8, "ic": 6,
            "ja": 12, "jb": 10, "jc": 8, "ab": 9, "ac": 6, "bc": 6,
            "ija": 18, "ijb": 14, "ijc": 16, "iab": 16, "iac": 16, "ibc": 8, "jab": 16, "jac": 14,
            "jbc": 10, "abc": 10, "ijab": 20, "ijac": 22, "ijbc": 16, "iabc": 16, "jabc": 16, "N": 22}


def check_D3(rep):
    rep.section("D3 (n=5)")
    names, n = "ijabc", 5
    I, J, A, B, C = range(5)
    v = game(names, D3_TABLE)
    exp_layers = {0: [0], 1: [6, 8, 8, 10], 2: [2, 4, 6, 7, 8, 10], 3: [4, 6, 6, 8], 4: [6]}
    gi, gj = gains_by_size(v, n, I), gains_by_size(v, n, J)
    rep.check("gains theo tầng của i = của j = danh sách trong báo cáo", gi == gj == exp_layers, f"i={gi}")
    d = d_named(v, names, "i", "j", ["", "a", "b", "c", "ab", "ac", "bc", "abc"])
    rep.check("d_ij = (0,+4,-2,-2,0,+2,-2,0)", d == [0, 4, -2, -2, 0, 2, -2, 0], f"{d}")
    pairs = {("a", "i"): (-2, 6), ("a", "j"): (-2, 8), ("a", "b"): (0, 8), ("a", "c"): (2, 10),
             ("i", "j"): (-2, 4), ("i", "b"): (-2, 7), ("i", "c"): (0, 10), ("j", "b"): (0, 8),
             ("j", "c"): (0, 6), ("b", "c"): (-2, 3)}
    bad = []
    for (x, y), expv in pairs.items():
        dd = d_all(v, n, names.index(x), names.index(y))
        got = (round(float(dd.min()), 9), round(float(dd.max()), 9))
        if got != expv:
            bad.append(f"{x}{y}: {got} ≠ {expv}")
    rep.check("(min d, max d) cho 10 cặp", not bad, "; ".join(bad))

    L = loss_from_game(v)
    M = exchange_matrix(L, n)
    E = M.clamp(min=0).numpy()
    rep.check("i ▷_(2,2) j", bool(strict_relation(M, 2.0, 2.0)[I, J]))
    order = complete_order(strict_relation(M, 2.0, 2.0))
    rep.check("tại (2,2) relation complete, thứ tự a>i>j>b>c", order == [A, I, J, B, C], f"{order}")
    best = best_by_size(L, n, tol=TOL)
    second_v = 22 - best["second"][2]
    rep.check("budget 2: optimum duy nhất ia = 16, cặp tốt nhì = 12",
              best["nopt"][2] == 1 and best["arg"][2] == mask_of([I, A]) and abs(second_v - 12) < TOL,
              f"second={second_v}")

    sh = semivalue_frac(v, n, "shapley")
    exp_sh = [Fraction(157, 30), Fraction(157, 30), Fraction(439, 60), Fraction(43, 20), Fraction(31, 15)]
    rep.check("Shapley = (157/30, 157/30, 439/60, 43/20, 31/15) theo (i,j,a,b,c)", sh == exp_sh,
              ", ".join(str(x) for x in sh))
    bz = semivalue_frac(v, n, "banzhaf")
    exp_bz = [Fraction(99, 16), Fraction(99, 16), Fraction(125, 16), Fraction(49, 16), Fraction(39, 16)]
    rep.check("Banzhaf = (99,99,125,49,39)/16", bz == exp_bz, ", ".join(str(x) for x in bz))
    rep.check("Shapley float (torch) khớp Fraction",
              all(abs(float(shapley(v, n)[t]) - float(sh[t])) < 1e-9 for t in range(n)))

    exp_e = {"a": {"i": 2, "j": 2, "b": 0, "c": 0}, "i": {"a": 6, "j": 2, "b": 2, "c": 0},
             "j": {"a": 8, "i": 4, "b": 0, "c": 0}, "b": {"a": 8, "i": 7, "j": 8, "c": 2},
             "c": {"a": 10, "i": 10, "j": 6, "b": 3}}
    bad = [f"e[{x},{y}]={E[names.index(x), names.index(y)]:g}≠{val}"
           for x, row in exp_e.items() for y, val in row.items()
           if abs(E[names.index(x), names.index(y)] - val) > TOL]
    rep.check("ma trận e (hàng = được chọn, cột = thay thế)", not bad, "; ".join(bad))

    p_cert = safest_first(E)
    rep.check("C1 safest-first cho a,i,j,b,c", p_cert == [A, I, J, B, C], f"{p_cert}")
    p_gr = greedy_forward(L, n)
    rep.check("greedy forward cho (a,i,j,c,b)", p_gr == [A, I, J, C, B], f"{p_gr}")
    rg, rc = regrets(L, n, p_gr), regrets(L, n, [A, I, J, B, C])
    rep.check("greedy regret 0 ở mọi budget", all(r == 0 for r in rg), f"{rg}")
    cert = CertificateComputer(E)
    Ug, Uc = U_profile(E, n, p_gr, cert), U_profile(E, n, [A, I, J, B, C], cert)
    rep.check("profile U greedy = (2,2,2,3,0)", Ug == [2, 2, 2, 3, 0], f"{Ug}")
    rep.check("profile U cert = (2,2,2,2,0)", Uc == [2, 2, 2, 2, 0], f"{Uc}")
    rep.check("k=4: greedy (Reg,U) = (0,3), cert (Reg,U) = (2,2)",
              (rg[4], Ug[3]) == (0, 3) and (rc[4], Uc[3]) == (2, 2), f"greedy=({rg[4]},{Ug[3]}), cert=({rc[4]},{Uc[3]})")
    rep.check("Reg_k ≤ U_k trên cả hai ranking", all(r <= u + TOL for r, u in zip(rg[1:], Ug))
              and all(r <= u + TOL for r, u in zip(rc[1:], Uc)))

    perms = list(itertools.permutations(range(n)))
    lowB = [p for p in perms if bottleneck(E, p) <= 2 + TOL]
    rep.check("ranking duy nhất có B ≤ 2 là a>i>j>b>c", lowB == [(A, I, J, B, C)], f"{len(lowB)} ranking: {lowB[:5]}")
    Wstar = min(max(U_profile(E, n, list(p), cert)) for p in perms)
    Bstar = min(bottleneck(E, p) for p in perms)
    rep.check("W* = B* = 2", abs(Wstar - 2) < TOL and abs(Bstar - 2) < TOL, f"W*={Wstar}, B*={Bstar}")

    # G1 với D3 × 3/2, thresholds (3,3)
    v15 = 1.5 * v
    L15 = loss_from_game(v15)
    M15 = exchange_matrix(L15, n)
    o15 = complete_order(strict_relation(M15, 3.0, 3.0))
    rep.check("G1: D3×3/2 tại (3,3): relation complete a>i>j>b>c", o15 == [A, I, J, B, C], f"{o15}")
    rep.check("G1: certification regret tại k=4 bằng 3", regrets(L15, n, [A, I, J, B, C])[4] == 3)
    rep.check("G1: greedy regret 0 ở mọi budget", all(r == 0 for r in regrets(L15, n, greedy_forward(L15, n))))


# ======================================================================= synergy
def check_synergy(rep, eps_=1.0, Mbig=10.0):
    rep.section(f"G1/G2: synergy game G = max(ε z_a, M z_b z_c), ε={eps_}, M={Mbig}, thresholds (3,3)")
    names, n = "abc", 3
    a, b, c = 0, 1, 2
    v = game_from_fn(names, lambda z: max(eps_ * z["a"], Mbig * z["b"] * z["c"]))
    L = loss_from_game(v)
    M = exchange_matrix(L, n)
    E = M.clamp(min=0).numpy()
    S = strict_relation(M, 3.0, 3.0)
    rep.check("b ▷ a và c ▷ a", bool(S[b, a]) and bool(S[c, a]))
    p_cert, p_gr = safest_first(E), greedy_forward(L, n)
    rc, rg = regrets(L, n, p_cert), regrets(L, n, p_gr)
    rep.check("k=2: certification regret 0, greedy regret M − ε",
              rc[2] == 0 and abs(rg[2] - (Mbig - eps_)) < TOL, f"cert={p_cert} {rc}, greedy={p_gr} {rg}")
    vN = float(v[-1])
    rep.check("G2-B: worst-budget regret / v(N): greedy = 1 − ε/M, cert = ε/M",
              abs(max(rg) / vN - (1 - eps_ / Mbig)) < TOL and abs(max(rc) / vN - eps_ / Mbig) < TOL)
    best = best_by_size(L, n, tol=TOL)

    def ratio(perm, k):
        return float(v[mask_of(perm[:k])]) / (vN - float(best["opt"][k]))

    rep.check("G2-A budget 2: value/opt greedy = ε/M, cert = 1",
              abs(ratio(p_gr, 2) - eps_ / Mbig) < TOL and abs(ratio(p_cert, 2) - 1) < TOL)
    rep.check("G2-A budget 1: value/opt greedy = 1, cert = 0",
              abs(ratio(p_gr, 1) - 1) < TOL and abs(ratio(p_cert, 1)) < TOL)


# =================================================================== semantics §5.4
def check_semantics(rep):
    rep.section("§5.4: supremum và insertion cho ranking ngược nhau")
    names, n = "ijc", 3
    g = game(names, {"": 0, "i": .8, "j": .6, "c": 0, "ij": .9, "ic": 0, "jc": .6, "N": 1})
    sem = semantics_from_g(g, n)
    mi, mj = 1, 2
    rep.check("R(i) = 1 (đạt tại mask {i,c}), R(j) = 0.4",
              abs(float(sem.R[mi]) - 1) < TOL and abs(float(sem.R[mj]) - 0.4) < TOL,
              f"R(i)={float(sem.R[mi]):.3f}, R(j)={float(sem.R[mj]):.3f}")
    rep.check("insertion ưu tiên i: s(i) < s(j)", float(sem.s[mi]) < float(sem.s[mj]))
    rep.check("supremum ưu tiên j: R(j) < R(i)", float(sem.R[mj]) < float(sem.R[mi]))
    mu = float(sem.h.max())
    rep.check("μ ≥ 0.8", mu >= 0.8 - TOL, f"μ={mu:.3f}")
    vR, vI = game_from_loss(sem.R), game_from_loss(sem.s)
    lhs = abs(float((vR[mi] - vR[mj]) - (vI[mi] - vI[mj])))
    rep.check("C17-A: |Δv_R − Δv_I| ≤ μ (A={i}, B={j})", lhs <= mu + TOL, f"{lhs:.3f} ≤ {mu:.3f}")


# ========================================================================= P/Q
def pq_game(m):
    """i=0, j=1, P = 2..m+1, Q = m+2..2m+1. U_i, U_j mỗi cái weight 1/2 chia m mảnh."""
    n = 2 + 2 * m
    v = torch.empty(1 << n, dtype=DTYPE)
    for S in range(1 << n):
        cov = 0
        for k in range(m):
            cov += 1 if ((S & 1) or ((S >> (2 + k)) & 1)) else 0
            cov += 1 if (((S >> 1) & 1) or ((S >> (2 + m + k)) & 1)) else 0
        v[S] = cov / (2 * m)
    return v, n, list(range(2, 2 + m)), list(range(2 + m, 2 + 2 * m))


def check_PQ(rep, ms=(2, 3, 4)):
    rep.section("Họ P/Q coverage")
    I, J = 0, 1
    for m in ms:
        v, n, P, Q = pq_game(m)
        Pm, Qm = mask_of(P), mask_of(Q)
        T = masks_without(n, (I, J))
        f = v[T | (1 << I)] - v[T | (1 << J)]   # f_ji(T) := d_ij(T)
        exp_f = torch.tensor([(bin(t & Qm).count("1") - bin(t & Pm).count("1")) / (2 * m) for t in T.tolist()],
                             dtype=DTYPE)
        rep.check(f"m={m}: f(T) = (|T∩Q| − |T∩P|)/(2m) với mọi T", torch.allclose(f, exp_f))
        L = loss_from_game(v)
        M = exchange_matrix(L, n)
        e_ji = max(float(M[J, I]), 0.0)
        rep.check(f"m={m}: e_ji = 1/2", abs(e_ji - 0.5) < TOL, f"{e_ji}")
        argmax = [t for t, fv in zip(T.tolist(), f.tolist()) if abs(fv - 0.5) < TOL]
        rep.check(f"m={m}: maximizer duy nhất T = Q", argmax == [Qm])
        sym = torch.tensor([bin(t ^ Qm).count("1") / (2 * m) for t in T.tolist()], dtype=DTYPE)
        rep.check(f"m={m}: e − f(T) = |T△Q|/(2m)", torch.allclose(0.5 - f, sym))
        full = full_mask(n)
        A_ = float(v[full ^ (1 << J)] - v[1 << J])
        M_ = sum(min(float(v[(1 << I) | (1 << t)] - v[1 << I]), float(v[(1 << J) | (1 << t)] - v[1 << J]))
                 for t in range(2, n))
        lo, hi = max(A_ - M_, 0.0), max(A_, 0.0)
        rep.check(f"m={m}: C10 (cách đọc A = v(N∖j) − v(j), M = Σ_t min{{Δ_t(i),Δ_t(j)}}) "
                  f"certify exact e_ji = 1/2 bằng 2n−1 = {2 * n - 1} queries",
                  abs(lo - 0.5) < TOL and abs(hi - 0.5) < TOL, f"[{lo}, {hi}]")
        rep.check(f"m={m}: game monotone và submodular",
                  monotonicity_violations(v, n, TOL)[0] == 0 and second_differences(v, n, TOL)[0] <= TOL)


def main():
    rep = Report()
    for fn in (check_D2, check_D2S, check_D2c, check_D3, check_synergy, check_semantics, check_PQ):
        try:
            fn(rep)
        except Exception as exc:  # không dừng cả script vì một section lỗi
            rep.check(f"{fn.__name__} chạy không lỗi", False, repr(exc))
    print(f"\nTỔNG: {rep.passed} PASS, {len(rep.failed)} FAIL")
    for name in rep.failed:
        print(f"  FAIL: {name}")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
