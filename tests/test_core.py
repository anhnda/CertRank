"""Bước 1: so mọi hàm vectorized với brute force trên game ngẫu nhiên nhỏ.   pytest -q tests"""
import itertools
import math

import numpy as np
import torch

from certrank import rankers as rk
from certrank.certificates import CertificateComputer, bottleneck, optimal_W_dp, safest_first
from certrank.setfn import (DTYPE, best_by_size, deletion_witness_lower, exchange_matrix, full_mask,
                            minimal_sets, redundancy_degree, semantics_from_g, shapley, subset_max,
                            superset_min)


def rand_table(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(1 << n, generator=gen, dtype=DTYPE)


def rand_E(n, seed):
    rng = np.random.default_rng(seed)
    E = rng.random((n, n))
    np.fill_diagonal(E, 0.0)
    return E


def is_subset(T, S):
    return T & S == T


def test_superset_min_and_subset_max():
    n = 5
    t = rand_table(n, 0)
    mn, mx = superset_min(t, n), subset_max(t, n)
    for S in range(1 << n):
        assert abs(float(mn[S]) - min(float(t[T]) for T in range(1 << n) if is_subset(S, T))) < 1e-12
        assert abs(float(mx[S]) - max(float(t[T]) for T in range(1 << n) if is_subset(T, S))) < 1e-12


def test_semantics_properties():
    n = 6
    sem = semantics_from_g(rand_table(n, 1), n)
    assert abs(float(sem.R[-1])) < 1e-12
    assert float(sem.h.min()) >= -1e-12
    for S in range(1 << n):
        for i in range(n):
            if not (S >> i) & 1:
                assert float(sem.R[S | (1 << i)]) <= float(sem.R[S]) + 1e-12  # antitone


def test_monotone_g_gives_R_equal_s():
    n = 5
    g = subset_max(rand_table(n, 2), n)  # monotone nondecreasing
    sem = semantics_from_g(g, n)
    assert torch.allclose(sem.R, sem.s)


def test_exchange_matrix_bruteforce():
    n = 5
    L = rand_table(n, 3)
    M = exchange_matrix(L, n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rest = [t for t in range(n) if t not in (i, j)]
            vals = []
            for r in range(len(rest) + 1):
                for T in itertools.combinations(rest, r):
                    m = sum(1 << t for t in T)
                    vals.append(float(L[m | (1 << i)] - L[m | (1 << j)]))
            assert abs(float(M[i, j]) - max(vals)) < 1e-12


def test_shapley_permutations():
    n = 4
    v = rand_table(n, 4)
    phi = shapley(v, n)
    ref = np.zeros(n)
    perms = list(itertools.permutations(range(n)))
    for p in perms:
        S = 0
        for i in p:
            ref[i] += float(v[S | (1 << i)] - v[S])
            S |= 1 << i
    ref /= len(perms)
    assert np.allclose(phi.numpy(), ref)


def brute_U(E, A, n):
    Aset = [i for i in range(n) if (A >> i) & 1]
    best = 0.0
    for B in itertools.combinations(range(n), len(Aset)):
        D1 = [i for i in Aset if i not in B]
        D2 = [j for j in B if j not in Aset]
        if not D1:
            continue
        c = min(sum(E[a, b] for a, b in zip(D1, perm)) for perm in itertools.permutations(D2))
        best = max(best, c)
    return best


def test_certificate_bruteforce():
    n = 6
    E = rand_E(n, 5)
    cert = CertificateComputer(E)
    for A in range(1 << n):
        assert abs(cert.upper(A) - brute_U(E, A, n)) < 1e-9


def test_regret_le_certificate_any_set_function():
    n = 6
    for seed in range(5):
        L = rand_table(n, 10 + seed)  # set function tùy ý, không monotone
        E = exchange_matrix(L, n).clamp(min=0).numpy()
        cert = CertificateComputer(E)
        best = best_by_size(L, n)
        rng = np.random.default_rng(seed)
        for _ in range(10):
            perm = rng.permutation(n).tolist()
            A = 0
            for k in range(1, n + 1):
                A |= 1 << perm[k - 1]
                reg = float(L[A] - best["opt"][k])
                assert reg <= cert.upper(A) + 1e-9


def test_safest_first_optimal_bottleneck():
    n = 6
    for seed in range(5):
        E = rand_E(n, 20 + seed)
        brute = min(bottleneck(E, p) for p in itertools.permutations(range(n)))
        assert abs(bottleneck(E, safest_first(E)) - brute) < 1e-12


def test_dp_W():
    n = 5
    L = rand_table(n, 30)
    E = exchange_matrix(L, n).clamp(min=0).numpy()
    cert = CertificateComputer(E)

    def W(p):
        A, best = 0, 0.0
        for k in range(n):
            A |= 1 << p[k]
            best = max(best, cert.upper(A))
        return best

    brute = min(W(p) for p in itertools.permutations(range(n)))
    Wstar, perm = optimal_W_dp(cert, n)
    assert abs(Wstar - brute) < 1e-12
    assert abs(W(perm) - Wstar) < 1e-12
    assert sorted(perm) == list(range(n))


def test_minimal_sets():
    n = 5
    gen = torch.Generator().manual_seed(40)
    sat = torch.rand(1 << n, generator=gen) < 0.3
    mins = minimal_sets(sat, n)
    for S in range(1 << n):
        exp = bool(sat[S]) and not any(bool(sat[T]) for T in range(1 << n) if T != S and is_subset(T, S))
        assert bool(mins[S]) == exp


def test_deletion_witness_lower():
    n = 5
    sem = semantics_from_g(rand_table(n, 50), n)
    full = full_mask(n)
    for m in (1, 2, 3):
        low = deletion_witness_lower(sem.R, sem.s, n, m)
        for S in range(1 << n):
            Rm = max(float(sem.R[full ^ D]) for D in range(1 << n)
                     if D & S == 0 and bin(D).count("1") <= m)
            exp = max(Rm, max(float(sem.s[S]), 0.0))
            assert abs(float(low[S]) - exp) < 1e-12
            assert float(low[S]) <= float(sem.R[S]) + 1e-12


def test_redundancy_degree():
    n = 5
    sem = semantics_from_g(rand_table(n, 60), n)
    full = full_mask(n)
    for A in range(1 << n):
        for eps in (0.0, 0.05):
            exp = min(bin(D).count("1") for D in range(1 << n)
                      if D & A == 0 and float(sem.R[full ^ D]) >= float(sem.R[A]) - eps)
            assert redundancy_degree(sem.R, n, A, eps) == exp


def test_best_by_size():
    n = 5
    L = rand_table(n, 70)
    best = best_by_size(L, n)
    for k in range(n + 1):
        vals = [float(L[S]) for S in range(1 << n) if bin(S).count("1") == k]
        assert abs(float(best["opt"][k]) - min(vals)) < 1e-12


def test_greedy_forward_is_greedy():
    n = 6
    L = rand_table(n, 80)
    perm = rk.greedy_forward(L, n)
    A = 0
    for t in perm:
        cands = [u for u in range(n) if not (A >> u) & 1]
        assert float(L[A | (1 << t)]) <= min(float(L[A | (1 << u)]) for u in cands) + 1e-12
        A |= 1 << t


def test_lime_recovers_additive_game():
    n = 6
    w = torch.arange(1, n + 1, dtype=DTYPE)
    from certrank.setfn import bits_matrix
    g = 0.5 + bits_matrix(n) @ w
    coef = rk.lime_scores(g, n)
    assert torch.allclose(coef, w, atol=1e-5)


def test_suff_nec_exchange_identity():
    """M của L'(D) = -L(N∖D) trùng với M của L, với mọi set function."""
    from certrank.setfn import all_masks
    n = 6
    for seed in range(3):
        L = rand_table(n, 100 + seed)
        Lp = -L[all_masks(n) ^ full_mask(n)]
        assert torch.allclose(exchange_matrix(L, n), exchange_matrix(Lp, n))


def test_greedy_tiebreak():
    n = 3
    L = torch.zeros(1 << n, dtype=DTYPE)          # mọi tập tie theo L
    tb = torch.zeros(1 << n, dtype=DTYPE)
    tb[1 << 2] = -1.0                             # tie-break ưu tiên feature 2
    assert rk.greedy_forward(L, n)[0] == 0        # không tie-break -> index nhỏ
    assert rk.greedy_forward(L, n, tiebreak=tb)[0] == 2


def test_c28_pure_deletion_bruteforce():
    from certrank.setfn import deletion_witness_Rm
    n = 5
    sem = semantics_from_g(rand_table(n, 110), n)
    full = full_mask(n)
    for m in (1, 2):
        Rm = deletion_witness_Rm(sem.R, n, m)
        for S in range(1 << n):
            exp = max(float(sem.R[full ^ D]) for D in range(1 << n)
                      if D & S == 0 and bin(D).count("1") <= m)
            assert abs(float(Rm[S]) - exp) < 1e-12


def test_metrics_end_to_end_small():
    from certrank.metrics import BenchConfig, analyze
    n = 6
    g = rand_table(n, 90)
    img, rik, rows_k, rows_rank, rows_bnb = analyze(g, n, "toy", BenchConfig(dp_max_n=6))
    assert all(r["cert_ok"] for r in rows_k)
    # branch & bound: chạy hết thì phải ra tối ưu, gap luôn >= regret thật, chi phí <= 2^n
    assert {r["variant"] for r in rows_bnb} == {"bnb3", "bnbp3"}
    for r in rows_bnb:
        assert abs(r["reg_final"]) < 1e-6            # tối ưu (trong tol của điều kiện dừng)
        assert r["q_base"] <= r["q_final"] <= 2 ** n
        assert r["gap@q1.0"] <= 1e-6
        for b in (0.1, 0.25, 0.5, 1.0):
            gap, reg = r[f"gap@q{b}"], r[f"reg@q{b}"]
            if not math.isnan(gap):
                assert -1e-9 <= reg <= gap + 1e-9
    tol = 1e-9
    for r in rows_k:
        if r["sem"] == "sup" and r["obj"] == "suff":
            assert abs(r["c22a_resid"]) < 1e-9
            for key in ("c22", "c23_cert", "c23_oracle", "c28_m1", "c28_m2", "c28_m3",
                        "c28p_m1", "c28p_m2", "c28p_m3"):
                assert r[key] >= r["reg"] - tol, key
            assert r["c28p_m3"] >= r["c28_m3"] - tol          # bỏ [s]_+ thì không chặt hơn
            assert r["q_RA"] == 2 ** (n - r["k"])
            assert r["q_c28p_m1"] <= r["q_c28_m1"]
            # certificate tốt nhất: hợp lệ và không lỏng hơn U
            assert r["reg"] - tol <= r["cert_best"] <= r["U"] + tol
            assert r["cert_best@q1.0"] == r["cert_best"]
            assert r["q_select"] <= 2 ** n
            assert r["q_pipe_c28p_m3"] >= max(r["q_select"], r["q_c28p_m3"])
            if r["method"] == "greedy@ins" and r["k"] < n:
                # greedy trên insertion: 1 + Σ_{j<k} (n - j) mask phân biệt (gồm N)
                assert r["q_select"] == 1 + sum(n - j for j in range(r["k"]))
            if r["method"] == "greedy" and r["k"] >= 1:
                assert r["q_select"] == 2 ** n - 1            # supremum: mọi superset của các singleton
            if r["method"] in ("hs3", "hsg3"):
                # cần ít nhất mọi deletion witness {N∖D : |D| <= 3}
                assert r["q_select"] >= sum(math.comb(n, j) for j in range(4))
        if r["sem"] == "sup" and r["obj"] == "nec":
            assert abs(r["c25a_resid"]) < 1e-9
            assert r["c25"] >= r["reg"] - tol
    # hs{m}: A_k = argmin R_m nên c28p_m của chính A_k = R(A_k) - R_m(A_k) >= Reg
    hs_rows = [r for r in rows_k if r["sem"] == "sup" and r["obj"] == "suff" and r["method"] == "hs3"]
    assert len(hs_rows) == n + 1
    assert all(r["c28p_m3"] >= r["reg"] - tol for r in hs_rows)
    hsg = [r for r in rows_rank if r["sem"] == "sup" and r["obj"] == "suff" and r["method"] == "hsg3"][0]
    assert sorted(int(x) for x in hsg["ranking"].split("-")) == list(range(n))
    assert all(r["c_k_in_range"] for r in rik)
    assert math.isfinite(img["mu_binary"])
    assert img["sup_identity_resid"] < 1e-12 and img["ins_identity_resid"] < 1e-12
    assert 1 <= img["k_eps"] <= n
    # suff và nec dùng cùng certificate -> U giống nhau cho cùng ranking
    u = {(r["obj"], r["k"]): r["U"] for r in rows_k if r["sem"] == "sup" and r["method"] == "cert"}
    assert all(abs(u[("suff", k)] - u[("nec", k)]) < 1e-12 for k in range(n + 1))
