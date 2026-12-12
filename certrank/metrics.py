"""Phân tích một ảnh từ bảng g đầy đủ: mọi đại lượng của §10.2 cho 2 semantics × 2 objectives.

Objectives
----------
* suff (sufficiency): chọn tập GIỮ A, |A| = k, minimize L(A).
* nec  (necessity/deletion): chọn tập XÓA D, |D| = k, maximize L(N∖D)
        <=> minimize L'(D) := -L(N∖D).  Toàn bộ máy móc (E, U_k, greedy, C1) áp lên L'.
  (Certificate U_k đúng cho mọi set function nên áp được cho L'.)

Mọi ngưỡng (ε, η, κ, tol) tính tương đối theo scale = R(∅) = b - min_S g(S).
"""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass

import numpy as np
import torch

from . import rankers as rk
from .certificates import CertificateComputer, bottleneck, optimal_W_dp, safest_first
from .setfn import (all_masks, banzhaf, best_by_size, count_order_violations,
                    deletion_witness_lower, exchange_matrix, full_mask, game_from_loss,
                    is_acyclic, monotonicity_violations, popcount_table, redundancy_degree,
                    second_differences, semantics_from_g, shapley, strict_relation)

SEMS = ("sup", "ins")
OBJS = ("suff", "nec")


@dataclass
class BenchConfig:
    eps_frac: float = 0.1                    # ε = eps_frac * scale  (AXp/CXp, r_ε)
    eta_fracs: tuple = (0.0, 0.01, 0.05, 0.1)  # η = κ = f * scale
    c28_ms: tuple = (1, 2, 3)                # bậc deletion witness cho C28
    seed: int = 0
    dp_max_n: int = 10                       # subset DP cho W* chỉ khi n <= giá trị này
    tol_rel: float = 1e-6                    # tol = tol_rel * scale


def _ranking_str(perm) -> str:
    return "-".join(str(int(p)) for p in perm)


def analyze(g: torch.Tensor, n: int, image_id: str, cfg: BenchConfig, meta: dict | None = None):
    t0 = time.time()
    sem = semantics_from_g(g, n)
    full = full_mask(n)
    idx = all_masks(n)
    pc = popcount_table(n)
    scale = max(float(sem.R[0]), 1e-12)
    tol = cfg.tol_rel * scale
    eps = cfg.eps_frac * scale

    img = {"image": image_id, "n": n, "b": sem.b, "scale": scale, "eps": eps}
    if meta:
        img.update(meta)

    # ------------------------------------------------------------ semantics diagnostics
    img["mu_binary"] = float(sem.h.max())  # = μ_anc = μ* trên bảng nhị phân
    img["mono_viol_frac"], img["mono_max_drop"] = monotonicity_violations(sem.g, n, tol)
    vR, vI = game_from_loss(sem.R), game_from_loss(sem.s)
    img["lambda_R"], img["supmod_frac_R"] = second_differences(vR, n, tol)
    img["lambda_I"], img["supmod_frac_I"] = second_differences(vI, n, tol)

    bestR = best_by_size(sem.R, n, tol=tol)
    bestS = best_by_size(sem.s, n, tol=tol)
    rows_img_k = []
    for k in range(n + 1):
        hk = sem.h[pc == k]
        h_min, h_max = float(hk.min()), float(hk.max())
        h_SI = float(sem.h[bestS["arg"][k]])
        c_k = float(bestR["opt"][k]) - float(bestS["opt"][k])
        rows_img_k.append(dict(
            image=image_id, n=n, scale=scale, k=k,
            R_opt=float(bestR["opt"][k]), s_opt=float(bestS["opt"][k]),
            c_k=c_k, h_min=h_min, h_max=h_max, omega_k=h_max - h_min, h_at_SI=h_SI,
            c_k_in_range=bool(h_min - tol <= c_k <= h_SI + tol),
            nopt_R=bestR["nopt"][k], nopt_s=bestS["nopt"][k],
            same_opt_set=bool(bestR["arg"][k] == bestS["arg"][k]),
        ))
    img["omega_max"] = max(r["omega_k"] for r in rows_img_k)

    # ------------------------------------------------------------------- contexts
    ctx = {}
    for sname in SEMS:
        L = sem.loss(sname)
        for obj in OBJS:
            Lobj = L if obj == "suff" else -L[idx ^ full]
            M = exchange_matrix(Lobj, n)
            E = M.clamp(min=0.0).numpy()
            ctx[(sname, obj)] = dict(L=L, Lobj=Lobj, M=M, E=E,
                                     best=best_by_size(Lobj, n, tol=tol),
                                     cert=CertificateComputer(E))

    for (sname, obj), c in ctx.items():
        tag = f"{sname}_{obj}"
        img[f"{tag}_Bstar"] = bottleneck(c["E"], safest_first(c["E"]))
        for f in cfg.eta_fracs:
            eta = f * scale
            S = strict_relation(c["M"], eta, eta)
            img[f"{tag}_strict@{f}"] = int(S.sum())
            img[f"{tag}_acyclic@{f}"] = bool(is_acyclic(S))
            img[f"{tag}_weak@{f}"] = int((c["M"].clamp(min=0.0) <= eta + tol).sum()) - n

    # ------------------------------------------------------------- shared rankings
    shared = {}
    for sname in SEMS:
        L = sem.loss(sname)
        v = game_from_loss(L)
        axp, n_axp = rk.axp_scores(L, n, eps)
        cxp, n_cxp = rk.cxp_scores(L, n, eps)
        img[f"{sname}_n_axp"] = n_axp
        img[f"{sname}_n_cxp"] = n_cxp
        shared[sname] = {
            "shapley": rk.rank_by_score(shapley(v, n)),
            "banzhaf": rk.rank_by_score(banzhaf(v, n)),
            "occlusion": rk.rank_by_score(rk.occlusion_scores(L, n)),
            "single": rk.rank_by_score(rk.single_scores(L, n)),
            "axp": rk.rank_by_score(axp),
            "cxp": rk.rank_by_score(cxp),
        }
    lime_rank = rk.rank_by_score(rk.lime_scores(sem.g, n))
    rand_rank = rk.random_rank(n, cfg.seed + zlib.crc32(str(image_id).encode()))

    # C28 lower bounds B_k(m) (supremum semantics)
    c28_Bk = {}
    for m in cfg.c28_ms:
        if m > n:
            continue
        low = deletion_witness_lower(sem.R, sem.s, n, m)
        c28_Bk[m] = [float(low[pc == k].min()) for k in range(n + 1)]

    # ---------------------------------------------------------------- evaluation
    rows_k, rows_rank = [], []
    for (sname, obj), c in ctx.items():
        methods = {"greedy": rk.greedy_forward(c["Lobj"], n), "cert": safest_first(c["E"])}
        methods.update(shared[sname])
        methods["lime"] = lime_rank
        methods["random"] = rand_rank
        if sname == "sup":  # ranking tính trên insertion, đánh giá trên supremum
            o = ctx[("ins", obj)]
            methods["greedy@ins"] = rk.greedy_forward(o["Lobj"], n)
            methods["cert@ins"] = safest_first(o["E"])
        if n <= cfg.dp_max_n:
            Wstar, pW = optimal_W_dp(c["cert"], n)
            methods["dpW"] = pW
            img[f"{sname}_{obj}_Wstar"] = Wstar
        for mname, perm in methods.items():
            r_k, r_rank = _evaluate(perm, sname, obj, mname, c, ctx, sem, n, scale, eps, tol,
                                    c28_Bk, img["mu_binary"], image_id, cfg.eta_fracs)
            rows_k.extend(r_k)
            rows_rank.append(r_rank)

    img["time_s"] = time.time() - t0
    return img, rows_img_k, rows_k, rows_rank


def _evaluate(perm, sname, obj, mname, c, ctx, sem, n, scale, eps, tol, c28_Bk, maxh,
              image_id, eta_fracs):
    full = full_mask(n)
    Lobj, best, cert = c["Lobj"], c["best"], c["cert"]
    rows, Us, regs = [], [], []
    A = 0
    for k in range(n + 1):
        if k > 0:
            A |= 1 << int(perm[k - 1])
        loss = float(Lobj[A])
        opt = float(best["opt"][k])
        reg = loss - opt
        U = cert.upper(A)
        row = dict(image=image_id, n=n, scale=scale, sem=sname, obj=obj, method=mname, k=k,
                   loss=loss, opt=opt, reg=reg, U=U, slack=U - reg,
                   reg_norm=reg / scale, U_norm=U / scale, slack_norm=(U - reg) / scale,
                   is_opt=bool(reg <= tol), nopt=best["nopt"][k],
                   cert_ok=bool(U >= reg - max(tol, 1e-9)))

        if sname == "sup" and obj == "suff":
            ci = ctx[("ins", "suff")]
            hA = float(sem.h[A])
            s_opt = float(ci["best"]["opt"][k])
            reg_ins = float(sem.s[A]) - s_opt
            c_k = opt - s_opt
            U_ins = ci["cert"].upper(A)
            Mbar = float(sem.g[A]) + U_ins             # >= max_{|S|=k} g(S)
            RA = float(sem.R[A])
            row.update(
                h_A=hA, reg_ins=reg_ins, U_ins=U_ins,
                c22=reg_ins + hA,                                   # C22
                c22a_resid=reg - (reg_ins + hA - c_k),              # C22-A (phải ≈ 0)
                c23_cert=RA - max(0.0, sem.b - Mbar),               # C23, M̄ = g(A) + U_I(A)
                c23_oracle=RA - max(0.0, s_opt),                    # C23, M̄ = max g chính xác
                r_eps=redundancy_degree(sem.R, n, A, eps),
            )
            for m, Bk in c28_Bk.items():
                row[f"c28_m{m}"] = RA - Bk[k]                       # C28 với Ū_A = R(A)
        elif sname == "sup" and obj == "nec":
            ci = ctx[("ins", "nec")]
            K = A ^ full
            hK = float(sem.h[K])
            reg_ins = float(ci["Lobj"][A]) - float(ci["best"]["opt"][k])
            c_del = -opt + float(ci["best"]["opt"][k])              # R*_del - s*_del
            row.update(
                h_kept=hK, reg_ins=reg_ins, c_del=c_del,
                c25a_resid=reg - (reg_ins + c_del - hK),            # C25 identity (≈ 0)
                c25=reg_ins + maxh - hK,                            # C25 bound
            )
        rows.append(row)
        Us.append(U)
        regs.append(reg)

    summary = dict(image=image_id, n=n, scale=scale, sem=sname, obj=obj, method=mname,
                   ranking=_ranking_str(perm),
                   B=bottleneck(c["E"], perm), W=max(Us),
                   max_reg=max(regs), mean_reg_norm=float(np.mean(regs)) / scale,
                   n_opt_k=int(sum(r <= tol for r in regs)))
    summary["B_norm"] = summary["B"] / scale
    summary["W_norm"] = summary["W"] / scale
    for f in eta_fracs:
        S = strict_relation(c["M"], f * scale, f * scale)
        summary[f"strict_viol@{f}"] = count_order_violations(S, perm)
    return rows, summary
