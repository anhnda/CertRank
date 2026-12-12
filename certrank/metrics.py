"""Phân tích một ảnh từ bảng g đầy đủ: mọi đại lượng của §10.2 cho 2 semantics × 2 objectives.

Objectives
----------
* suff (sufficiency): chọn tập GIỮ A, |A| = k, minimize L(A).
* nec  (necessity/deletion): chọn tập XÓA D, |D| = k, maximize L(N∖D)
        <=> minimize L'(D) := -L(N∖D).

Identity (dùng để tiết kiệm tính toán, và được kiểm tra lại trên từng ảnh):
    M'[i,j] = max_{T ⊆ N∖{i,j}} [L'(T+i) - L'(T+j)] = M[i,j]
(đổi biến T' = N∖(T ∪ {i,j})). Vậy e, ▷, ranking C1 và U(A) giống hệt nhau cho suff và nec;
U_k(π) bound đồng thời Reg_suff(A_k) và Reg_nec(A_k).

Mọi ngưỡng (ε, η, κ, tol) tính tương đối theo scale = R(∅) = b - min_S g(S).
"""
from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass

import numpy as np
import torch

from . import rankers as rk
from .certificates import CertificateComputer, bottleneck, optimal_W_dp, safest_first
from .setfn import (all_masks, banzhaf, best_by_size, count_order_violations,
                    deletion_witness_Rm, exchange_matrix, full_mask, game_from_loss,
                    is_acyclic, monotonicity_violations, popcount_table, redundancy_degree,
                    second_differences, semantics_from_g, shapley, strict_relation)

SEMS = ("sup", "ins")
OBJS = ("suff", "nec")
OTHER = {"sup": "ins", "ins": "sup"}


@dataclass
class BenchConfig:
    eps_frac: float = 0.1                      # ε = eps_frac * scale  (AXp/CXp, r_ε, k_ε)
    eta_fracs: tuple = (0.0, 0.01, 0.05, 0.1)  # η = κ = f * scale
    c28_ms: tuple = (1, 2, 3)                  # bậc deletion witness cho C28
    seed: int = 0
    dp_max_n: int = 10                         # subset DP cho W* chỉ khi n <= giá trị này
    tol_rel: float = 1e-6                      # tol = tol_rel * scale
    q_budgets: tuple = (0.1, 0.25, 0.5, 1.0)   # ngân sách query (tỉ lệ 2^n) cho "certificate tốt nhất"


def _selection_tables(perm, n, kind, idx, full):
    """Mask nhị phân cần query để greedy chọn k phần tử đầu tiên, với k = 0..n.

    kind = "ins": greedy cần g(S) tại mọi tập nó đánh giá (+ g(N) để có b).
    kind = "sup": greedy cần R(S) = b - min_{T ⊇ S} g(T), tức g trên MỌI superset của các tập đó.
    Greedy ở bước j đánh giá mọi A_j + t (t ∉ A_j), nên tập đánh giá suy ra được từ perm.
    """
    cur = torch.zeros(1 << n, dtype=torch.bool)
    cur[full] = True
    tabs = [cur.clone()]
    A = 0
    for k in range(n):
        for t in range(n):
            if not (A >> t) & 1:
                S = A | (1 << t)
                if kind == "ins":
                    cur[S] = True
                else:
                    cur |= (idx & S) == S
        A |= 1 << int(perm[k])
        tabs.append(cur.clone())
    return tabs


def _ranking_str(perm) -> str:
    return "-".join(str(int(p)) for p in perm)


def _bnb_rows(sem, LB, dels, use_ksets, n, idx, pc, full, Ropt_list, tol, budgets, variant, image_id, scale):
    """Branch & bound có certificate cho min_{|S|=k} R(S), với từng k.

    Biết sẵn (chi phí nền): LB(S) <= R(S) cho mọi |S| = k, tính từ deletion witness (mask `dels`)
    và, nếu use_ksets, từ [s(S)]_+ (cần g trên mọi tập cỡ k).
    Verify ứng viên theo LB tăng dần (tie: s tăng dần): verify S = query toàn bộ face {T ⊇ S} -> R(S) chính xác.
    Dừng khi LB của ứng viên kế tiếp >= R tốt nhất đã verify  =>  tập đó tối ưu, có certificate.
    Certified gap tại mỗi thời điểm = R(best) - min{R(best), LB nhỏ nhất chưa verify}  (>= Reg thật).
    """
    Q = 1 << n
    s_np, R_np, LB_np = sem.s.numpy(), sem.R.numpy(), LB.numpy()
    rows = []
    for k in range(n + 1):
        ids = idx[pc == k].numpy()
        lb = LB_np[ids]
        order = np.lexsort((s_np[ids], lb))
        known = dels.clone()
        if use_ksets:
            known |= pc == k
        known[full] = True
        rec = dict(image=image_id, n=n, scale=scale, variant=variant, k=k,
                   n_cand=int(len(ids)), q_base=int(known.sum()))
        for b in budgets:
            rec[f"gap@q{b}"] = float("nan")
            rec[f"reg@q{b}"] = float("nan")
        best_val, best_set, n_ver = math.inf, None, 0
        for pos, j in enumerate(order):
            if best_set is not None and lb[j] >= best_val - tol:
                break                                  # đã certify tối ưu
            S = int(ids[j])
            known |= (idx & S) == S
            n_ver += 1
            r = float(R_np[S])
            if r < best_val:
                best_val, best_set = r, S
            q = int(known.sum())
            lb_rest = float(lb[order[pos + 1]]) if pos + 1 < len(order) else math.inf
            gap = max(0.0, best_val - min(best_val, lb_rest))
            for b in budgets:
                if q <= b * Q:
                    rec[f"gap@q{b}"] = gap
                    rec[f"reg@q{b}"] = best_val - Ropt_list[k]
        rec.update(n_verified=n_ver, q_final=int(known.sum()), reg_final=best_val - Ropt_list[k])
        rows.append(rec)
    return rows


def _hs_selection(sem, Rm, n, m, idx, pc, full, tol):
    """Chọn theo deletion witness: A_k = argmin_{|S|=k} R_m(S) (hitting set offline, không lồng nhau).

    Tie trong R_m phá bằng s(S); chi phí = mask của các witness {N∖D : |D|<=m} + g trên các tập tie + g(N).
    Trả về (sets[k], sel_tables[k]).
    """
    dels = pc >= n - m
    sets, tabs = [], []
    for k in range(n + 1):
        ids = idx[pc == k]
        vals = Rm[ids]
        tied = ids[vals <= float(vals.min()) + tol]
        A = int(tied[int(torch.argmin(sem.s[tied]))])
        sets.append(A)
        t = dels.clone()
        t[tied] = True
        t[full] = True
        tabs.append(t)
    return sets, tabs


def analyze(g: torch.Tensor, n: int, image_id: str, cfg: BenchConfig, meta: dict | None = None):
    t0 = time.time()
    sem = semantics_from_g(g, n)
    full = full_mask(n)
    idx = all_masks(n)
    pc = popcount_table(n)
    scale = max(float(sem.R[0]), 1e-12)
    tol = cfg.tol_rel * scale
    eps = cfg.eps_frac * scale

    img = {"image": image_id, "n": n, "b": sem.b, "scale": scale, "eps": eps, "q_full": 1 << n}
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
        R_opt, s_opt = float(bestR["opt"][k]), float(bestS["opt"][k])
        c_k = R_opt - s_opt
        rows_img_k.append(dict(
            image=image_id, n=n, scale=scale, k=k, R_opt=R_opt, s_opt=s_opt,
            R_opt_norm=R_opt / scale, s_opt_neg=bool(s_opt < -tol),
            overshoot_norm=max(-s_opt, 0.0) / scale,
            c_k=c_k, h_min=h_min, h_max=h_max, omega_k=h_max - h_min, h_at_SI=h_SI,
            c_k_in_range=bool(h_min - tol <= c_k <= h_SI + tol),
            nopt_R=bestR["nopt"][k], nopt_s=bestS["nopt"][k],
            same_opt_set=bool(bestR["arg"][k] == bestS["arg"][k]),
        ))
    img["omega_max"] = max(r["omega_k"] for r in rows_img_k)
    img["k_eps"] = next(k for k in range(n + 1) if float(bestR["opt"][k]) <= eps + tol)

    # ------------------------------------------------------------------- contexts
    ctx, cert_rank = {}, {}
    for sname in SEMS:
        L = sem.loss(sname)
        Lnec = -L[idx ^ full]
        M = exchange_matrix(L, n)
        img[f"{sname}_identity_resid"] = float((exchange_matrix(Lnec, n) - M).abs().max())
        E = M.clamp(min=0.0).numpy()
        cert = CertificateComputer(E)        # dùng chung cho suff và nec (identity ở trên)
        cert_rank[sname] = safest_first(E)
        for obj, Lobj in (("suff", L), ("nec", Lnec)):
            ctx[(sname, obj)] = dict(L=L, Lobj=Lobj, M=M, E=E, cert=cert,
                                     best=best_by_size(Lobj, n, tol=tol))
        img[f"{sname}_Bstar_norm"] = bottleneck(E, cert_rank[sname]) / scale
        for f in cfg.eta_fracs:
            eta = f * scale
            S = strict_relation(M, eta, eta)
            img[f"{sname}_strict@{f}"] = int(S.sum())
            img[f"{sname}_acyclic@{f}"] = bool(is_acyclic(S))
            img[f"{sname}_weak@{f}"] = int((M.clamp(min=0.0) <= eta + tol).sum()) - n

    dp_rank = {}
    if n <= cfg.dp_max_n:
        for sname in SEMS:
            Wstar, pW = optimal_W_dp(ctx[(sname, "suff")]["cert"], n)
            dp_rank[sname] = pW
            img[f"{sname}_Wstar_norm"] = Wstar / scale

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

    # ------------------------------------------------- C28 lower bounds + query tables
    c28_Bk, c28p_Bk, Rm_by_m = {}, {}, {}
    for m in cfg.c28_ms:
        if m > n:
            continue
        Rm = deletion_witness_Rm(sem.R, n, m)
        Rm_by_m[m] = Rm
        low = torch.maximum(Rm, sem.s.clamp(min=0.0))
        c28_Bk[m] = [float(low[pc == k].min()) for k in range(n + 1)]   # C28 (có [s]_+)
        c28p_Bk[m] = [float(Rm[pc == k].min()) for k in range(n + 1)]   # C28 thuần deletion
    # branch & bound có certificate (sup/suff), dùng witness bậc cao nhất
    rows_bnb = []
    if Rm_by_m:
        mb = max(Rm_by_m)
        Rmb = Rm_by_m[mb]
        dels_b = pc >= n - mb
        Ropt_list = [float(bestR["opt"][k]) for k in range(n + 1)]
        for variant, LB, use_k in ((f"bnb{mb}", torch.maximum(Rmb, sem.s.clamp(min=0.0)), True),
                                   (f"bnbp{mb}", Rmb, False)):
            rows_bnb.extend(_bnb_rows(sem, LB, dels_b, use_k, n, idx, pc, full, Ropt_list, tol,
                                      cfg.q_budgets, variant, image_id, scale))

    aux = dict(
        sem=sem, ctx=ctx, n=n, scale=scale, eps=eps, tol=tol, image_id=image_id,
        eta_fracs=cfg.eta_fracs, maxh=img["mu_binary"], c28_Bk=c28_Bk, c28p_Bk=c28p_Bk,
        idx=idx, full=full,
        dels={m: pc >= n - m for m in c28_Bk},          # {N∖D : |D| <= m}
        ksets={k: pc == k for k in range(n + 1)},
        q_budgets=cfg.q_budgets, sel={},
    )

    # ---------------------------------------------------------------- evaluation
    rows_k, rows_rank = [], []
    for (sname, obj), c in ctx.items():
        tb = ctx[(OTHER[sname], obj)]["Lobj"]   # tie-break bằng semantics còn lại
        methods = {"greedy": rk.greedy_forward(c["Lobj"], n, tiebreak=tb), "cert": cert_rank[sname]}
        methods.update(shared[sname])
        methods["lime"] = lime_rank
        methods["random"] = rand_rank
        if sname == "sup":
            methods["greedy_idx"] = rk.greedy_forward(c["Lobj"], n)   # bản cũ: tie -> index
            o = ctx[("ins", obj)]
            methods["greedy@ins"] = rk.greedy_forward(o["Lobj"], n, tiebreak=c["Lobj"])
            methods["cert@ins"] = cert_rank["ins"]
        if sname in dp_rank:
            methods["dpW"] = dp_rank[sname]
        aux["sel"] = {}
        if (sname, obj) == ("sup", "suff"):
            aux["sel"]["greedy"] = _selection_tables(methods["greedy"], n, "sup", idx, full)
            aux["sel"]["greedy_idx"] = _selection_tables(methods["greedy_idx"], n, "sup", idx, full)
            aux["sel"]["greedy@ins"] = _selection_tables(methods["greedy@ins"], n, "ins", idx, full)
            # chọn bằng deletion witness (chỉ cần R(N∖D), |D| <= m, cộng g để phá tie)
            for m, Rm in Rm_by_m.items():
                sets, tabs = _hs_selection(sem, Rm, n, m, idx, pc, full, tol)
                methods[f"hs{m}"] = {"sets": sets}
                aux["sel"][f"hs{m}"] = tabs
                perm = rk.greedy_forward(Rm, n, tol=tol, tiebreak=sem.s)
                methods[f"hsg{m}"] = perm
                dels_m = pc >= n - m
                aux["sel"][f"hsg{m}"] = [t | dels_m for t in _selection_tables(perm, n, "ins", idx, full)]
        for mname, perm in methods.items():
            r_k, r_rank = _evaluate(perm, sname, obj, mname, c, aux)
            rows_k.extend(r_k)
            rows_rank.append(r_rank)

    img["time_s"] = time.time() - t0
    return img, rows_img_k, rows_k, rows_rank, rows_bnb


def _evaluate(perm, sname, obj, mname, c, aux):
    sem, ctx, n, scale = aux["sem"], aux["ctx"], aux["n"], aux["scale"]
    tol, eps, image_id, full, idx = aux["tol"], aux["eps"], aux["image_id"], aux["full"], aux["idx"]
    Lobj, best, cert = c["Lobj"], c["best"], c["cert"]
    set_valued = isinstance(perm, dict)          # method cho tập riêng từng k (không lồng nhau)
    rows, Us, regs = [], [], []
    A = 0
    for k in range(n + 1):
        if set_valued:
            A = int(perm["sets"][k])
        elif k > 0:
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
            for m, Bk in aux["c28_Bk"].items():
                row[f"c28_m{m}"] = RA - Bk[k]                       # C28 với Ū_A = R(A)
            for m, Bk in aux["c28p_Bk"].items():
                row[f"c28p_m{m}"] = RA - Bk[k]                      # C28 thuần deletion
            # số point query (mask nhị phân phân biệt) để tính từng certificate tại budget k
            supA = (idx & A) == A                                   # face của A: 2^{n-k} mask
            ks = aux["ksets"][k]
            row["q_RA"] = int(supA.sum())
            row["q_c23o"] = int((supA | ks).sum())
            for m, dm in aux["dels"].items():
                u = supA | dm
                row[f"q_c28p_m{m}"] = int(u.sum())
                row[f"q_c28_m{m}"] = int((u | ks).sum())

            # chi phí CHỌN tập (chỉ theo dõi cho greedy; method khác cần cả bảng để tính chính xác)
            sel_tabs = aux["sel"].get(mname)
            selk = sel_tabs[k] if sel_tabs is not None else torch.ones(1 << n, dtype=torch.bool)
            row["q_select"] = int(selk.sum())
            for m, dm in aux["dels"].items():   # pipeline: chọn + certify bằng C28 thuần
                row[f"q_pipe_c28p_m{m}"] = int((selk | supA | dm).sum())

            # certificate tốt nhất = min các upper bound hợp lệ, kèm chi phí (chưa gồm chi phí chọn)
            Q = 1 << n
            cands = [(U, Q), (row["c23_cert"], Q), (row["c23_oracle"], row["q_c23o"])]
            for m in aux["dels"]:
                cands.append((row[f"c28_m{m}"], row[f"q_c28_m{m}"]))
                cands.append((row[f"c28p_m{m}"], row[f"q_c28p_m{m}"]))
            best_v, best_q = min(cands, key=lambda c: (c[0], c[1]))
            row["cert_best"] = best_v
            row["cert_best_q"] = best_q
            for bfrac in aux["q_budgets"]:
                ok = [v for v, q in cands if q <= bfrac * Q]
                row[f"cert_best@q{bfrac}"] = min(ok) if ok else float("nan")
        elif sname == "sup" and obj == "nec":
            ci = ctx[("ins", "nec")]
            K = A ^ full
            hK = float(sem.h[K])
            reg_ins = float(ci["Lobj"][A]) - float(ci["best"]["opt"][k])
            c_del = -opt + float(ci["best"]["opt"][k])              # R*_del - s*_del
            row.update(
                h_kept=hK, reg_ins=reg_ins, c_del=c_del,
                c25a_resid=reg - (reg_ins + c_del - hK),            # C25 identity (≈ 0)
                c25=reg_ins + aux["maxh"] - hK,                     # C25 bound
            )
        rows.append(row)
        Us.append(U)
        regs.append(reg)

    nan = float("nan")
    summary = dict(image=image_id, n=n, scale=scale, sem=sname, obj=obj, method=mname,
                   ranking="per-k" if set_valued else _ranking_str(perm),
                   B=nan if set_valued else bottleneck(c["E"], perm), W=max(Us),
                   max_reg=max(regs), mean_reg_norm=float(np.mean(regs)) / scale,
                   n_opt_k=int(sum(r <= tol for r in regs)))
    summary["B_norm"] = summary["B"] / scale
    summary["W_norm"] = summary["W"] / scale
    for f in aux["eta_fracs"]:
        if set_valued:
            summary[f"strict_viol@{f}"] = nan
        else:
            S = strict_relation(c["M"], f * scale, f * scale)
            summary[f"strict_viol@{f}"] = count_order_violations(S, perm)
    return rows, summary
