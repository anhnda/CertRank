#!/usr/bin/env python
"""Bước 4: tổng hợp CSV của run_benchmark thành bảng tóm tắt + hình.

Ví dụ:
    python scripts/aggregate.py --results runs/results
    python scripts/aggregate.py --results runs/results --boot 20000 --no-plots

Regime: với mỗi ảnh, k_ε = min{k : R*_k <= ε} (supremum). Các bảng "REGIME" chỉ lấy 1 <= k <= k_ε,
là vùng bài toán sufficiency còn khó; vùng k > k_ε có R*_k ≈ 0.
LƯU Ý code: luôn dùng df["sem"], không dùng df.sem (trùng method DataFrame.sem).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def sel(df, sem=None, obj=None, method=None):
    m = pd.Series(True, index=df.index)
    if sem is not None:
        m &= df["sem"] == sem
    if obj is not None:
        m &= df["obj"] == obj
    if method is not None:
        m &= df["method"] == method
    return df[m]


def attach_k_eps(pk, pi, pik):
    """Gắn cột k_eps (lấy từ per_image, hoặc tính lại từ per_image_k nếu là kết quả cũ)."""
    if "k_eps" in pi.columns:
        ke = pi[["image", "k_eps"]]
    else:
        tmp = pik.merge(pi[["image", "eps"]], on="image")
        tmp = tmp[tmp["R_opt"] <= tmp["eps"] * (1 + 1e-9)]
        ke = tmp.groupby("image")["k"].min().rename("k_eps").reset_index()
    return pk.merge(ke, on="image", how="left")


def paired_bootstrap(df, sem, obj, refs, metric="reg_norm", B=10000, seed=0):
    """Chênh lệch paired theo ảnh: diff = metric(method) - metric(ref), trung bình trên k của mỗi ảnh.
    diff > 0  =>  method TỆ hơn ref (regret cao hơn)."""
    sub = sel(df, sem, obj)
    per_img = sub.groupby(["image", "method"])[metric].mean().unstack("method").dropna(axis=0)
    if per_img.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    nimg = len(per_img)
    boot_idx = rng.integers(0, nimg, size=(B, nimg))
    rows = []
    for ref in refs:
        if ref not in per_img.columns:
            continue
        for m in per_img.columns:
            if m == ref:
                continue
            d = (per_img[m] - per_img[ref]).to_numpy()
            boot = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            verdict = "TỆ hơn" if lo > 0 else ("TỐT hơn" if hi < 0 else "không phân biệt")
            rows.append(dict(sem=sem, obj=obj, ref=ref, method=m, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                             frac_imgs_better=float((d < -1e-12).mean()),
                             frac_imgs_worse=float((d > 1e-12).mean()), verdict=verdict, n_img=nimg))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tol", type=float, default=1e-7, help="tol tuyệt đối cho sanity check")
    ap.add_argument("--boot", type=int, default=10000, help="số mẫu bootstrap")
    ap.add_argument("--refs", default="greedy,cert,shapley", help="method tham chiếu cho so sánh paired")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    d = Path(args.results)
    pk = pd.read_csv(d / "per_k.csv")
    pr = pd.read_csv(d / "per_rank.csv")
    pi = pd.read_csv(d / "per_image.csv")
    pik = pd.read_csv(d / "per_image_k.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    tol = args.tol
    refs = [r for r in args.refs.split(",") if r]
    pk = attach_k_eps(pk, pi, pik)

    # ------------------------------------------------------------------ sanity
    section("SANITY (mọi số dưới đây phải = 0, hoặc ≈ 0 với residual)")
    print("U_k < Reg_k (vi phạm certificate):", int((~pk["cert_ok"].astype(bool)).sum()))
    ss_all = sel(pk, "sup", "suff")
    sn_all = sel(pk, "sup", "nec")
    if ss_all.empty or sn_all.empty:
        raise SystemExit("LỖI: thiếu dòng sup/suff hoặc sup/nec — sanity check sẽ vô nghĩa")
    print(f"(số dòng kiểm tra: sup/suff = {len(ss_all)}, sup/nec = {len(sn_all)})")
    bound_cols = ["c22", "c23_cert", "c23_oracle"] + sorted(c for c in pk.columns if c.startswith(("c28_m", "c28p_m")))
    for col in bound_cols:
        print(f"{col} < reg:", int((ss_all[col] < ss_all["reg"] - tol).sum()))
    print("max |C22-A residual|:", float(ss_all["c22a_resid"].abs().max()))
    print("c25 < reg:", int((sn_all["c25"] < sn_all["reg"] - tol).sum()),
          "| max |C25 identity residual|:", float(sn_all["c25a_resid"].abs().max()))
    print("c_k ngoài [min h, h(S_I*)]:", int((~pik["c_k_in_range"].astype(bool)).sum()))
    for col in ("sup_identity_resid", "ins_identity_resid"):
        if col in pi.columns:
            print(f"max {col} (M_nec − M_suff):", float(pi[col].max()))

    # ---------------------------------------------------------------- regime
    section("REGIME: k_ε = min{k : R*_k <= ε}  (phân bố trên ảnh)")
    print(pi["k_eps"].describe().to_string() if "k_eps" in pi.columns
          else pk.groupby("image")["k_eps"].first().describe().to_string())

    inner = pk[(pk["k"] > 0) & (pk["k"] < pk["n"])]
    regime = pk[(pk["k"] >= 1) & (pk["k"] <= pk["k_eps"])]

    def summarize(df):
        return (df.groupby(["sem", "obj", "method"])
                .agg(reg_norm=("reg_norm", "mean"), U_norm=("U_norm", "mean"),
                     slack_norm=("slack_norm", "mean"), frac_opt=("is_opt", "mean"),
                     worst_reg_norm=("reg_norm", "max"), rows=("k", "size"))
                .reset_index().sort_values(["sem", "obj", "reg_norm"]))

    section("REGRET — REGIME 1 <= k <= k_ε (sufficiency; necessity dùng cùng dải k để tham khảo)")
    s_reg = summarize(regime)
    print(s_reg.to_string(index=False))
    s_reg.to_csv(d / "summary_regret_regime.csv", index=False)

    section("REGRET — mọi k ∈ (0, n)")
    s_all = summarize(inner)
    print(s_all.to_string(index=False))
    s_all.to_csv(d / "summary_regret.csv", index=False)

    section("REGRET THEO k (reg_norm trung bình)")
    pieces = []
    for sem, obj in [("sup", "suff"), ("sup", "nec"), ("ins", "suff"), ("ins", "nec")]:
        sub = sel(pk, sem, obj)
        if sub.empty:
            continue
        piv = sub.pivot_table(index="method", columns="k", values="reg_norm", aggfunc="mean")
        print(f"\n-- {sem}/{obj} --")
        print(piv.to_string())
        piv.insert(0, "obj", obj)
        piv.insert(0, "sem", sem)
        pieces.append(piv.reset_index())
    if pieces:
        pd.concat(pieces).to_csv(d / "summary_regret_by_k.csv", index=False)

    section("SO SÁNH PAIRED + BOOTSTRAP 95% CI — REGIME (diff = method − ref; > 0 là method tệ hơn)")
    boots = []
    for sem, obj in [("sup", "suff"), ("sup", "nec"), ("ins", "suff"), ("ins", "nec")]:
        b = paired_bootstrap(regime, sem, obj, refs, B=args.boot)
        if not b.empty:
            boots.append(b)
            print(f"\n-- {sem}/{obj} --")
            print(b.drop(columns=["sem", "obj"]).sort_values(["ref", "mean_diff"]).to_string(index=False))
    if boots:
        pd.concat(boots).to_csv(d / "summary_paired_regime.csv", index=False)

    section("RANKING-LEVEL: B(π), W(π) (chuẩn hóa), vi phạm ▷")
    viol_cols = [c for c in pr.columns if c.startswith("strict_viol@")]
    rsum = pr.groupby(["sem", "obj", "method"])[["B_norm", "W_norm", "n_opt_k"] + viol_cols].mean().reset_index()
    print(rsum.to_string(index=False))
    rsum.to_csv(d / "summary_ranking.csv", index=False)

    # ------------------------------------------- bounds: độ rộng và chi phí query
    section("SUP/SUFF: độ rộng bound (bound − Reg_R)/scale theo method, k ∈ (0, n)")
    ss = ss_all[(ss_all["k"] > 0) & (ss_all["k"] < ss_all["n"])].copy()
    wcols = []
    for col in bound_cols:
        ss[f"w_{col}"] = (ss[col] - ss["reg"]) / ss["scale"]
        wcols.append(f"w_{col}")
    ss["h_A_norm"] = ss["h_A"] / ss["scale"]
    ss["reg_ins_norm"] = ss["reg_ins"] / ss["scale"]
    wsum = ss.groupby("method")[wcols + ["h_A_norm", "reg_ins_norm", "r_eps"]].mean().reset_index()
    print(wsum.to_string(index=False))
    wsum.to_csv(d / "summary_bounds_sup_suff.csv", index=False)

    qcols = [c for c in ss.columns if c.startswith("q_")]
    if qcols:
        section("SUP/SUFF theo k (tập của GREEDY): độ rộng /scale và chi phí query /2^n")
        gk = sel(ss_all, method="greedy").copy()
        gk["U_slack"] = (gk["U"] - gk["reg"]) / gk["scale"]
        cols_w = ["U_slack"]
        for col in ["c23_oracle"] + sorted(c for c in gk.columns if c.startswith(("c28_m", "c28p_m"))):
            gk[f"w_{col}"] = (gk[col] - gk["reg"]) / gk["scale"]
            cols_w.append(f"w_{col}")
        for col in qcols:
            gk[f"{col}_frac"] = gk[col] / (2.0 ** gk["n"])
        cols_q = [f"{c}_frac" for c in qcols]
        tab = gk.groupby("k")[cols_w + cols_q].mean()
        print("(U cần toàn bộ ma trận e ≈ 2^n − 1 query; q_RA = face của A; c28p chỉ cần thêm Σ_{r<=m} C(n,r) mask)")
        print(tab.to_string())
        tab.to_csv(d / "summary_bounds_by_k_greedy.csv")

    if "cert_best" in ss_all.columns:
        section("CERTIFICATE TỐT NHẤT = min{U, C23, C28, C28p} theo k (sup/suff, chuẩn hóa theo scale)")
        print("cert_best = upper bound đã certify cho Reg_R(A); @qB = chỉ dùng certificate có chi phí <= B·2^n "
              "(chưa gồm chi phí chọn tập); avail@qB = tỉ lệ dòng có ít nhất một certificate trong ngân sách")
        bcols = sorted(c for c in ss_all.columns if c.startswith("cert_best@q"))
        best_pieces = []
        hs_methods = sorted(x for x in ss_all["method"].unique() if str(x).startswith("hs"))
        for m in ["greedy", "greedy@ins"] + hs_methods + ["shapley", "cert", "lime"]:
            sub = sel(ss_all, method=m).copy()
            if sub.empty:
                continue
            show = []
            for c in ["reg", "cert_best"] + bcols:
                sub[f"{c}_n"] = sub[c] / sub["scale"]
                show.append(f"{c}_n")
            for c in bcols:
                sub[f"avail{c[len('cert_best'):]}"] = sub[c].notna()
                show.append(f"avail{c[len('cert_best'):]}")
            sub["cert_best_q_frac"] = sub["cert_best_q"] / (2.0 ** sub["n"])
            show.append("cert_best_q_frac")
            tab = sub.groupby("k")[show].mean()
            print(f"\n-- {m} --")
            print(tab.to_string())
            tab.insert(0, "method", m)
            best_pieces.append(tab.reset_index())
        if best_pieces:
            pd.concat(best_pieces).to_csv(d / "summary_cert_best_by_k.csv", index=False)

    pipe_cols = sorted(c for c in ss_all.columns if c.startswith("q_pipe_c28p_m"))
    if pipe_cols and "q_select" in ss_all.columns:
        mmax = max(int(c.rsplit("m", 1)[1]) for c in pipe_cols)
        section(f"PIPELINE: chọn tập, rồi certify Reg_R bằng C28 thuần (m={mmax})")
        print("bound_n = upper bound đã certify cho Reg_R(A) (= c28p, chuẩn hóa); "
              "q_select = mask cần để CHỌN; q_pipe = chọn + certify (hợp, không đếm trùng)\n"
              "hs{m} = argmin_{|S|=k} R_m(S) (không lồng nhau); hsg{m} = greedy trên R_m (lồng nhau)")
        pipe_pieces = []
        hs_methods = sorted(x for x in ss_all["method"].unique() if str(x).startswith("hs"))
        for m in ["greedy@ins"] + hs_methods + ["greedy"]:
            sub = sel(ss_all, method=m).copy()
            if sub.empty:
                continue
            Q = 2.0 ** sub["n"]
            sub["reg_n"] = sub["reg"] / sub["scale"]
            sub["bound_n"] = sub[f"c28p_m{mmax}"] / sub["scale"]
            sub["q_select_frac"] = sub["q_select"] / Q
            sub["q_pipe_frac"] = sub[f"q_pipe_c28p_m{mmax}"] / Q
            tab = sub.groupby("k")[["reg_n", "bound_n", "q_select_frac", "q_pipe_frac"]].mean()
            reg_mask = (sub["k"] >= 1) & (sub["k"] <= sub["k_eps"])
            print(f"\n-- {m} --   (regime 1<=k<=k_ε: reg_n={sub.loc[reg_mask, 'reg_n'].mean():.4f}, "
                  f"bound_n={sub.loc[reg_mask, 'bound_n'].mean():.4f}, "
                  f"q_pipe_frac={sub.loc[reg_mask, 'q_pipe_frac'].mean():.4f})")
            print(tab.to_string())
            tab.insert(0, "method", m)
            pipe_pieces.append(tab.reset_index())
        if pipe_pieces:
            pd.concat(pipe_pieces).to_csv(d / "summary_pipeline_by_k.csv", index=False)

    bnb_path = d / "per_bnb.csv"
    if bnb_path.exists():
        pb = pd.read_csv(bnb_path)
        if "k_eps" in pi.columns:
            pb = pb.merge(pi[["image", "k_eps"]], on="image", how="left")
        Qn = 2.0 ** pb["n"]
        pb["q_base_frac"] = pb["q_base"] / Qn
        pb["q_final_frac"] = pb["q_final"] / Qn
        section("BRANCH & BOUND (sup/suff): LB rẻ cho mọi |S|=k, verify face theo LB tăng dần đến khi certify tối ưu")
        print("bnb{m}: LB = max{R_m, [s]_+} (cần thêm g trên mọi tập cỡ k); bnbp{m}: LB = R_m (chỉ witness)\n"
              "q_final_frac = chi phí để CERTIFY TỐI ƯU CHÍNH XÁC; opt@qB = tỉ lệ certify được tối ưu trong ngân sách B·2^n;\n"
              "gap_n@qB = certified gap /scale tại ngân sách B (trung bình trên các dòng có giá trị)")
        print("SANITY bnb: reg_final > 0:", int((pb["reg_final"] / pb["scale"] > 1e-6).sum()))
        buds = sorted({c[len("gap@q"):] for c in pb.columns if c.startswith("gap@q")}, key=float)
        show = ["n_cand", "n_verified", "q_base_frac", "q_final_frac"]
        for b in buds:
            pb[f"opt@q{b}"] = (pb[f"gap@q{b}"] / pb["scale"]) <= 1e-6
            pb[f"gap_n@q{b}"] = pb[f"gap@q{b}"] / pb["scale"]
            show += [f"opt@q{b}", f"gap_n@q{b}"]
        bnb_pieces = []
        for var, grp in pb.groupby("variant"):
            tab = grp.groupby("k")[show].mean()
            tab["q_final_frac_median"] = grp.groupby("k")["q_final_frac"].median()
            msg = ""
            if "k_eps" in grp.columns:
                rg = grp[(grp["k"] >= 1) & (grp["k"] <= grp["k_eps"])]
                msg = (f"   (regime 1<=k<=k_ε: q_final_frac={rg['q_final_frac'].mean():.4f}, "
                       + ", ".join(f"opt@q{b}={rg[f'opt@q{b}'].mean():.2f}" for b in buds) + ")")
            print(f"\n-- {var} --{msg}")
            print(tab.to_string())
            tab.insert(0, "variant", var)
            bnb_pieces.append(tab.reset_index())
        pd.concat(bnb_pieces).to_csv(d / "summary_bnb_by_k.csv", index=False)

    section("SEMANTICS theo k: R*_k, overshoot, c_k, ω_k (chuẩn hóa)")
    pik["c_k_norm"] = pik["c_k"] / pik["scale"]
    pik["omega_norm"] = pik["omega_k"] / pik["scale"]
    if "R_opt_norm" not in pik.columns:
        pik["R_opt_norm"] = pik["R_opt"] / pik["scale"]
        pik["s_opt_neg"] = pik["s_opt"] < 0
        pik["overshoot_norm"] = (-pik["s_opt"]).clip(lower=0) / pik["scale"]
    ksum = pik.groupby("k")[["R_opt_norm", "s_opt_neg", "overshoot_norm", "c_k_norm",
                             "omega_norm", "same_opt_set"]].mean().reset_index()
    print(ksum.to_string(index=False))
    ksum.to_csv(d / "summary_semantics_by_k.csv", index=False)

    section("PER-IMAGE: μ, vi phạm monotone / submodular, quan hệ ▷")
    pi["mu_norm"] = pi["mu_binary"] / pi["scale"]
    pi["lambda_R_norm"] = pi["lambda_R"] / pi["scale"]
    pi["lambda_I_norm"] = pi["lambda_I"] / pi["scale"]
    base_cols = ["mu_norm", "mono_viol_frac", "lambda_R_norm", "supmod_frac_R", "lambda_I_norm",
                 "supmod_frac_I", "k_eps", "sup_n_axp", "sup_n_cxp", "time_s"]
    print(pi[[c for c in base_cols if c in pi.columns]].describe().T.to_string())
    rel_cols = [c for c in pi.columns if "@" in c or c.endswith(("star", "star_norm"))]
    if rel_cols:
        print()
        print(pi[rel_cols].mean().to_string())

    # ---------------------------------------------------------------- plots
    if args.no_plots:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib chưa cài -> bỏ qua hình")
        return
    for metric in ["reg_norm", "U_norm"]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
        for ax, (sname, obj) in zip(axes.flat, [("sup", "suff"), ("ins", "suff"), ("sup", "nec"), ("ins", "nec")]):
            sub = sel(pk, sname, obj)
            for mname, grp in sub.groupby("method"):
                curve = grp.groupby("k")[metric].mean()
                ax.plot(curve.index, curve.values, marker="o", ms=3, label=mname)
            ax.set_title(f"{sname} / {obj}")
            ax.set_xlabel("k")
            ax.set_ylabel(metric)
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(d / f"plot_{metric}_vs_k.png", dpi=130)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ksum["k"], ksum["R_opt_norm"], marker="o", label="R*_k / scale")
    ax.plot(ksum["k"], ksum["overshoot_norm"], marker="s", label="overshoot / scale")
    ax.plot(ksum["k"], ksum["c_k_norm"], marker="^", label="c_k / scale")
    ax.set_xlabel("k")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "plot_semantics_vs_k.png", dpi=130)
    plt.close(fig)
    print(f"\nĐã ghi summary_*.csv và plot_*.png vào {d}/")


if __name__ == "__main__":
    main()
