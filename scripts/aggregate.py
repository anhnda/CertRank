#!/usr/bin/env python
"""Bước 4: tổng hợp CSV của run_benchmark thành bảng tóm tắt + hình.

Ví dụ:
    python scripts/aggregate.py --results runs/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tol", type=float, default=1e-7, help="tol tuyệt đối cho sanity check")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    d = Path(args.results)
    pk = pd.read_csv(d / "per_k.csv")
    pr = pd.read_csv(d / "per_rank.csv")
    pi = pd.read_csv(d / "per_image.csv")
    pik = pd.read_csv(d / "per_image_k.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 200)
    tol = args.tol

    # ------------------------------------------------------------------ sanity
    section("SANITY (mọi số dưới đây phải = 0, hoặc ≈ 0 với residual)")
    # LƯU Ý: không dùng pk.sem (trùng với method DataFrame.sem) -> luôn dùng pk["sem"]
    print("U_k < Reg_k (vi phạm certificate):", int((~pk["cert_ok"].astype(bool)).sum()))
    ss = pk[(pk["sem"] == "sup") & (pk["obj"] == "suff")]
    if ss.empty:
        raise SystemExit("LỖI: không có dòng sup/suff trong per_k.csv — sanity check sẽ vô nghĩa")
    for col in ["c22", "c23_cert", "c23_oracle"] + sorted(c for c in pk.columns if c.startswith("c28_m")):
        if col in ss:
            print(f"{col} < reg:", int((ss[col] < ss.reg - tol).sum()))
    if "c22a_resid" in ss:
        print("max |C22-A residual|:", float(ss.c22a_resid.abs().max()))
    sn = pk[(pk["sem"] == "sup") & (pk["obj"] == "nec")]
    if sn.empty:
        raise SystemExit("LỖI: không có dòng sup/nec trong per_k.csv")
    print(f"(số dòng kiểm tra: sup/suff = {len(ss)}, sup/nec = {len(sn)})")
    if "c25" in sn:
        print("c25 < reg:", int((sn.c25 < sn.reg - tol).sum()),
              "| max |C25 identity residual|:", float(sn.c25a_resid.abs().max()))
    print("c_k ngoài [min h, h(S_I*)]:", int((~pik.c_k_in_range.astype(bool)).sum()))

    # -------------------------------------------------- regret và certificate
    inner = pk[(pk.k > 0) & (pk.k < pk.n)].copy()
    section("REGRET / CERTIFICATE theo (sem, obj, method) — trung bình trên ảnh và k ∈ (0, n), chuẩn hóa theo R(∅)")
    summ = (inner.groupby(["sem", "obj", "method"])
            .agg(reg_norm=("reg_norm", "mean"), U_norm=("U_norm", "mean"),
                 slack_norm=("slack_norm", "mean"), frac_opt=("is_opt", "mean"),
                 worst_reg_norm=("reg_norm", "max"), rows=("k", "size"))
            .reset_index().sort_values(["sem", "obj", "reg_norm"]))
    print(summ.to_string(index=False))
    summ.to_csv(d / "summary_regret.csv", index=False)

    section("RANKING-LEVEL: B(π), W(π) (chuẩn hóa), vi phạm ▷")
    viol_cols = [c for c in pr.columns if c.startswith("strict_viol@")]
    rsum = pr.groupby(["sem", "obj", "method"])[["B_norm", "W_norm", "n_opt_k"] + viol_cols].mean().reset_index()
    print(rsum.to_string(index=False))
    rsum.to_csv(d / "summary_ranking.csv", index=False)

    # ------------------------------------------------- chuyển guarantee semantics
    if len(ss):
        section("SUP/SUFF: độ rộng bound (bound − Reg_R)/scale, và h(A), r_ε")
        ss = ss[(ss.k > 0) & (ss.k < ss.n)].copy()
        cols = ["c22", "c23_cert", "c23_oracle"] + sorted(c for c in ss.columns if c.startswith("c28_m"))
        for col in cols:
            ss[f"w_{col}"] = (ss[col] - ss.reg) / ss.scale
        ss["h_A_norm"] = ss.h_A / ss.scale
        ss["reg_ins_norm"] = ss.reg_ins / ss.scale
        wcols = [f"w_{c}" for c in cols] + ["h_A_norm", "reg_ins_norm", "r_eps"]
        wsum = ss.groupby("method")[wcols].mean().reset_index()
        print(wsum.to_string(index=False))
        wsum.to_csv(d / "summary_bounds_sup_suff.csv", index=False)

    section("SEMANTICS theo k: c_k, ω_k (chuẩn hóa), tỉ lệ optimum trùng nhau")
    pik["c_k_norm"] = pik.c_k / pik.scale
    pik["omega_norm"] = pik.omega_k / pik.scale
    ksum = pik.groupby("k")[["c_k_norm", "omega_norm", "same_opt_set"]].mean().reset_index()
    print(ksum.to_string(index=False))
    ksum.to_csv(d / "summary_semantics_by_k.csv", index=False)

    section("PER-IMAGE: μ, vi phạm monotone / submodular, quan hệ ▷")
    pi["mu_norm"] = pi.mu_binary / pi.scale
    pi["lambda_R_norm"] = pi.lambda_R / pi.scale
    pi["lambda_I_norm"] = pi.lambda_I / pi.scale
    base_cols = ["mu_norm", "mono_viol_frac", "lambda_R_norm", "supmod_frac_R",
                 "lambda_I_norm", "supmod_frac_I", "sup_n_axp", "sup_n_cxp", "time_s"]
    print(pi[[c for c in base_cols if c in pi]].describe().T.to_string())
    rel_cols = [c for c in pi.columns if "@" in c or c.endswith("star")]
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
            sub = pk[(pk["sem"] == sname) & (pk["obj"] == obj)]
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
    print(f"\nĐã ghi summary_*.csv và plot_*.png vào {d}/")


if __name__ == "__main__":
    main()