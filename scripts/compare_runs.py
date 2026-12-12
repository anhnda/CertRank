#!/usr/bin/env python
"""So sánh nhiều cấu hình (τ × baseline × model ...) sau khi mỗi cấu hình đã chạy run_benchmark.

Ví dụ:
    python scripts/compare_runs.py --runs runs/sens/results_logit_blur runs/sens/results_margin_blur \
        --out runs/sens/compare
Ghi: compare_summary.csv, compare_R_opt_by_k.csv, compare_overshoot_by_k.csv, compare_regime_regret.csv,
     compare_paired_pooled.csv, compare_pipeline.csv

So sánh paired gộp: với mỗi cấu hình, diff theo ảnh = regret(method) − regret(ref) (trung bình trong regime
1 <= k <= k_ε). Bootstrap phân tầng: resample ảnh TRONG từng cấu hình, rồi lấy trung bình các cấu hình.
Cột n_cfg_better / n_cfg_worse = số cấu hình có CI 95% riêng nằm hẳn một phía của 0.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY_METHODS = ["greedy", "shapley", "banzhaf", "cert", "lime", "occlusion", "random"]
PAIRS = [("sup", "suff"), ("sup", "nec"), ("ins", "suff"), ("ins", "nec")]


def load_run(d: Path):
    pi = pd.read_csv(d / "per_image.csv")
    pik = pd.read_csv(d / "per_image_k.csv")
    pk = pd.read_csv(d / "per_k.csv")
    if "k_eps" not in pi.columns:
        tmp = pik.merge(pi[["image", "eps"]], on="image")
        tmp = tmp[tmp["R_opt"] <= tmp["eps"] * (1 + 1e-9)]
        pi = pi.merge(tmp.groupby("image")["k"].min().rename("k_eps").reset_index(), on="image")
    pk = pk.merge(pi[["image", "k_eps"]], on="image", how="left")
    pik["R_opt_norm"] = pik["R_opt"] / pik["scale"]
    pik["overshoot_norm"] = (-pik["s_opt"]).clip(lower=0) / pik["scale"]
    pik["s_opt_neg"] = pik["s_opt"] < 0
    return pi, pik, pk


def pooled_paired(paired_data, refs, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for (sem, obj), per in paired_data.items():
        if not per:
            continue
        common = set.intersection(*[set(df.columns) for df in per.values()])
        for ref in refs:
            if ref not in common:
                continue
            for m in sorted(common - {ref}):
                rec = dict(sem=sem, obj=obj, ref=ref, method=m)
                boots, means = [], []
                n_better = n_worse = 0
                for lab, df in per.items():
                    d = (df[m] - df[ref]).to_numpy()
                    bc = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
                    lo, hi = np.percentile(bc, [2.5, 97.5])
                    n_worse += int(lo > 0)
                    n_better += int(hi < 0)
                    boots.append(bc)
                    means.append(d.mean())
                    rec[lab] = d.mean()
                pooled = np.mean(boots, axis=0)
                lo, hi = np.percentile(pooled, [2.5, 97.5])
                rec.update(pooled_mean=float(np.mean(means)), ci_lo=lo, ci_hi=hi,
                           verdict="TỆ hơn" if lo > 0 else ("TỐT hơn" if hi < 0 else "không phân biệt"),
                           n_cfg_better=n_better, n_cfg_worse=n_worse, n_cfg=len(per))
                rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="các thư mục kết quả của run_benchmark")
    ap.add_argument("--labels", nargs="*", default=None, help="nhãn (mặc định: tên thư mục)")
    ap.add_argument("--out", default=None, help="thư mục ghi CSV (mặc định: không ghi)")
    ap.add_argument("--refs", default="greedy,shapley,cert")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    labels = args.labels or [Path(r).name.replace("results_", "") for r in args.runs]
    if len(labels) != len(args.runs):
        raise SystemExit("--labels phải có cùng số phần tử với --runs")
    refs = [r for r in args.refs.split(",") if r]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    summary, Rk, Ok, regret_rows, pipe_rows = [], {}, {}, [], []
    paired_data = {p: {} for p in PAIRS}
    for run, lab in zip(args.runs, labels):
        pi, pik, pk = load_run(Path(run))
        x = pik[(pik["k"] > 0) & (pik["k"] < pik["n"])]
        n_mode = int(pi["n"].mode().iloc[0])
        mid = x[x["k"] >= max(1, n_mode // 3)]
        st = dict(run=lab, n_images=len(pi), n=n_mode,
                  tau=pi["tau"].iloc[0] if "tau" in pi.columns else "",
                  baseline=pi["baseline"].iloc[0] if "baseline" in pi.columns else "",
                  b_mean=pi["b"].mean(), scale_mean=pi["scale"].mean(),
                  mono_viol_frac=pi["mono_viol_frac"].mean(),
                  mu_norm_median=(pi["mu_binary"] / pi["scale"]).median(),
                  lambda_R_norm=(pi["lambda_R"] / pi["scale"]).mean(),
                  supmod_frac_R=pi["supmod_frac_R"].mean(),
                  k_eps_mean=pi["k_eps"].mean(),
                  overshoot_mean=x["overshoot_norm"].mean(),
                  s_opt_neg_frac_k_ge_n3=mid["s_opt_neg"].mean(),
                  same_opt_set=x["same_opt_set"].mean())
        for f in (0.0, 0.05, 0.1):
            for key in (f"sup_strict@{f}", f"sup_suff_strict@{f}"):
                if key in pi.columns:
                    st[f"sup_strict@{f}"] = pi[key].mean()
                    break
        regime = pk[(pk["k"] >= 1) & (pk["k"] <= pk["k_eps"])]
        for sem, obj in PAIRS:
            sub = regime[(regime["sem"] == sem) & (regime["obj"] == obj)]
            if sub.empty:
                continue
            paired_data[(sem, obj)][lab] = (sub.groupby(["image", "method"])["reg_norm"].mean()
                                            .unstack("method").dropna())
            for m in KEY_METHODS:
                r = sub[sub["method"] == m]
                if r.empty:
                    continue
                regret_rows.append(dict(run=lab, sem=sem, obj=obj, method=m,
                                        reg_norm=r["reg_norm"].mean(), U_norm=r["U_norm"].mean(),
                                        frac_opt=r["is_opt"].mean()))
                if (sem, obj) == ("sup", "suff") and m in ("greedy", "shapley", "cert"):
                    st[f"regime_reg_{m}"] = r["reg_norm"].mean()

        # pipeline + certificate tốt nhất (chỉ có với kết quả v0.3)
        ss = regime[(regime["sem"] == "sup") & (regime["obj"] == "suff")]
        pcols = sorted(c for c in ss.columns if c.startswith("q_pipe_c28p_m"))
        if pcols:
            mmax = max(int(c.rsplit("m", 1)[1]) for c in pcols)
            hs_methods = sorted(x for x in ss["method"].unique() if str(x).startswith("hs"))
            for m in ["greedy@ins"] + hs_methods + ["greedy"]:
                r = ss[ss["method"] == m]
                if r.empty:
                    continue
                Q = 2.0 ** r["n"]
                rec = dict(run=lab, method=m, reg_n=(r["reg"] / r["scale"]).mean(),
                           c28p_bound_n=(r[f"c28p_m{mmax}"] / r["scale"]).mean(),
                           q_select_frac=(r["q_select"] / Q).mean(),
                           q_pipe_frac=(r[f"q_pipe_c28p_m{mmax}"] / Q).mean())
                if "cert_best" in r.columns:
                    rec["cert_best_n"] = (r["cert_best"] / r["scale"]).mean()
                    rec["cert_best_q_frac"] = (r["cert_best_q"] / Q).mean()
                pipe_rows.append(rec)
        bnb_path = Path(run) / "per_bnb.csv"
        if bnb_path.exists():
            pb = pd.read_csv(bnb_path).merge(pi[["image", "k_eps"]], on="image", how="left")
            pb = pb[(pb["k"] >= 1) & (pb["k"] <= pb["k_eps"])]
            for var, grp in pb.groupby("variant"):
                rec = dict(run=lab, method=var, reg_n=(grp["reg_final"] / grp["scale"]).mean(),
                           q_pipe_frac=(grp["q_final"] / 2.0 ** grp["n"]).mean(),
                           q_select_frac=(grp["q_base"] / 2.0 ** grp["n"]).mean(),
                           c28p_bound_n=0.0)
                for c in grp.columns:
                    if c.startswith("gap@q"):
                        rec[f"opt{c[3:]}"] = ((grp[c] / grp["scale"]) <= 1e-6).mean()
                pipe_rows.append(rec)
        summary.append(st)
        Rk[lab] = pik.groupby("k")["R_opt_norm"].mean()
        Ok[lab] = pik.groupby("k")["overshoot_norm"].mean()

    S = pd.DataFrame(summary)
    R = pd.DataFrame(Rk)
    O = pd.DataFrame(Ok)
    G = pd.DataFrame(regret_rows)
    P = pooled_paired(paired_data, refs, B=args.boot)
    PL = pd.DataFrame(pipe_rows)

    print("======== TÓM TẮT THEO CẤU HÌNH ========")
    print(S.set_index("run").T.to_string())
    print("\n======== R*_k / scale theo k ========")
    print(R.to_string())
    print("\n======== overshoot / scale theo k ========")
    print(O.to_string())
    if not G.empty:
        print("\n======== REGRET REGIME (sup/suff) — hàng = method, cột = cấu hình ========")
        g = G[(G["sem"] == "sup") & (G["obj"] == "suff")]
        print(g.pivot_table(index="method", columns="run", values="reg_norm").to_string())
    if not P.empty:
        print("\n======== PAIRED GỘP QUA CẤU HÌNH (regime; diff = method − ref; > 0 là method tệ hơn) ========")
        for (sem, obj), grp in P.groupby(["sem", "obj"], sort=False):
            print(f"\n-- {sem}/{obj} --")
            print(grp.drop(columns=["sem", "obj"]).sort_values(["ref", "pooled_mean"]).to_string(index=False))
    if not PL.empty:
        print("\n======== PIPELINE (regime, sup/suff): chọn + certify ========")
        print("greedy*/hs*: certify bằng C28 thuần (c28p_bound_n = bound đã certify).\n"
              "bnb*: branch & bound chạy đến khi certify tối ưu chính xác (reg = 0, bound = 0); "
              "q_select_frac = chi phí LB nền; q_pipe_frac = tổng chi phí; opt@qB = tỉ lệ certify tối ưu trong ngân sách B")
        print(PL.to_string(index=False))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        S.to_csv(out / "compare_summary.csv", index=False)
        R.to_csv(out / "compare_R_opt_by_k.csv")
        O.to_csv(out / "compare_overshoot_by_k.csv")
        G.to_csv(out / "compare_regime_regret.csv", index=False)
        P.to_csv(out / "compare_paired_pooled.csv", index=False)
        PL.to_csv(out / "compare_pipeline.csv", index=False)
        print(f"\nĐã ghi CSV vào {out}/")


if __name__ == "__main__":
    main()
