#!/usr/bin/env python
"""So sánh nhiều cấu hình (τ × baseline × model ...) sau khi mỗi cấu hình đã chạy run_benchmark.

Ví dụ:
    python scripts/compare_runs.py --runs runs/sens/results_logit_blur runs/sens/results_margin_blur \
        --out runs/sens/compare
Ghi: compare_summary.csv, compare_R_opt_by_k.csv, compare_overshoot_by_k.csv, compare_regime_regret.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY_METHODS = ["greedy", "shapley", "banzhaf", "cert", "lime", "occlusion", "random"]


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="các thư mục kết quả của run_benchmark")
    ap.add_argument("--labels", nargs="*", default=None, help="nhãn (mặc định: tên thư mục)")
    ap.add_argument("--out", default=None, help="thư mục ghi CSV (mặc định: không ghi)")
    args = ap.parse_args()
    labels = args.labels or [Path(r).name.replace("results_", "") for r in args.runs]
    if len(labels) != len(args.runs):
        raise SystemExit("--labels phải có cùng số phần tử với --runs")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    summary, Rk, Ok, regret_rows = [], {}, {}, []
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
        for sem, obj in [("sup", "suff"), ("ins", "suff"), ("sup", "nec")]:
            sub = regime[(regime["sem"] == sem) & (regime["obj"] == obj)]
            for m in KEY_METHODS:
                r = sub[sub["method"] == m]
                if r.empty:
                    continue
                regret_rows.append(dict(run=lab, sem=sem, obj=obj, method=m,
                                        reg_norm=r["reg_norm"].mean(), U_norm=r["U_norm"].mean(),
                                        frac_opt=r["is_opt"].mean()))
                if (sem, obj) == ("sup", "suff") and m in ("greedy", "shapley", "cert"):
                    st[f"regime_reg_{m}"] = r["reg_norm"].mean()
        summary.append(st)
        Rk[lab] = pik.groupby("k")["R_opt_norm"].mean()
        Ok[lab] = pik.groupby("k")["overshoot_norm"].mean()

    S = pd.DataFrame(summary)
    R = pd.DataFrame(Rk)
    O = pd.DataFrame(Ok)
    G = pd.DataFrame(regret_rows)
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
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        S.to_csv(out / "compare_summary.csv", index=False)
        R.to_csv(out / "compare_R_opt_by_k.csv")
        O.to_csv(out / "compare_overshoot_by_k.csv")
        G.to_csv(out / "compare_regime_regret.csv", index=False)
        print(f"\nĐã ghi CSV vào {out}/")


if __name__ == "__main__":
    main()
