#!/usr/bin/env python
"""Bước 3: chạy toàn bộ phân tích exact trên các bảng .pt, ghi 4 file CSV.

Ví dụ:
    python scripts/run_benchmark.py --tables runs/tables --out runs/results
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from certrank.metrics import BenchConfig, analyze


def _floats(s):
    return tuple(float(x) for x in s.split(",") if x.strip())


def _ints(s):
    return tuple(int(x) for x in s.split(",") if x.strip())


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch quá cũ, không có weights_only
        return torch.load(path, map_location="cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps-frac", type=float, default=0.1)
    ap.add_argument("--eta-fracs", default="0,0.01,0.05,0.1")
    ap.add_argument("--c28-m", default="1,2,3")
    ap.add_argument("--dp-max-n", type=int, default=10)
    ap.add_argument("--tol-rel", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q-budgets", default="0.1,0.25,0.5,1.0", help="ngân sách query (tỉ lệ 2^n)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = BenchConfig(eps_frac=args.eps_frac, eta_fracs=_floats(args.eta_fracs),
                      c28_ms=_ints(args.c28_m), seed=args.seed, dp_max_n=args.dp_max_n,
                      tol_rel=args.tol_rel, q_budgets=_floats(args.q_budgets))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.tables).glob("*.pt"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit(f"Không có file .pt trong {args.tables}")

    per_image, per_image_k, per_k, per_rank, per_bnb = [], [], [], [], []
    for fi, path in enumerate(files, 1):
        d = _load(path)
        meta = {key: d[key] for key in ("target", "label", "tau", "baseline", "model", "seg_method")
                if key in d}
        t0 = time.time()
        img, rik, rk_, rr, rb = analyze(d["g"], int(d["n"]), path.stem, cfg, meta)
        per_image.append(img)
        per_image_k.extend(rik)
        per_k.extend(rk_)
        per_rank.extend(rr)
        per_bnb.extend(rb)
        bad = sum(not r["cert_ok"] for r in rk_)
        idres = max(img["sup_identity_resid"], img["ins_identity_resid"])
        print(f"[{fi}/{len(files)}] {path.stem}: n={img['n']} scale={img['scale']:.4f} "
              f"mu={img['mu_binary']:.4f} k_eps={img['k_eps']} cert_violations={bad} "
              f"identity_resid={idres:.2e}  [{time.time() - t0:.1f}s]")
        # ghi lại sau mỗi ảnh để không mất kết quả nếu dừng giữa chừng
        pd.DataFrame(per_image).to_csv(out / "per_image.csv", index=False)
        pd.DataFrame(per_image_k).to_csv(out / "per_image_k.csv", index=False)
        pd.DataFrame(per_k).to_csv(out / "per_k.csv", index=False)
        pd.DataFrame(per_rank).to_csv(out / "per_rank.csv", index=False)
        if per_bnb:
            pd.DataFrame(per_bnb).to_csv(out / "per_bnb.csv", index=False)
    print(f"Xong. Kết quả trong {out}/")


if __name__ == "__main__":
    main()
