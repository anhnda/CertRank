#!/usr/bin/env python
"""Bước 2: sinh bảng g(S) = τ(F(D_x(1_S))) cho mọi mask nhị phân, mỗi ảnh một file .pt.

Ví dụ:
    python scripts/build_tables.py --images data/images --out runs/tables \
        --seg grid --grid 3x4 --baseline blur --tau logit --preview
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from certrank.oracle import (IMAGE_EXTS, evaluate_all_masks, load_image, load_model,
                             make_baseline, predict, save_preview, segment_grid, segment_slic,
                             tau_values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="thư mục chứa ảnh")
    ap.add_argument("--out", required=True, help="thư mục ghi các file .pt")
    ap.add_argument("--model", default="resnet50", help="tên model torchvision (resnet50, vit_b_16, ...)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seg", choices=["grid", "slic"], default="grid")
    ap.add_argument("--grid", default="3x4", help="ROWSxCOLS cho --seg grid (n = rows*cols)")
    ap.add_argument("--n", type=int, default=12, help="số segment mục tiêu cho SLIC")
    ap.add_argument("--n-min", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=14)
    ap.add_argument("--compactness", type=float, default=10.0)
    ap.add_argument("--baseline", choices=["blur", "mean", "gray", "black"], default="blur")
    ap.add_argument("--blur-sigma", type=float, default=10.0)
    ap.add_argument("--tau", choices=["logit", "prob", "logprob", "margin"], default="logit")
    ap.add_argument("--target", type=int, default=None, help="class cố định; mặc định = top-1 trên ảnh gốc")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--amp", action="store_true", help="autocast (nhanh hơn, kém chính xác hơn)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preview", action="store_true", help="ghi PNG ảnh + biên segment + id")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(args.images).rglob("*") if p.suffix in IMAGE_EXTS)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        sys.exit(f"Không tìm thấy ảnh trong {args.images}")

    print(f"model={args.model} device={args.device} images={len(paths)}")
    bundle = load_model(args.model, args.device)

    for p in paths:
        stem = p.stem
        dst = out / f"{stem}.pt"
        if dst.exists() and not args.overwrite:
            print(f"skip {stem} (đã có)")
            continue
        t0 = time.time()
        x = load_image(p, bundle)
        H, W = x.shape[1:]
        if args.seg == "grid":
            rows, cols = (int(v) for v in args.grid.lower().split("x"))
            seg = segment_grid(H, W, rows, cols)
        else:
            try:
                seg = segment_slic(x, args.n, args.n_min, args.n_max, args.compactness)
            except RuntimeError as e:
                print(f"skip {stem}: {e}")
                continue
        n = int(seg.max()) + 1
        if n > 16:
            sys.exit(f"n={n} quá lớn cho benchmark exact (tối đa 16, khuyến nghị <= 14)")

        logits = predict(bundle, x)
        target = int(logits.argmax()) if args.target is None else args.target
        b_direct = float(tau_values(logits[None], target, args.tau)[0])
        base = make_baseline(x, args.baseline, bundle, args.blur_sigma)
        g = evaluate_all_masks(bundle, x, base, seg, n, target, args.tau, args.batch_size, args.amp)
        b_table = float(g[-1])
        if abs(b_table - b_direct) > 1e-3 * max(1.0, abs(b_direct)):
            print(f"  CẢNH BÁO {stem}: g(N)={b_table:.6f} khác forward trực tiếp {b_direct:.6f}")

        label = bundle.categories[target] if bundle.categories else str(target)
        torch.save({
            "g": g, "n": n, "seg": seg.to(torch.int16), "target": target, "label": label,
            "tau": args.tau, "baseline": args.baseline, "blur_sigma": args.blur_sigma,
            "model": args.model, "seg_method": args.seg, "image": str(p),
            "b_direct": b_direct, "g_empty": float(g[0]),
        }, dst)
        if args.preview:
            save_preview(x, seg, out / f"{stem}_seg.png", f"{stem} | {label} | n={n}")
        print(f"{stem}: n={n} target={target} ({label}) g(N)={b_table:.4f} g(∅)={float(g[0]):.4f} "
              f"min g={float(g.min()):.4f}  [{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
