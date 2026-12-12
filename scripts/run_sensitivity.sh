#!/usr/bin/env bash
# Thí nghiệm độ nhạy: τ × baseline trên CÙNG tập ảnh, cùng segmentation.
# Dùng:  bash scripts/run_sensitivity.sh
# Đổi cấu hình bằng biến môi trường, ví dụ:
#   IMAGES=data/images LIMIT=50 TAUS="logit margin prob" BASES="blur mean gray" bash scripts/run_sensitivity.sh
set -euo pipefail

IMAGES=${IMAGES:-data/images}
MODEL=${MODEL:-resnet50}
GRID=${GRID:-3x4}
LIMIT=${LIMIT:-50}
TAUS=${TAUS:-"logit margin prob"}
BASES=${BASES:-"blur mean gray"}
ROOT=${ROOT:-runs/sens}
EXTRA_BUILD=${EXTRA_BUILD:-}      # ví dụ "--device cuda --batch-size 512"
EXTRA_BENCH=${EXTRA_BENCH:-}      # ví dụ "--dp-max-n 12"

mkdir -p "$ROOT"
RESULTS=()
for tau in $TAUS; do
  for base in $BASES; do
    tag="${tau}_${base}"
    echo "################ $tag ################"
    python scripts/build_tables.py --images "$IMAGES" --out "$ROOT/tables_$tag" --model "$MODEL" \
        --seg grid --grid "$GRID" --baseline "$base" --tau "$tau" --limit "$LIMIT" $EXTRA_BUILD
    python scripts/run_benchmark.py --tables "$ROOT/tables_$tag" --out "$ROOT/results_$tag" $EXTRA_BENCH
    python scripts/aggregate.py --results "$ROOT/results_$tag" > "$ROOT/results_$tag/aggregate.txt"
    RESULTS+=("$ROOT/results_$tag")
  done
done

mkdir -p "$ROOT/compare"
python scripts/compare_runs.py --runs "${RESULTS[@]}" --out "$ROOT/compare" | tee "$ROOT/compare/compare.txt"
