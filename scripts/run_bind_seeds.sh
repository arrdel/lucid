#!/usr/bin/env bash
# Reproduce the 33-run (11 methods x 3 seeds) LUCID two-hop binding sweep on GPUs 4-7.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin/python}"
DATA="${DATA:-$ROOT/data/CLEVR_v1.0}"
OUT="${OUT:-$ROOT/runs/bind_seeds}"
export TMPDIR="$ROOT/.cache/tmp" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$OUT" "$TMPDIR"

COMMON=(--root "$DATA" --mode bind --backbone pixels --train-limit 8000 --val-limit 1000 --steps 1200 --pretrain-steps 400 --batch-size 64)
METHODS=(direct:1 k2_sft:2 k1:1 k2_answer:2 k2_terminal:2 k2_broadcast:2 k2_inner:2 k2_reason:2 k2_denoise:2 k2_both:2 k2:2)

method_flag() {
  case "$1" in
    direct) echo "direct" ;;
    k2_sft) echo "fixed_sft" ;;
    k1|k2) echo "state_measured" ;;
    k2_answer) echo "answer_only" ;;
    k2_terminal) echo "terminal_critic" ;;
    k2_broadcast) echo "broadcast" ;;
    k2_inner) echo "inner_step" ;;
    k2_reason) echo "reason_stop" ;;
    k2_denoise) echo "denoise_stop" ;;
    k2_both) echo "both_stops" ;;
  esac
}

jobs=()
for s in 0 1 2; do
  for mk in "${METHODS[@]}"; do
    m="${mk%%:*}"
    k="${mk##*:}"
    jobs+=("$s $m $(method_flag "$m") $k")
  done
done

for g in 4 5 6 7; do
  (
    i=0
    for j in "${jobs[@]}"; do
      if (( i % 4 == g - 4 )); then
        set -- $j
        seed="$1"; name="$2"; meth="$3"; kmax="$4"
        CUDA_VISIBLE_DEVICES="$g" "$PY" -m lucid.clevr_train "${COMMON[@]}" \
          --seed "$seed" --method "$meth" --k-max "$kmax" \
          --out-dir "$OUT/s${seed}_${name}" > "$OUT/s${seed}_${name}.log" 2>&1
      fi
      i=$((i + 1))
    done
  ) &
done
wait
