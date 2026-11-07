#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin/python}"
export TMPDIR="$ROOT/.cache/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=":4096:8"

OUT_COGENT="$ROOT/runs/cogent_gen"
OUT_3HOP="$ROOT/runs/lucid_3hop"
mkdir -p "$OUT_COGENT" "$OUT_3HOP" "$TMPDIR"

run_if_missing() {
  local gpu="$1" out="$2"
  shift 2
  if [[ -f "$out/result.json" ]]; then
    echo "skip $out (already exists)"
    return 0
  fi
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$@" --out-dir "$out" > "$out.log" 2>&1
  if [[ ! -f "$out/result.json" ]]; then
    echo "ERROR: $out/result.json missing after run" >&2
    return 1
  fi
  echo "done $out"
}

wait_pids() {
  local rc=0
  local pid
  for pid in "$@"; do
    wait "$pid" || rc=$?
  done
  return "$rc"
}

echo "=== Phase 1: CoGenT / OOD Shortcut-Breaking Generalization (GPUs 0-3) ==="
for seed in 0 1 2 3 4; do
  echo "--- CoGenT seed $seed batch 1 ---"
  pids=()
  run_if_missing 0 "$OUT_COGENT/s${seed}_k1" -m cdr.cogent_gen --method k1 --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 1 "$OUT_COGENT/s${seed}_k2" -m cdr.cogent_gen --method k2 --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 2 "$OUT_COGENT/s${seed}_k2_broadcast" -m cdr.cogent_gen --method k2_broadcast --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 3 "$OUT_COGENT/s${seed}_k2_terminal" -m cdr.cogent_gen --method k2_terminal --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  wait_pids "${pids[@]}"
  echo "--- CoGenT seed $seed batch 2 ---"
  pids=()
  run_if_missing 0 "$OUT_COGENT/s${seed}_k2_answer" -m cdr.cogent_gen --method k2_answer --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 2 "$OUT_COGENT/s${seed}_k2_both" -m cdr.cogent_gen --method k2_both --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  wait_pids "${pids[@]}"
done

echo "=== Phase 2: LUCID 3-Hop Relational Chain K=3 (GPUs 0-3) ==="
for seed in 0 1 2 3 4; do
  echo "--- 3-Hop seed $seed batch 1 ---"
  pids=()
  run_if_missing 0 "$OUT_3HOP/s${seed}_k1_state_measured" -m cdr.lucid_3hop --method k1_state_measured --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 1 "$OUT_3HOP/s${seed}_k2_state_measured" -m cdr.lucid_3hop --method k2_state_measured --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 2 "$OUT_3HOP/s${seed}_k3_state_measured" -m cdr.lucid_3hop --method k3_state_measured --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 3 "$OUT_3HOP/s${seed}_k3_broadcast" -m cdr.lucid_3hop --method k3_broadcast --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  wait_pids "${pids[@]}"
  echo "--- 3-Hop seed $seed batch 2 ---"
  pids=()
  run_if_missing 0 "$OUT_3HOP/s${seed}_k3_terminal" -m cdr.lucid_3hop --method k3_terminal --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 2 "$OUT_3HOP/s${seed}_k3_answer_only" -m cdr.lucid_3hop --method k3_answer_only --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  run_if_missing 3 "$OUT_3HOP/s${seed}_k3_both_stops" -m cdr.lucid_3hop --method k3_both_stops --seed "$seed" --steps 1000 --pretrain-steps 400 & pids+=("$!")
  wait_pids "${pids[@]}"
done

"$PY" "$ROOT/scripts/summarize_lucid_suites.py"
echo "ALL_SUITES_DONE"
