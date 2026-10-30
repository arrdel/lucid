#!/usr/bin/env bash
# Train all interpretability variants on GPUs 4-7.
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/.cache/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="${PY:-${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin/python}"
jobs=()
for s in 0 1 2; do for v in M1_one_state M2_answer_only M3_step_supervised M4_bypass M5_soft_read; do jobs+=("$v $s"); done; done
for g in 4 5 6 7; do
  (
    i=0
    for j in "${jobs[@]}"; do
      if (( i % 4 == g - 4 )); then
        set -- $j
        CUDA_VISIBLE_DEVICES=$g $PY -m cdr.interp.train --variant $1 --seed $2 > runs/interp/logs/$1_s$2.log 2>&1
      fi
      i=$((i+1))
    done
  ) &
done
wait
