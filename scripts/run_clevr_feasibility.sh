#!/bin/bash
# One method per A6000. answer_only starts after direct, on the same GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin/python}"
DATA="${DATA:-$ROOT/data/CLEVR_v1.0}"
OUT="${OUT:-$ROOT/runs/clevr_feasibility}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
"$PY" - <<PY
from cdr.clevr_data import build_slim
root = "$DATA"
for split in ("train", "val"):
    path = build_slim(root, split)
    print("slim", path)
PY
MODE="${MODE:-spatial}"
BACKBONE="${BACKBONE:-pixels}"
if [[ "$BACKBONE" == "clip" ]]; then
  STEPS="${STEPS:-400}"
  PRETRAIN="${PRETRAIN:-100}"
else
  STEPS="${STEPS:-300}"
  PRETRAIN="${PRETRAIN:-80}"
fi
if [[ "$BACKBONE" == "clip" ]]; then
  CUDA_VISIBLE_DEVICES=0 HF_HOME="$ROOT/.cache/hf" "$PY" - <<PY
from cdr.clip_cache import build_clip_cache
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
root = "$DATA"
mode = "$MODE"
for split, limit in (("train", 4000), ("val", 500)):
    path = build_clip_cache(root, split, mode, limit, device)
    print("clip cache", path)
PY
fi
COMMON=(--root "$DATA" --train-limit 4000 --val-limit 500 --steps "$STEPS" --pretrain-steps "$PRETRAIN" --batch-size 32 --mode "$MODE" --backbone "$BACKBONE")
run() {
  local gpu="$1"
  local method="$2"
  echo "gpu $gpu method $method"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m cdr.clevr_train "${COMMON[@]}" \
    --method "$method" --out-dir "$OUT/$method" > "$OUT/$method.log" 2>&1
  echo "done $method"
}
(run 0 direct && run 0 answer_only) &
run 1 discrete &
run 2 latent_ar &
run 3 fixed_sft &
run 4 broadcast &
run 5 terminal_critic &
run 6 state_measured &
run 7 both_stops &
wait
"$PY" - <<PY
import json
from pathlib import Path
root = Path("$OUT")
rows = []
for path in sorted(root.glob("*/result.json")):
    rows.append(json.loads(path.read_text()))
rows.sort(key=lambda row: row["method"])
(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(f"{'method':<22} {'acc':>8} {'cost':>8} {'majority':>8}")
for row in rows:
    print(f"{row['method']:<22} {row['accuracy']:8.3f} {row['mean_cost']:8.2f} {row['majority']:8.3f}")
PY
