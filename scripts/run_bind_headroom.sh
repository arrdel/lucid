#!/bin/bash
# K=1 vs K=2 on two-hop binding. One object read per reasoning state.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
DATA="${DATA:-$ROOT/data/CLEVR_v1.0}"
OUT="${OUT:-$ROOT/runs/bind_headroom}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$OUT"
for f in "$DATA/cdr_bind/train_8000.pt" "$DATA/cdr_bind/val_1000.pt"; do
  [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }
done
COMMON=(--root "$DATA" --mode bind --backbone pixels --train-limit 8000 --val-limit 1000 --steps 2500 --pretrain-steps 800 --batch-size 64)
run() {
  local gpu="$1" name="$2"
  shift 2
  echo "gpu $gpu $name"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m cdr.clevr_train "${COMMON[@]}" \
    --out-dir "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "done $name"
}
run 0 direct --method direct --k-max 1 &
run 1 k1 --method state_measured --k-max 1 &
run 2 k2 --method state_measured --k-max 2 &
run 3 k2_broadcast --method broadcast --k-max 2 &
run 4 k2_terminal --method terminal_critic --k-max 2 &
run 5 k2_answer --method answer_only --k-max 2 &
run 6 k2_sft --method fixed_sft --k-max 2 &
run 7 k2_both --method both_stops --k-max 2 &
wait
"$PY" - <<PY
import json
from pathlib import Path
root = Path("$OUT")
order = ["direct", "k1", "k2", "k2_broadcast", "k2_terminal", "k2_answer", "k2_sft", "k2_both"]
by = {p.parent.name: json.loads(p.read_text()) for p in root.glob("*/result.json")}
(root / "summary.json").write_text(json.dumps([by[n] | {"name": n} for n in order if n in by], indent=2) + "\n")
print(f"{'name':<16} {'acc':>8} {'se':>8} {'cost':>8}")
for name in order:
    row = by.get(name)
    if row:
        print(f"{name:<16} {row['accuracy']:8.3f} {row['val_se']:8.3f} {row['mean_cost']:8.2f}")
PY
