#!/bin/bash
# K=1/2/3 headroom using an existing CLIP cache. Does not rebuild CLEVR.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
DATA="${DATA:-$ROOT/data/CLEVR_v1.0}"
OUT="${OUT:-$ROOT/runs/k_headroom}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
for f in "$DATA/cdr_clip/compose_train_4000.pt" "$DATA/cdr_clip/compose_val_500.pt"; do
  if [[ ! -f "$f" ]]; then
    echo "missing $f" >&2
    exit 1
  fi
done
STEPS="${STEPS:-1200}"
PRETRAIN="${PRETRAIN:-200}"
COMMON=(--root "$DATA" --train-limit 4000 --val-limit 500 --steps "$STEPS" --pretrain-steps "$PRETRAIN" --batch-size 32 --mode compose --backbone clip)
run() {
  local gpu="$1"
  local name="$2"
  shift 2
  echo "gpu $gpu $name"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m cdr.clevr_train "${COMMON[@]}" \
    --out-dir "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "done $name"
}
run 0 direct --method direct --k-max 1 &
run 1 thoughts1 --method latent_ar --thoughts 1 &
run 2 thoughts2 --method latent_ar --thoughts 2 &
run 3 thoughts3 --method latent_ar --thoughts 3 &
run 4 k1 --method state_measured --k-max 1 &
run 5 k2 --method state_measured --k-max 2 &
run 6 k3 --method state_measured --k-max 3 &
run 7 broadcast_k2 --method broadcast --k-max 2 &
wait
"$PY" - <<PY
import json
from pathlib import Path
root = Path("$OUT")
order = ["direct", "thoughts1", "thoughts2", "thoughts3", "k1", "k2", "k3", "broadcast_k2"]
by = {p.parent.name: json.loads(p.read_text()) for p in root.glob("*/result.json")}
(root / "summary.json").write_text(json.dumps([by[name] | {"name": name} for name in order if name in by], indent=2) + "\n")
print(f"{'name':<16} {'acc':>8} {'se':>8} {'cost':>8} {'majority':>8}")
for name in order:
    row = by.get(name)
    if row is None:
        continue
    print(f"{name:<16} {row['accuracy']:8.3f} {row['val_se']:8.3f} {row['mean_cost']:8.2f} {row['majority']:8.3f}")
PY
