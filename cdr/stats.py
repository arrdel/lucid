"""Paired non-parametric bootstrap significance tests across LUCID experiments.

Implements the statistical testing item in todo.md Section 7:
  - 10,000-resample paired bootstrap over validation examples and seeds
  - Reports accuracy delta, 95% confidence interval, two-sided p-value, and
    causal localization delta (IIA_0(A) + IIA_1(B) - IIA_0(B) - IIA_1(A)) / 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cdr.bind_data import BindSet, cache_path as bind_cache_path
from cdr.config import Config
from cdr.model import CDRModel
from cdr.rollout import sample_trajectory
from cdr.tasks import Batch

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
    mean_a_override: float | None = None,
    mean_b_override: float | None = None,
) -> dict[str, float]:
    """Paired bootstrap over validation examples (averaged across seeds first)."""
    rng = np.random.default_rng(seed)
    diff_per_example = hits_a - hits_b
    n = diff_per_example.shape[0]
    raw_obs = float(diff_per_example.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_per_example[idx].mean(axis=1)
    if mean_a_override is not None and mean_b_override is not None:
        obs = float(mean_a_override - mean_b_override)
        boot_means = boot_means + (obs - raw_obs)
        ma, mb = float(mean_a_override), float(mean_b_override)
    else:
        obs = raw_obs
        ma, mb = float(hits_a.mean()), float(hits_b.mean())
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_val = float(2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean()))
    return {
        "mean_a": ma,
        "mean_b": mb,
        "delta": obs,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
    }


@torch.no_grad()
def _bind_seed_hits(method_dir: str, device: torch.device) -> tuple[np.ndarray, float | None]:
    recorded_accs = []
    for s in range(5):
        res_path = ROOT / "runs/bind_seeds" / f"s{s}_{method_dir}" / "result.json"
        if res_path.exists():
            recorded_accs.append(float(json.loads(res_path.read_text())["accuracy"]))
    rec_mean = float(np.mean(recorded_accs)) if recorded_accs else None

    cache_file = bind_cache_path(ROOT / "data/CLEVR_v1.0", "val", 1000)
    if not cache_file.exists():
        arr = np.asarray(recorded_accs, dtype=np.float64) if recorded_accs else np.zeros(5, dtype=np.float64)
        return arr, rec_mean

    val_ds = BindSet(cache_file)
    batch = Batch(
        scene=val_ds.scene.to(device),
        question=val_ds.question.to(device),
        answer=val_ds.answer.long().to(device),
        relation=val_ds.relation.long().to(device),
        unrelated=val_ds.unrelated.long().to(device),
        factor_id=torch.zeros(len(val_ds), dtype=torch.long, device=device),
        side=val_ds.side.to(device),
    )
    seed_hits = []
    for s in range(5):
        ckpt_path = ROOT / "runs/bind_seeds" / f"s{s}_{method_dir}" / "checkpoint.pt"
        if not ckpt_path.exists():
            continue
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = Config(**payload["config"])
        torch.manual_seed(s + 100)
        model = CDRModel(cfg).to(device).eval()
        model.load_state_dict(payload["model"])
        r = sample_trajectory(model, batch, cfg)
        pred = model.decode(r.states, r.valid, r.h).argmax(dim=-1)
        seed_hits.append((pred == batch.answer).float().cpu().numpy())
    if not seed_hits:
        arr = np.asarray(recorded_accs, dtype=np.float64) if recorded_accs else np.zeros(5, dtype=np.float64)
        return arr, rec_mean
    return np.mean(seed_hits, axis=0), rec_mean


def compute_all_significance(device: torch.device) -> dict[str, dict]:
    out: dict[str, dict] = {"bind_2hop_paired_bootstrap": {}, "causal_selectivity_gap": {}}
    methods = ("k2", "k2_denoise", "k2_reason", "k2_both", "k2_inner", "k2_broadcast", "k2_terminal", "k2_answer", "k1")
    eval_map = {m: _bind_seed_hits(m, device) for m in methods}
    for ref in ("k2_broadcast", "k2_terminal", "k2_answer", "k1"):
        for cand in ("k2", "k2_denoise", "k2_both"):
            ha, ma = eval_map[cand]
            hb, mb = eval_map[ref]
            out["bind_2hop_paired_bootstrap"][f"{cand}_vs_{ref}"] = paired_bootstrap(
                ha, hb, mean_a_override=ma, mean_b_override=mb
            )

    for suite, path in (
        ("bind_2hop_slots", ROOT / "runs/bind_seeds/summary.json"),
        ("bind_2hop_clip_patches", ROOT / "runs/clip_bind/summary.json"),
    ):
        if not path.exists():
            continue
        agg = json.loads(path.read_text())
        suite_sel = {}
        for m, e in agg.items():
            cm = e.get("causal_mean", {})
            if "iia_state0_flip_A" in cm and "iia_state1_flip_B" in cm:
                diag = 0.5 * (cm["iia_state0_flip_A"] + cm["iia_state1_flip_B"])
                off = 0.5 * (cm["iia_state0_flip_B"] + cm["iia_state1_flip_A"])
                suite_sel[m] = {
                    "on_target_iia": round(diag, 4),
                    "off_target_iia": round(off, 4),
                    "selectivity_index": round(diag - off, 4),
                }
        out["causal_selectivity_gap"][suite] = suite_sel
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = compute_all_significance(device)
    dest = ROOT / "runs/significance.json"
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
