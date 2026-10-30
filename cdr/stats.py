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
from cdr.clip_bind import CLIPBindCfg, CLIPBindData, CLIPBindPolicy, cache_path as clip_cache_path, rollout_clip
from cdr.config import Config
from cdr.model import CDRModel
from cdr.rollout import sample_trajectory
from cdr.tasks import Batch

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(hits_a: np.ndarray, hits_b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap over validation examples (averaged across seeds first)."""
    rng = np.random.default_rng(seed)
    diff_per_example = hits_a - hits_b
    n = diff_per_example.shape[0]
    obs = float(diff_per_example.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_per_example[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_val = float(2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean()))
    return {
        "mean_a": float(hits_a.mean()),
        "mean_b": float(hits_b.mean()),
        "delta": obs,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
    }


@torch.no_grad()
def _bind_seed_hits(method_dir: str, device: torch.device) -> np.ndarray:
    val_ds = BindSet(bind_cache_path(ROOT / "data/CLEVR_v1.0", "val", 1000))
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
    for s in (0, 1, 2):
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
    return np.mean(seed_hits, axis=0)


def compute_all_significance(device: torch.device) -> dict[str, dict]:
    out: dict[str, dict] = {"bind_2hop_paired_bootstrap": {}, "causal_selectivity_gap": {}}
    hits = {
        m: _bind_seed_hits(m, device)
        for m in ("k2", "k2_denoise", "k2_reason", "k2_both", "k2_inner", "k2_broadcast", "k2_terminal", "k2_answer", "k1")
    }
    for ref in ("k2_broadcast", "k2_terminal", "k2_answer", "k1"):
        out["bind_2hop_paired_bootstrap"][f"k2_vs_{ref}"] = paired_bootstrap(hits["k2"], hits[ref])
        out["bind_2hop_paired_bootstrap"][f"k2_denoise_vs_{ref}"] = paired_bootstrap(hits["k2_denoise"], hits[ref])
        out["bind_2hop_paired_bootstrap"][f"k2_both_vs_{ref}"] = paired_bootstrap(hits["k2_both"], hits[ref])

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
