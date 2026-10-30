"""Unit tests for LUCID 3-hop relational chain and CoGenT-style OOD generalization modules."""

from __future__ import annotations

import torch

from cdr.cogent_gen import build_cogent_splits
from cdr.interp.data import shortcut_ceiling
from cdr.lucid_3hop import (
    FEAT_DIM,
    N_OBJECTS,
    N_SHAPES,
    QUESTION_DIM,
    X_IDX,
    Lucid3HopConfig,
    Lucid3HopModel,
    build_3hop_twins,
    evaluate_3hop,
    pretrain_3hop_step,
    rl_3hop_step,
)


def _synthetic_3hop_batch(bsz: int = 8) -> dict[str, torch.Tensor]:
    scene = torch.zeros(bsz, N_OBJECTS, FEAT_DIM)
    # Slot 0: color 0 (gray), shape 0 (cube), x = 0.25
    scene[:, 0, 0] = 1.0
    scene[:, 0, 8 + 0] = 1.0
    scene[:, 0, X_IDX] = 0.25
    scene[:, 0, -1] = 1.0
    # Slot 1: color 1 (red), shape 1 (sphere), x = 0.55 (right of slot 0)
    scene[:, 1, 1] = 1.0
    scene[:, 1, 8 + 1] = 1.0
    scene[:, 1, X_IDX] = 0.55
    scene[:, 1, -1] = 1.0
    # Slot 2: color 2 (blue), shape 2 (cylinder), x = 0.85 (further right)
    scene[:, 2, 2] = 1.0
    scene[:, 2, 8 + 2] = 1.0
    scene[:, 2, X_IDX] = 0.85
    scene[:, 2, -1] = 1.0

    question = torch.zeros(bsz, QUESTION_DIM)
    question[:, 0] = 1.0  # anchor color = 0
    question[:, 8 + 1] = 1.0  # relation = right (1)

    return {
        "scene": scene,
        "question": question,
        "answer": torch.ones(bsz, dtype=torch.long),  # shape of slot 1 is 1 (sphere)
        "slot_a": torch.zeros(bsz, dtype=torch.long),
        "slot_b": torch.ones(bsz, dtype=torch.long),
        "color_a": torch.zeros(bsz, dtype=torch.long),
        "shape_a": torch.zeros(bsz, dtype=torch.long),
        "color_b": torch.ones(bsz, dtype=torch.long),
        "shape_b": torch.ones(bsz, dtype=torch.long),
        "rel_dir": torch.ones(bsz, dtype=torch.long),
    }


def test_lucid_3hop_rollout_probes_and_twins():
    cfg = Lucid3HopConfig(
        k_max=3,
        t_max=3,
        slot_dim=16,
        hidden=32,
        batch_size=8,
        group_size=2,
        stop="both",
    )
    model = Lucid3HopModel(cfg)
    batch = _synthetic_3hop_batch(8)

    loss_pre = pretrain_3hop_step(model, batch, cfg)
    assert torch.isfinite(loss_pre)

    model.freeze_reference()
    stats = rl_3hop_step(model, batch, cfg)
    assert torch.isfinite(stats["loss"])

    tw = build_3hop_twins(batch, seed=0)
    assert set(tw.keys()) == {"flip_anchor", "flip_neighbor", "flip_shape", "stay", "move_other"}
    assert torch.all(tw["flip_shape"]["answer"] != batch["answer"])
    assert torch.all(tw["stay"]["answer"] == batch["answer"])

    ev = evaluate_3hop(model, batch, cfg, seed=0)
    assert "iia_state0_flip_anchor" in ev["causal"]
    assert "iia_state1_flip_neighbor" in ev["causal"]
    assert "iia_state2_flip_shape" in ev["causal"]
    assert len(ev["causal"]["sample_interpretation"]) == 3
    assert len(ev["causal"]["probe_trace"]["probe_shape_b"]) == cfg.t_max + 1


def test_cogent_splits_invert_single_object_shortcut():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "CLEVR_v1.0"
    if not (root / "cdr_bind" / "val_1000.pt").exists():
        return
    splits = build_cogent_splits(root, n_train=8000, n_val=1000, bias_prob=0.85, seed=0)
    ceil_iid = shortcut_ceiling(
        {
            "scene": splits["val_iid"].scene,
            "question": splits["val_iid"].question,
            "answer": splits["val_iid"].answer,
        }
    )
    ceil_ood = shortcut_ceiling(
        {
            "scene": splits["val_ood"].scene,
            "question": splits["val_ood"].question,
            "answer": splits["val_ood"].answer,
        }
    )
    # In Condition A (IID), single-object threshold achieves ~0.85+; on Condition B (OOD), it drops sharply
    assert ceil_iid["x_A_only"] > 0.80
    assert ceil_ood["x_A_only"] < 0.65
