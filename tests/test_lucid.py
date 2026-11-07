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


def _synthetic_cogent_raw(n: int = 240, seed: int = 0) -> dict[str, torch.Tensor]:
    """In-repo synthetic binding dataset so CoGenT tests run without external CLEVR files."""
    from cdr.bind_data import FEAT_DIM as B_FEAT, N_OBJECTS as B_OBJ, QUESTION_DIM as B_Q, SIDE_DIM as B_SIDE

    g = torch.Generator().manual_seed(seed)
    scene = torch.zeros(n, B_OBJ, B_FEAT)
    question = torch.zeros(n, B_Q)
    # Assign distinct colors 0 and 1 to slots 0 and 1
    scene[:, 0, 0] = 1.0
    scene[:, 0, 8] = 1.0
    scene[:, 0, -1] = 1.0
    scene[:, 1, 1] = 1.0
    scene[:, 1, 9] = 1.0
    scene[:, 1, -1] = 1.0
    question[:, 0] = 1.0
    question[:, 8 + 1] = 1.0
    answer = torch.randint(0, 2, (n,), generator=g)
    return {
        "scene": scene,
        "question": question,
        "answer": answer,
        "relation": torch.full((n,), 2, dtype=torch.long),
        "unrelated": torch.zeros(n, dtype=torch.long),
        "side": torch.zeros(n, B_SIDE),
    }


def test_cogent_splits_invert_single_object_shortcut():
    from cdr.cogent_gen import apply_cogent_layout, evaluate_single_object_shortcut

    raw = _synthetic_cogent_raw(n=240, seed=0)
    val_iid = apply_cogent_layout(raw, bias_prob=0.85, ood=False, split_seed=20)
    val_ood = apply_cogent_layout(raw, bias_prob=0.85, ood=True, split_seed=30)

    iid_dict = {"scene": val_iid.scene, "question": val_iid.question, "answer": val_iid.answer}
    ood_dict = {"scene": val_ood.scene, "question": val_ood.question, "answer": val_ood.answer}
    ceil_iid = shortcut_ceiling(iid_dict)
    ceil_ood = shortcut_ceiling(ood_dict, reference=iid_dict)
    sc = evaluate_single_object_shortcut(val_iid, val_ood)

    # 1. Best-sign ceiling (scanning both signs +1 and -1) stays ~0.85 on both splits
    assert ceil_iid["x_A_only"] > 0.80
    assert ceil_ood["x_A_only"] > 0.80
    assert abs(sc["best_sign_ood_shortcut"] - ceil_ood["x_A_only"]) < 1e-6

    # 2. Fixed-sign shortcut (threshold and sign fit on IID Condition A) achieves >0.80 on IID
    #    but collapses below 0.25 on OOD Condition B where the single-object bias is inverted.
    assert sc["iid_shortcut_acc"] > 0.80
    assert sc["iid_fixed_sign_ood_shortcut"] < 0.25
    assert ceil_ood["x_A_only_ref_sign"] < 0.25
    assert abs(ceil_ood["x_A_only_ref_sign"] - sc["iid_fixed_sign_ood_shortcut"]) < 1e-6


def test_3hop_and_cogent_result_schema_completeness():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    required = {
        "method",
        "mode",
        "backbone",
        "seed",
        "steps",
        "k_max",
        "accuracy",
        "mean_cost",
        "majority",
        "n_val",
        "val_se",
        "git_sha",
        "device",
    }
    for suite in ("cogent_gen", "lucid_3hop", "cogent_full_60k", "lucid_3hop_full_60k"):
        suite_dir = root / "runs" / suite
        if not suite_dir.exists():
            continue
        for r_path in sorted(suite_dir.glob("s*/result.json")):
            row = json.loads(r_path.read_text())
            missing = required - set(row.keys())
            assert not missing, f"{r_path} missing required schema keys: {missing}"
            assert row["git_sha"] != "unknown" and len(str(row["git_sha"])) >= 7
            assert row["val_se"] >= 0.0


def test_gpu_queue_reservation_gate():
    from cdr.gpu_queue import DEFAULT_RESERVATION_START, reservation_start_epoch, run_daemon

    assert DEFAULT_RESERVATION_START == "2026-11-01 00:00:00"
    assert reservation_start_epoch("2026-11-01 00:00:00") > reservation_start_epoch("2026-10-30 00:00:00")
    # Calling run_daemon with a future reservation timestamp must return immediately without touching GPUs
    run_daemon([0, 1, 2, 3, 4, 5, 6, 7], 4500, 1, 5.0, not_before="2099-11-01 00:00:00", force_now=False)
