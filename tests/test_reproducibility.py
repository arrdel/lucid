"""Reproducibility, determinism, result schema, and checkpoint-resume tests (Issue #6)."""

from __future__ import annotations

import json
import tempfile
from argparse import Namespace
from pathlib import Path

import torch

from cdr.cli import cmd_smoke
from cdr.config import Config
from cdr.train import current_git_sha, load_checkpoint, seed_everything, train


def test_deterministic_smoke_run_and_result_schema():
    with tempfile.TemporaryDirectory() as tmp:
        d1 = Path(tmp) / "run1"
        d2 = Path(tmp) / "run2"
        cmd_smoke(Namespace(out_dir=str(d1)))
        cmd_smoke(Namespace(out_dir=str(d2)))

        assert torch.are_deterministic_algorithms_enabled()
        if hasattr(torch.backends, "cudnn"):
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False

        r1 = json.loads((d1 / "result.json").read_text())
        r2 = json.loads((d2 / "result.json").read_text())
        for key in ("method", "backbone", "mode", "seed", "steps", "accuracy", "mean_cost", "majority", "val_se", "git_sha", "device"):
            assert key in r1, f"missing {key} in result.json"
        assert r1["git_sha"] != "unknown" and len(r1["git_sha"]) >= 7
        assert r1["git_sha"] == current_git_sha()
        assert r1["seed"] == 0
        assert r1["val_se"] >= 0.0
        assert r1["accuracy"] == r2["accuracy"]
        assert r1["mean_cost"] == r2["mean_cost"]

        m1, _, _, _, _ = load_checkpoint(d1 / "checkpoint.pt", torch.device("cpu"))
        m2, _, _, _, _ = load_checkpoint(d2 / "checkpoint.pt", torch.device("cpu"))
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.allclose(p1, p2, atol=1e-7)


def test_checkpoint_resume_preserves_reference_and_continues_identically():
    with tempfile.TemporaryDirectory() as tmp:
        full_dir = Path(tmp) / "full"
        part_dir = Path(tmp) / "part"

        cfg_full = Config(
            task="spatial",
            seed=42,
            pretrain_steps=2,
            steps=4,
            batch_size=4,
            group_size=2,
            hidden=32,
            slot_dim=8,
            k_max=2,
            t_max=2,
            log_every=1,
            out_dir=str(full_dir),
        )
        train(cfg_full, torch.device("cpu"))
        m_full, _, _, meta_full, _ = load_checkpoint(full_dir / "checkpoint.pt", torch.device("cpu"))
        assert meta_full["step"] == 4
        assert m_full.reference is not None
        for p in m_full.reference.parameters():
            assert not p.requires_grad

        # Train first 2 RL steps, save checkpoint, then resume for remaining 2 RL steps
        cfg_part = Config(**{**cfg_full.__dict__, "out_dir": str(part_dir)})
        train(cfg_part, torch.device("cpu"), stop_after_rl_step=2)
        m_mid, _, _, meta_mid, _ = load_checkpoint(part_dir / "checkpoint.pt", torch.device("cpu"))
        assert meta_mid["step"] == 2
        assert m_mid.reference is not None
        for p1, p2 in zip(m_full.reference.parameters(), m_mid.reference.parameters()):
            assert torch.allclose(p1, p2, atol=1e-7)

        train(cfg_part, torch.device("cpu"), resume_from=part_dir / "checkpoint.pt")
        m_resumed, _, _, meta_resumed, _ = load_checkpoint(part_dir / "checkpoint.pt", torch.device("cpu"))
        assert meta_resumed["step"] == 4
        assert m_resumed.reference is not None
        for p1, p2 in zip(m_full.parameters(), m_resumed.parameters()):
            assert torch.allclose(p1, p2, atol=1e-6)
        seed_everything(0)
