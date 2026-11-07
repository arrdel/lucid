"""Supervised warm start, then policy optimization under a chosen credit rule."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cdr.config import Config
from cdr.model import CDRModel
from cdr.optimize import advantages, policy_loss, state_measurements, supervised_losses
from cdr.rollout import sample_trajectory, transition_log_prob
from cdr.tasks import Batch, sample_batch

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Set random, NumPy, PyTorch, and CUDA deterministic flags."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def current_git_sha() -> str:
    """Return the short git commit SHA of the repository."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sha or "unknown"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def device_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        return torch.cuda.get_device_name(idx)
    return device.type


def save_checkpoint(
    path: str | Path,
    model: CDRModel,
    opt: torch.optim.Optimizer | None,
    cfg: Config,
    generator: torch.Generator | None = None,
    step: int = 0,
    phase: str = "rl",
) -> None:
    """Save model, frozen reference model, optimizer, config, and RNG states."""
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "reference": model.reference.state_dict() if model.reference is not None else None,
        "optimizer": opt.state_dict() if opt is not None else None,
        "config": asdict(cfg),
        "step": int(step),
        "phase": str(phase),
        "git_sha": current_git_sha(),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "generator": generator.get_state() if generator is not None else None,
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
    resume_rng: bool = False,
) -> tuple[CDRModel, torch.optim.Optimizer, Config, dict[str, Any], torch.Generator]:
    """Reload model, reference model, optimizer, config, and (optionally) RNG states."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**payload["config"])
    model = CDRModel(cfg).to(device)
    model.load_state_dict(payload["model"])
    if payload.get("reference") is not None:
        model.freeze_reference()
        assert model.reference is not None
        model.reference.load_state_dict(payload["reference"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if payload.get("optimizer") is not None:
        opt.load_state_dict(payload["optimizer"])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed)
    rng = payload.get("rng")
    if resume_rng and isinstance(rng, dict):
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda"):
            cuda_states = [s.cpu() for s in rng["cuda"]]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        if rng.get("generator") is not None:
            generator.set_state(rng["generator"].cpu())
    meta = {
        "step": int(payload.get("step", 0)),
        "phase": str(payload.get("phase", "rl")),
        "git_sha": str(payload.get("git_sha", current_git_sha())),
    }
    return model, opt, cfg, meta, generator


def expand_group(batch: Batch, group_size: int) -> Batch:
    def rep(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.repeat_interleave(group_size, dim=0)

    return Batch(
        scene=rep(batch.scene),
        question=rep(batch.question),
        answer=rep(batch.answer),
        relation=rep(batch.relation),
        unrelated=rep(batch.unrelated),
        factor_id=rep(batch.factor_id),
        side=None if batch.side is None else rep(batch.side),
    )


def pretrain_step(model: CDRModel, batch: Batch, cfg: Config) -> torch.Tensor:
    tokens, h = model.encode(batch.scene, batch.question)
    latent = torch.randn(
        batch.scene.shape[0], cfg.n_slots, cfg.slot_dim, device=batch.scene.device
    )
    t = torch.full((batch.scene.shape[0],), cfg.t_max, dtype=torch.long, device=batch.scene.device)
    prefix = torch.zeros(batch.scene.shape[0], cfg.slot_dim, device=batch.scene.device)
    mean, _ = model.transition_mean(latent, t, tokens, h, prefix, 0)
    target = model.state_ground_target(batch.scene, batch.question, batch.side, 0).detach()
    align = F.mse_loss(mean.mean(dim=1), target)
    states = mean.detach()[:, None, :, :]
    valid = torch.ones(batch.scene.shape[0], 1, dtype=torch.bool, device=batch.scene.device)
    logits = model.decode(states, valid, h)
    answer = F.cross_entropy(logits, batch.answer)
    struct_target = model.state_struct_target(batch.scene, batch.question, batch.relation, 0)
    struct = F.cross_entropy(model.struct_logits(mean.detach()), struct_target)
    loss = align + answer + struct
    if model.cfg.one_object:
        loss = loss + model.pointer_loss(batch.scene, batch.question, 0)
    return loss


def _state_verifier_loss(model: CDRModel, rollout, batch: Batch, cfg: Config) -> torch.Tensor:
    """Differentiable per-state grounding and pointer verifier measurements when enabled."""
    if cfg.credit not in ("state_measured", "inner_step"):
        return torch.zeros((), device=batch.scene.device)
    if cfg.lambda_ground <= 0.0 and cfg.lambda_struct <= 0.0:
        return torch.zeros((), device=batch.scene.device)
    tokens, h = model.encode(batch.scene, batch.question)
    bsz = batch.scene.shape[0]
    total = torch.zeros((), device=batch.scene.device)
    states = []
    for k in range(cfg.k_max):
        latent = rollout.z_in[:, k, 0]
        prefix = (
            torch.stack(states, dim=1).mean(dim=(1, 2)).detach()
            if states
            else torch.zeros(bsz, cfg.slot_dim, device=batch.scene.device)
        )
        for s in range(cfg.t_max):
            t = torch.full((bsz,), cfg.t_max - s, dtype=torch.long, device=batch.scene.device)
            mean, _ = model.transition_mean(latent, t, tokens, h, prefix, k)
            latent = mean
        states.append(latent)
        if cfg.lambda_ground > 0.0:
            tgt = model.state_ground_target(batch.scene, batch.question, batch.side, k).detach()
            total = total + cfg.lambda_ground * F.mse_loss(latent.mean(dim=1), tgt)
            if model.cfg.one_object:
                total = total + cfg.lambda_ground * model.pointer_loss(batch.scene, batch.question, k)
    full_states = torch.stack([s.detach() for s in states], dim=1)
    full_valid = torch.ones(bsz, cfg.k_max, dtype=torch.bool, device=batch.scene.device)
    total = total + F.cross_entropy(model.decode(full_states, full_valid, h), batch.answer)
    if cfg.stop in ("reason", "both") and cfg.k_max > 1:
        v1 = torch.zeros_like(full_valid)
        v1[:, 0] = True
        with torch.no_grad():
            l1 = model.decode(full_states, v1, h)
            p1 = l1.softmax(dim=-1)
            can_stop = ((p1.max(dim=-1).values > 0.88) & (p1.argmax(dim=-1) == batch.answer)).float()
        r_logit = model.reason_logit(full_states, v1, h.detach())
        total = total + 0.2 * F.binary_cross_entropy_with_logits(r_logit, can_stop)
    if cfg.stop in ("denoise", "both") and cfg.t_max > 1:
        for k in range(cfg.k_max):
            prefix = (
                full_states[:, :k].mean(dim=(1, 2))
                if k > 0
                else torch.zeros(bsz, cfg.slot_dim, device=batch.scene.device)
            )
            tgt = model.state_ground_target(batch.scene, batch.question, batch.side, k).detach()
            for step in range(1, cfg.t_max):
                t_now = torch.full((bsz,), cfg.t_max - step, dtype=torch.long, device=batch.scene.device)
                zin = rollout.z_in[:, k, step].detach()
                with torch.no_grad():
                    cos = F.cosine_similarity(zin.mean(dim=1), tgt, dim=-1)
                    halt_tgt = ((step == cfg.t_max - 1) & (cos > 0.75)).float()
                d_logit = model.denoise_logit(zin, t_now, h.detach(), prefix)
                total = total + 0.1 * F.binary_cross_entropy_with_logits(d_logit, halt_tgt)
    return total


def rl_step(model: CDRModel, batch: Batch, cfg: Config) -> dict[str, float]:
    grouped = expand_group(batch, cfg.group_size)
    rollout = sample_trajectory(model, grouped, cfg)
    rewards = state_measurements(model, rollout, grouped, cfg)
    adv, target, _ = advantages(model, rollout, grouped, rewards, cfg)
    with torch.no_grad():
        old_log_prob = transition_log_prob(model, rollout, grouped, cfg)
    pg, kl = policy_loss(model, rollout, grouped, adv, old_log_prob, cfg)
    extra = supervised_losses(model, rollout, grouped, target)
    use_state_verifier = cfg.credit in ("state_measured", "inner_step") and (
        cfg.lambda_ground > 0.0 or cfg.lambda_struct > 0.0
    )
    struct_term = extra["struct"] if use_state_verifier else torch.zeros_like(extra["struct"])
    verifier_term = _state_verifier_loss(model, rollout, grouped, cfg)
    loss = pg + extra["answer"] + struct_term + extra["attr"] + extra["value"] + verifier_term
    with torch.no_grad():
        accuracy = (
            model.decode(rollout.states, rollout.valid, rollout.h).argmax(-1) == grouped.answer
        ).float()
    return {
        "loss": loss,
        "policy": pg.detach(),
        "kl": kl,
        "accuracy": accuracy.mean().detach(),
        "cost": rewards["cost"].mean().detach(),
        "terminal": rewards["terminal"].mean().detach(),
        "ground": (rewards["r_ground"] * rollout.valid).sum().detach()
        / rollout.valid.sum().clamp_min(1).to(rewards["r_ground"].dtype),
    }


def train(
    cfg: Config,
    device: torch.device | None = None,
    resume_from: str | Path | None = None,
    stop_after_rl_step: int | None = None,
) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out / "config.json")
    metrics_path = out / "metrics.jsonl"

    if resume_from is not None:
        raw_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        seed_everything(int(raw_ckpt["config"].get("seed", cfg.seed)), deterministic=True)
        model, opt, loaded_cfg, meta, generator = load_checkpoint(resume_from, device, resume_rng=True)
        loaded_cfg.steps = cfg.steps
        loaded_cfg.out_dir = cfg.out_dir
        loaded_cfg.log_every = cfg.log_every
        loaded_cfg.eval_batches = cfg.eval_batches
        cfg = loaded_cfg
        cfg.to_json(out / "config.json")
        start_rl_step = int(meta["step"])
        mode = "a" if metrics_path.exists() else "w"
    else:
        seed_everything(cfg.seed, deterministic=True)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(cfg.seed)
        model = CDRModel(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        start_rl_step = 0
        mode = "w"

    def batch() -> Batch:
        return sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)

    with metrics_path.open(mode) as handle:
        if resume_from is None:
            for step in range(cfg.pretrain_steps):
                opt.zero_grad(set_to_none=True)
                loss = pretrain_step(model, batch(), cfg)
                loss.backward()
                opt.step()
                if step % cfg.log_every == 0 or step + 1 == cfg.pretrain_steps:
                    row = {"phase": "pretrain", "step": step, "loss": float(loss.detach())}
                    handle.write(json.dumps(row) + "\n")
            model.freeze_reference()
        elif model.reference is None:
            model.freeze_reference()

        final_step = cfg.steps if stop_after_rl_step is None else min(cfg.steps, stop_after_rl_step)
        for step in range(start_rl_step, final_step):
            opt.zero_grad(set_to_none=True)
            stats = rl_step(model, batch(), cfg)
            stats["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % cfg.log_every == 0 or step + 1 == final_step:
                row = {"phase": "rl", "step": step}
                for key, value in stats.items():
                    row[key] = float(value.detach())
                handle.write(json.dumps(row) + "\n")
                handle.flush()

    saved_step = max(start_rl_step, final_step)
    save_checkpoint(
        out / "checkpoint.pt",
        model,
        opt,
        cfg,
        generator=generator,
        step=saved_step,
        phase="rl",
    )
    return out
