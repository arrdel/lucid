"""Supervised warm start, then policy optimization under a chosen credit rule."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from cdr.config import Config
from cdr.model import CDRModel
from cdr.optimize import advantages, policy_loss, state_measurements, supervised_losses
from cdr.rollout import sample_trajectory, transition_log_prob
from cdr.tasks import Batch, sample_batch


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


def train(cfg: Config, device: torch.device | None = None) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed)
    model = CDRModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out / "config.json")
    metrics_path = out / "metrics.jsonl"

    def batch() -> Batch:
        return sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)

    with metrics_path.open("w") as handle:
        for step in range(cfg.pretrain_steps):
            opt.zero_grad(set_to_none=True)
            loss = pretrain_step(model, batch(), cfg)
            loss.backward()
            opt.step()
            if step % cfg.log_every == 0 or step + 1 == cfg.pretrain_steps:
                row = {"phase": "pretrain", "step": step, "loss": float(loss.detach())}
                handle.write(json.dumps(row) + "\n")
        model.freeze_reference()
        for step in range(cfg.steps):
            opt.zero_grad(set_to_none=True)
            stats = rl_step(model, batch(), cfg)
            stats["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % cfg.log_every == 0 or step + 1 == cfg.steps:
                row = {"phase": "rl", "step": step}
                for key, value in stats.items():
                    row[key] = float(value.detach())
                handle.write(json.dumps(row) + "\n")
                handle.flush()
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, out / "checkpoint.pt")
    return out
