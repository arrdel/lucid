"""One policy update for a sampled group of trajectories."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cdr.config import Config
from cdr.credit import (
    broadcast_advantage,
    inner_step_targets,
    state_measured_advantage,
    terminal_critic_advantage,
)
from cdr.model import CDRModel
from cdr.rewards import (
    compose_reward,
    grounding_reward,
    marginalized_answer_reward,
    structural_reward,
)
from cdr.rollout import Rollout, kl_to_reference, transition_log_prob
from cdr.tasks import Batch


def _last_index(valid: torch.Tensor) -> torch.Tensor:
    lengths = valid.to(torch.long).sum(dim=-1).clamp_min(1)
    return lengths - 1


def state_measurements(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    cfg: Config,
) -> dict[str, torch.Tensor]:
    """Rewards at each committed reasoning state. No gradient."""
    batch_size, k_max = rollout.valid.shape
    r_ans = torch.zeros(batch_size, k_max, device=rollout.states.device)
    r_ground = torch.zeros_like(r_ans)
    r_struct = torch.zeros_like(r_ans)
    last = _last_index(rollout.valid)
    with torch.no_grad():
        for k in range(k_max):
            alive = rollout.valid[:, k]
            if not bool(alive.any()):
                continue
            target_embed = model.state_ground_target(batch.scene, batch.question, batch.side, k)
            struct_target = model.state_struct_target(batch.scene, batch.question, batch.relation, k)
            pooled = rollout.states[:, k].mean(dim=1)
            r_ground[:, k] = grounding_reward(pooled, target_embed)
            pred = model.struct_logits(rollout.states[:, k]).argmax(dim=-1)
            r_struct[:, k] = structural_reward(pred, struct_target)
            is_last = last.eq(k) & alive
            if cfg.probe_answers or bool(is_last.any()):
                prefix = rollout.valid.clone()
                prefix[:, k + 1 :] = False
                logits = model.decode(rollout.states, prefix, rollout.h)
                scored = marginalized_answer_reward(logits, batch.answer, cfg.decoder_samples)
                if cfg.probe_answers:
                    r_ans[:, k] = torch.where(alive, scored, torch.zeros_like(scored))
                else:
                    r_ans[:, k] = torch.where(is_last, scored, torch.zeros_like(scored))
    measured = compose_reward(
        r_ans,
        r_ground,
        r_struct,
        cfg.lambda_ans,
        cfg.lambda_ground,
        cfg.lambda_struct,
    )
    step_cost = rollout.valid.to(measured.dtype) * (1.0 + rollout.inner_steps)
    optimized = measured - cfg.lambda_comp * step_cost
    terminal = r_ans[torch.arange(batch_size, device=last.device), last]
    total_cost = step_cost.sum(dim=-1)
    return {
        "r_ans": r_ans,
        "r_ground": r_ground,
        "r_struct": r_struct,
        "measured": measured,
        "optimized": optimized,
        "terminal": terminal,
        "terminal_with_cost": terminal - cfg.lambda_comp * total_cost,
        "cost": total_cost,
    }


def advantages(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    rewards: dict[str, torch.Tensor],
    cfg: Config,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Returns (state advantages (B, K), value targets or None, inner advantages or None)."""
    valid = rollout.valid
    if cfg.credit == "broadcast":
        adv = broadcast_advantage(rewards["terminal_with_cost"], valid, cfg.group_size)
        return adv, None, None
    values = model.values(rollout.states, valid, rollout.h)
    if cfg.credit == "terminal_critic":
        adv, target = terminal_critic_advantage(
            rewards["terminal_with_cost"], valid, values, cfg.gamma
        )
        return adv, target, None
    adv, target = state_measured_advantage(rewards["optimized"], valid, values, cfg.gamma)
    if cfg.credit == "inner_step":
        inner_values = _inner_values(model, rollout)
        inner, _ = inner_step_targets(rewards["optimized"], rollout.step_mask, inner_values, cfg.gamma)
        mask = rollout.step_mask.to(inner.dtype)
        adv = (inner * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
        adv = adv * valid.to(adv.dtype)
    return adv, target, None


def _inner_values(model: CDRModel, rollout: Rollout) -> torch.Tensor:
    batch, k_max, t_max, _, _ = rollout.z_out.shape
    values = torch.zeros(batch, k_max, t_max, device=rollout.states.device)
    for k in range(k_max):
        for step in range(t_max):
            take = rollout.step_mask[:, k, step]
            if not bool(take.any()):
                continue
            fake = rollout.states.clone()
            fake[:, k] = rollout.z_out[:, k, step]
            prefix = rollout.valid.clone()
            prefix[:, k + 1 :] = False
            prefix[:, k] = True
            values[:, k, step] = model.values(fake, prefix, rollout.h)[:, k]
    return values


def policy_loss(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    advantage: torch.Tensor,
    old_log_prob: torch.Tensor,
    cfg: Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_prob = transition_log_prob(model, rollout, batch, cfg)
    ratio = torch.exp((log_prob - old_log_prob).clamp(-20, 20))
    adv = advantage.detach()
    if bool(rollout.valid.any()) and int(rollout.valid.sum()) > 1:
        active_adv = adv[rollout.valid]
        adv = (adv - active_adv.mean()) / active_adv.std(unbiased=False).clamp_min(1e-5)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
    surrogate = torch.minimum(unclipped, clipped)
    denom = rollout.valid.to(surrogate.dtype).sum().clamp_min(1.0)
    loss = -(surrogate * rollout.valid.to(surrogate.dtype)).sum() / denom
    kl = kl_to_reference(model, rollout, batch, cfg)
    return loss + cfg.kl_beta * kl, kl.detach()


def supervised_losses(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    value_target: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    _, h = model.encode(batch.scene, batch.question)
    logits = model.decode(rollout.states.detach(), rollout.valid, h)
    answer = F.cross_entropy(logits, batch.answer)
    struct = torch.zeros((), device=logits.device)
    attr = torch.zeros((), device=logits.device)
    count = 0
    for k in range(rollout.valid.shape[1]):
        alive = rollout.valid[:, k]
        if not bool(alive.any()):
            continue
        struct_target = model.state_struct_target(batch.scene, batch.question, batch.relation, k)
        struct = struct + F.cross_entropy(
            model.struct_logits(rollout.states[:, k].detach())[alive],
            struct_target[alive],
        )
        count += 1
    if count:
        struct = struct / count
    attr_logits = model.attr_logits(rollout.states.detach(), rollout.valid)
    # Unrelated labels are binary in both tasks.
    attr = F.cross_entropy(attr_logits, batch.unrelated.clamp(max=1))
    value = torch.zeros((), device=logits.device)
    if value_target is not None:
        pred = model.values(rollout.states.detach(), rollout.valid, h.detach())
        mask = rollout.valid.to(pred.dtype)
        value = ((pred - value_target.detach()) ** 2 * mask).sum() / mask.sum().clamp_min(1.0)
    return {"answer": answer, "struct": struct, "attr": attr, "value": value}
