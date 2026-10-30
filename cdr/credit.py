"""Advantage estimators.

broadcast
    One group-relative outcome advantage, copied onto every executed
    reasoning state. This is the LaDi-RL credit rule.

terminal_critic
    Intermediate rewards are zero. The return is the discounted terminal
    outcome, and the advantage is that return minus a value estimate.

state_measured
    Temporal-difference advantage from rewards measured at each reasoning
    state. This is the CDR estimator.

inner_step
    The same state-measured reward is available only at the committed
    endpoint. Earlier denoising steps inside a block get reward 0 and a
    bootstrap target. Used only for the inner-step ablation.
"""

from __future__ import annotations

import torch


def group_relative(terminal: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """Standardize terminal rewards within each group.

    terminal: (B * G,) where examples are packed as repeat_interleave groups.
    Returns a tensor of the same shape.
    """
    if terminal.ndim != 1:
        raise ValueError("terminal rewards must be a vector")
    if terminal.shape[0] % group_size != 0:
        raise ValueError("batch is not divisible by group_size")
    grouped = terminal.view(-1, group_size)
    centered = grouped - grouped.mean(dim=-1, keepdim=True)
    scale = grouped.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
    return (centered / scale).reshape(-1)


def broadcast_advantage(
    terminal: torch.Tensor,
    valid: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Copy one outcome advantage onto every executed reasoning state.

    terminal: (B,)
    valid: (B, K) bool
    returns advantages (B, K)
    """
    outcome = group_relative(terminal, group_size)
    return outcome[:, None].expand_as(valid) * valid.to(outcome.dtype)


def _returns_from_terminal(
    terminal: torch.Tensor,
    valid: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """G_k = gamma^{steps until the last valid state} * terminal reward."""
    batch, k_max = valid.shape
    device = terminal.device
    returns = torch.zeros(batch, k_max, device=device, dtype=terminal.dtype)
    lengths = valid.to(torch.long).sum(dim=-1)
    for k in range(k_max):
        steps_after = (lengths - 1 - k).clamp_min(0)
        alive = valid[:, k]
        returns[:, k] = torch.where(
            alive,
            (gamma ** steps_after.to(terminal.dtype)) * terminal,
            torch.zeros_like(terminal),
        )
    return returns


def terminal_critic_advantage(
    terminal: torch.Tensor,
    valid: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantage and value target when only the terminal outcome is observed.

    values: (B, K) V(s_k). The target is the return-to-go of the terminal
    reward, not a bootstrap through intermediate measurements.
    """
    returns = _returns_from_terminal(terminal, valid, gamma)
    advantage = (returns - values) * valid.to(values.dtype)
    return advantage, returns


def state_measured_advantage(
    rewards: torch.Tensor,
    valid: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TD advantage A_k = r_k + gamma V(s_{k+1}) - V(s_k).

    rewards, valid, values: (B, K)
    V(s_{K+1}) = 0. Invalid states contribute nothing.
    """
    batch, k_max = rewards.shape
    dtype = rewards.dtype
    next_value = torch.zeros(batch, k_max, device=rewards.device, dtype=dtype)
    if k_max > 1:
        successor = valid[:, 1:].to(dtype) * values[:, 1:]
        next_value[:, :-1] = successor
    target = rewards + gamma * next_value
    advantage = (target - values) * valid.to(dtype)
    return advantage, target


def inner_step_targets(
    state_reward: torch.Tensor,
    step_mask: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-denoising-step TD targets.

    state_reward: (B, K) reward of the committed state, applied only at the
    last executed inner step. Earlier steps have reward 0.
    step_mask: (B, K, T) bool, True where that inner step ran.
    values: (B, K, T) value of the inner state after the step.
    """
    batch, k_max, t_max = step_mask.shape
    rewards = torch.zeros(batch, k_max, t_max, device=values.device, dtype=values.dtype)
    # Last executed step in each block receives the state measurement.
    lengths = step_mask.to(torch.long).sum(dim=-1).clamp_min(1)
    last = lengths - 1
    b_idx = torch.arange(batch, device=values.device)[:, None].expand(batch, k_max)
    k_idx = torch.arange(k_max, device=values.device)[None, :].expand(batch, k_max)
    rewards[b_idx, k_idx, last] = state_reward
    rewards = rewards * step_mask.to(rewards.dtype)

    next_value = torch.zeros_like(values)
    if t_max > 1:
        next_value[:, :, :-1] = values[:, :, 1:] * step_mask[:, :, 1:].to(values.dtype)
    target = rewards + gamma * next_value
    advantage = (target - values) * step_mask.to(values.dtype)
    return advantage, target
