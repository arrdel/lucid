"""Sample reasoning trajectories.

Index k counts committed reasoning states. Index t counts inner denoising
steps that generate one state. Stopping after a state and halting denoising
inside a state are separate Bernoulli decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cdr.config import Config
from cdr.model import CDRModel, bernoulli_log_prob, gaussian_log_prob, sigma_at
from cdr.tasks import Batch


@dataclass
class Rollout:
    states: torch.Tensor
    valid: torch.Tensor
    step_mask: torch.Tensor
    z_in: torch.Tensor
    z_out: torch.Tensor
    t_index: torch.Tensor
    boundary: torch.Tensor
    halt_action: torch.Tensor
    inner_steps: torch.Tensor
    attention: torch.Tensor
    tokens: torch.Tensor
    h: torch.Tensor

    @property
    def cost(self) -> torch.Tensor:
        """C(tau) = sum_k (1 + T_k) over executed reasoning states."""
        per_state = self.valid.to(dtype=torch.float32) * (1.0 + self.inner_steps)
        return per_state.sum(dim=-1)


def _enabled(mode: str) -> tuple[bool, bool]:
    return mode in ("reason", "both"), mode in ("denoise", "both")


@torch.no_grad()
def sample_trajectory(model: CDRModel, batch: Batch, cfg: Config) -> Rollout:
    device = batch.scene.device
    batch_size = batch.scene.shape[0]
    k_max, t_max = cfg.k_max, cfg.t_max
    n_slots, dim = cfg.n_slots, cfg.slot_dim
    reason_stop, denoise_stop = _enabled(cfg.stop)
    tokens, h = model.encode(batch.scene, batch.question)

    states = torch.zeros(batch_size, k_max, n_slots, dim, device=device)
    valid = torch.zeros(batch_size, k_max, dtype=torch.bool, device=device)
    step_mask = torch.zeros(batch_size, k_max, t_max, dtype=torch.bool, device=device)
    z_in = torch.zeros(batch_size, k_max, t_max, n_slots, dim, device=device)
    z_out = torch.zeros_like(z_in)
    t_index = torch.zeros(batch_size, k_max, t_max, dtype=torch.long, device=device)
    boundary = torch.full((batch_size, k_max), -1, dtype=torch.long, device=device)
    halt_action = torch.full((batch_size, k_max, t_max), -1, dtype=torch.long, device=device)
    attention = torch.zeros(batch_size, k_max, n_slots, n_slots, device=device)

    generating = torch.ones(batch_size, dtype=torch.bool, device=device)
    for k in range(k_max):
        if k > 0 and reason_stop:
            prefix_valid = valid.clone()
            logit = model.reason_logit(states, prefix_valid, h)
            draw = torch.bernoulli(torch.sigmoid(logit)).to(torch.long)
            boundary[:, k] = torch.where(generating, draw, torch.full_like(draw, -1))
            generating = generating & draw.eq(0)
        if not bool(generating.any()):
            break
        latent = torch.randn(batch_size, n_slots, dim, device=device)
        denoising = generating.clone()
        prefix = _prefix(states, valid)
        for step in range(t_max):
            t_value = t_max - step
            if step > 0 and denoise_stop:
                t_now = torch.full((batch_size,), t_value, dtype=torch.long, device=device)
                logit = model.denoise_logit(latent, t_now, h, prefix)
                halt = torch.bernoulli(torch.sigmoid(logit)).to(torch.long)
                halt_action[:, k, step] = torch.where(denoising, halt, torch.full_like(halt, -1))
                z_in[:, k, step] = latent
                t_index[:, k, step] = t_value
                denoising = denoising & halt.eq(0)
            if not bool(denoising.any()):
                break
            t_now = torch.full((batch_size,), t_value, dtype=torch.long, device=device)
            mean, weights = model.transition_mean(latent, t_now, tokens, h, prefix, k)
            sig = sigma_at(t_now, t_max, cfg.sigma)
            noise = torch.randn_like(latent)
            nxt = mean + sig[:, None, None] * noise
            z_in[:, k, step] = latent
            z_out[:, k, step] = torch.where(denoising[:, None, None], nxt, latent)
            step_mask[:, k, step] = denoising
            t_index[:, k, step] = t_value
            attention[:, k] = torch.where(denoising[:, None, None], weights, attention[:, k])
            latent = torch.where(denoising[:, None, None], nxt, latent)
        states[:, k] = latent
        valid[:, k] = generating

    inner_steps = step_mask.to(dtype=torch.float32).sum(dim=-1)
    return Rollout(
        states=states,
        valid=valid,
        step_mask=step_mask,
        z_in=z_in,
        z_out=z_out,
        t_index=t_index,
        boundary=boundary,
        halt_action=halt_action,
        inner_steps=inner_steps,
        attention=attention,
        tokens=tokens,
        h=h,
    )


def _prefix(states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    mask = valid.to(dtype=states.dtype)[:, :, None, None]
    summed = (states * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (summed / denom).mean(dim=1)


def transition_log_prob(model: CDRModel, rollout: Rollout, batch: Batch, cfg: Config) -> torch.Tensor:
    """Per-reasoning-state log-density of the SDE steps and stop decisions.

    Means are recomputed from stored noise inputs, so the gradient enters
    through the transition density. The encoder is re-run so conditioning
    parameters receive that gradient as well.
    """
    tokens, h = model.encode(batch.scene, batch.question)
    batch_size, k_max, t_max, _, _ = rollout.z_in.shape
    log_rho = torch.zeros(batch_size, k_max, device=rollout.z_in.device)
    reason_stop, denoise_stop = _enabled(cfg.stop)
    for k in range(k_max):
        prefix = _prefix(rollout.states, _valid_before(rollout.valid, k))
        for step in range(t_max):
            t_now = rollout.t_index[:, k, step]
            if denoise_stop:
                decision = rollout.halt_action[:, k, step]
                active = decision >= 0
                if bool(active.any()):
                    logit = model.denoise_logit(rollout.z_in[:, k, step], t_now, h, prefix)
                    halt_lp = bernoulli_log_prob(logit, decision.clamp_min(0))
                    log_rho[:, k] = log_rho[:, k] + torch.where(active, halt_lp, torch.zeros_like(halt_lp))
            take = rollout.step_mask[:, k, step]
            if not bool(take.any()):
                continue
            mean, _ = model.transition_mean(rollout.z_in[:, k, step], t_now, tokens, h, prefix, k)
            sig = sigma_at(t_now, cfg.t_max, cfg.sigma)
            logp = gaussian_log_prob(rollout.z_out[:, k, step], mean, sig)
            log_rho[:, k] = log_rho[:, k] + torch.where(take, logp, torch.zeros_like(logp))
        if reason_stop and k > 0:
            decision = rollout.boundary[:, k]
            active = decision >= 0
            if bool(active.any()):
                before = _valid_before(rollout.valid, k)
                logit = model.reason_logit(rollout.states, before, h)
                stop_lp = bernoulli_log_prob(logit, decision.clamp_min(0))
                # Credited to the state just committed, which chose to continue or stop.
                log_rho[:, k - 1] = log_rho[:, k - 1] + torch.where(
                    active, stop_lp, torch.zeros_like(stop_lp)
                )
    executed = rollout.valid.to(dtype=log_rho.dtype)
    # A stop decision lives on the last committed state even though the next
    # slot is invalid. Keep log-density on every committed state.
    return log_rho * executed.clamp(max=1)


def _valid_before(valid: torch.Tensor, k: int) -> torch.Tensor:
    before = torch.zeros_like(valid)
    if k > 0:
        before[:, :k] = valid[:, :k]
    return before


def kl_to_reference(model: CDRModel, rollout: Rollout, batch: Batch, cfg: Config) -> torch.Tensor:
    """Closed-form KL between the current Gaussian step and the frozen reference."""
    if model.reference is None:
        return torch.zeros((), device=rollout.states.device)
    tokens, h = model.encode(batch.scene, batch.question)
    total = torch.zeros((), device=rollout.states.device)
    count = torch.zeros((), device=rollout.states.device)
    _, k_max, t_max, _, _ = rollout.z_in.shape
    for k in range(k_max):
        prefix = _prefix(rollout.states, _valid_before(rollout.valid, k))
        for step in range(t_max):
            take = rollout.step_mask[:, k, step]
            if not bool(take.any()):
                continue
            t_now = rollout.t_index[:, k, step]
            mean, _ = model.transition_mean(rollout.z_in[:, k, step], t_now, tokens, h, prefix, k)
            ref = model.reference_mean(rollout.z_in[:, k, step], t_now, tokens, h, prefix, k)
            sig = sigma_at(t_now, cfg.t_max, cfg.sigma).view(-1, 1, 1)
            step_kl = (0.5 * ((mean - ref) ** 2) / (sig ** 2)).sum(dim=(-1, -2))
            total = total + torch.where(take, step_kl, torch.zeros_like(step_kl)).sum()
            count = count + take.to(dtype=step_kl.dtype).sum()
    return total / count.clamp_min(1.0)
