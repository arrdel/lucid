"""Causal tests on committed reasoning states.

Generic corruption is reported separately from factor-specific change.
A state swap supports a reasoning-state claim only when the decoded answer
changes on pairs that differ in the queried relation, and the unrelated
attribute changes less often. Swapping a partner with the same relation is
the negative control.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cdr.config import Config
from cdr.model import CDRModel
from cdr.rollout import Rollout, _prefix, sample_trajectory
from cdr.tasks import Batch


@dataclass
class CausalReport:
    answer_change_when_factor_differs: float
    attribute_change_when_factor_differs: float
    answer_change_when_factor_matches: float
    answer_change_under_matched_noise: float
    deletion_answer_change: float
    inner_step_answer_change: float

    def as_dict(self) -> dict[str, float]:
        return {
            "answer_change_when_factor_differs": self.answer_change_when_factor_differs,
            "attribute_change_when_factor_differs": self.attribute_change_when_factor_differs,
            "answer_change_when_factor_matches": self.answer_change_when_factor_matches,
            "answer_change_under_matched_noise": self.answer_change_under_matched_noise,
            "deletion_answer_change": self.deletion_answer_change,
            "inner_step_answer_change": self.inner_step_answer_change,
        }


def _rate(flag: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum()) == 0:
        return float("nan")
    return float(flag[mask].float().mean())


def _decode(model: CDRModel, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return model.decode(states, valid, h).argmax(dim=-1)


def _attributes(model: CDRModel, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return model.attr_logits(states, valid).argmax(dim=-1)


@torch.no_grad()
def state_swap_report(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    state_index: int = 0,
) -> dict[str, float]:
    partner = torch.arange(batch.answer.shape[0], device=batch.answer.device)
    partner = torch.roll(partner, shifts=1, dims=0)
    base = _decode(model, rollout.states, rollout.valid, rollout.h)
    base_attr = _attributes(model, rollout.states, rollout.valid)
    swapped_states = rollout.states.clone()
    swapped_states[:, state_index] = rollout.states[partner, state_index]
    swapped = _decode(model, swapped_states, rollout.valid, rollout.h)
    swapped_attr = _attributes(model, swapped_states, rollout.valid)
    factor = batch.answer if model.cfg.one_object else batch.relation
    factor_differs = factor.ne(factor[partner])
    factor_matches = ~factor_differs
    answer_changed = base.ne(swapped)
    attr_changed = base_attr.ne(swapped_attr)
    delta = rollout.states[partner, state_index] - rollout.states[:, state_index]
    noise = torch.randn_like(delta)
    noise = noise / noise.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
    noise = noise * delta.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
    noisy_states = rollout.states.clone()
    noisy_states[:, state_index] = rollout.states[:, state_index] + noise
    noisy = _decode(model, noisy_states, rollout.valid, rollout.h)
    return {
        "answer_change_when_factor_differs": _rate(answer_changed, factor_differs),
        "attribute_change_when_factor_differs": _rate(attr_changed, factor_differs),
        "answer_change_when_factor_matches": _rate(answer_changed, factor_matches),
        "answer_change_under_matched_noise": _rate(base.ne(noisy), torch.ones_like(factor_differs)),
    }


@torch.no_grad()
def deletion_answer_change(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    state_index: int = 0,
) -> float:
    base = _decode(model, rollout.states, rollout.valid, rollout.h)
    valid = rollout.valid.clone()
    valid[:, state_index] = False
    if not bool(valid.any()):
        valid[:, state_index] = True
        states = torch.zeros_like(rollout.states)
    else:
        states = rollout.states
    deleted = _decode(model, states, valid, rollout.h)
    return float(base.ne(deleted).float().mean())


@torch.no_grad()
def inner_step_answer_change(
    model: CDRModel,
    rollout: Rollout,
    batch: Batch,
    cfg: Config,
    state_index: int = 0,
    step_index: int = 0,
) -> float:
    """Replace the latent at one inner step with the partner's and finish denoising."""
    partner = torch.roll(torch.arange(batch.answer.shape[0], device=batch.answer.device), 1, 0)
    base = _decode(model, rollout.states, rollout.valid, rollout.h)
    latent = rollout.z_out[partner, state_index, step_index].clone()
    prefix = _prefix(rollout.states, _before(rollout.valid, state_index))
    for step in range(step_index + 1, cfg.t_max):
        t_now = torch.full(
            (latent.shape[0],),
            cfg.t_max - step,
            dtype=torch.long,
            device=latent.device,
        )
        mean, _ = model.transition_mean(latent, t_now, rollout.tokens, rollout.h, prefix, state_index)
        latent = mean
    states = rollout.states.clone()
    states[:, state_index] = latent
    changed = _decode(model, states, rollout.valid, rollout.h)
    return float(base.ne(changed).float().mean())


def _before(valid: torch.Tensor, k: int) -> torch.Tensor:
    before = torch.zeros_like(valid)
    if k > 0:
        before[:, :k] = valid[:, :k]
    return before


@torch.no_grad()
def run_causal(model: CDRModel, batch: Batch, cfg: Config) -> CausalReport:
    saved = cfg.stop
    cfg.stop = "fixed"
    try:
        rollout = sample_trajectory(model, batch, cfg)
        swap = state_swap_report(model, rollout, batch, state_index=0)
        report = CausalReport(
            answer_change_when_factor_differs=swap["answer_change_when_factor_differs"],
            attribute_change_when_factor_differs=swap["attribute_change_when_factor_differs"],
            answer_change_when_factor_matches=swap["answer_change_when_factor_matches"],
            answer_change_under_matched_noise=swap["answer_change_under_matched_noise"],
            deletion_answer_change=deletion_answer_change(model, rollout, batch, 0),
            inner_step_answer_change=inner_step_answer_change(model, rollout, batch, cfg, 0, 0),
        )
    finally:
        cfg.stop = saved
    return report


@torch.no_grad()
def _fixed_rollout_with_noise(
    model: CDRModel,
    scene: torch.Tensor,
    question: torch.Tensor,
    cfg: Config,
    z_init: torch.Tensor,
    step_noise: torch.Tensor,
    patch: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fixed-horizon denoising with common random numbers.

    patch = (state_k, after_steps_i, replacement_latent) where i=0 is z_{T_max}
    and i=T_max is the committed z_0.
    Returns (states (B, K, S, D), traj (B, K, T+1, S, D), h (B, H)).
    """
    from cdr.model import sigma_at

    bsz = scene.shape[0]
    k_max, t_max = cfg.k_max, cfg.t_max
    tokens, h = model.encode(scene, question)
    states = torch.zeros(bsz, k_max, cfg.n_slots, cfg.slot_dim, device=scene.device)
    valid = torch.zeros(bsz, k_max, dtype=torch.bool, device=scene.device)
    traj = torch.zeros(bsz, k_max, t_max + 1, cfg.n_slots, cfg.slot_dim, device=scene.device)
    for k in range(k_max):
        prefix = _prefix(states, valid)
        latent = z_init[k].clone()
        if patch is not None and patch[0] == k and patch[1] == 0:
            latent = patch[2].clone()
        traj[:, k, 0] = latent
        for s in range(t_max):
            t_now = torch.full((bsz,), t_max - s, dtype=torch.long, device=scene.device)
            mean, _ = model.transition_mean(latent, t_now, tokens, h, prefix, k)
            sig = sigma_at(t_now, t_max, cfg.sigma)
            latent = mean + sig[:, None, None] * step_noise[k, s]
            if patch is not None and patch[0] == k and patch[1] == s + 1:
                latent = patch[2].clone()
            traj[:, k, s + 1] = latent
        states[:, k] = latent
        valid[:, k] = True
    return states, traj, h


@torch.no_grad()
def twin_causal_report(
    model: CDRModel,
    batch: Batch,
    cfg: Config,
    seed: int = 0,
) -> dict[str, float | list[float]]:
    """Counterfactual twin interchange interventions (IIA_k), controls, and two-clock IIA_{k,t}."""
    from cdr.interp.data import twins as build_twins

    device = batch.scene.device
    raw = {
        "scene": batch.scene.detach().cpu(),
        "question": batch.question.detach().cpu(),
        "answer": batch.answer.detach().cpu(),
    }
    tw = build_twins(raw, seed=seed)
    bsz = batch.scene.shape[0]
    k_max, t_max = cfg.k_max, cfg.t_max
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    z_init = torch.randn(k_max, bsz, cfg.n_slots, cfg.slot_dim, generator=gen, device=device)
    step_noise = torch.randn(k_max, t_max, bsz, cfg.n_slots, cfg.slot_dim, generator=gen, device=device)

    base_states, base_traj, h = _fixed_rollout_with_noise(
        model, batch.scene, batch.question, cfg, z_init, step_noise
    )
    all_valid = torch.ones(bsz, k_max, dtype=torch.bool, device=device)
    base_pred = _decode(model, base_states, all_valid, h)

    out: dict[str, float | list[float]] = {}
    if model.cfg.one_object and model.read_score is not None:
        tokens, h_enc = model.encode(batch.scene, batch.question)
        present = batch.scene.abs().sum(dim=-1) > 0
        slot_a, _ = model.queried_slot(batch.scene, batch.question, 0)
        slot_b, _ = model.queried_slot(batch.scene, batch.question, 1)
        for k in range(k_max):
            scores = model._pointer_scores(tokens, h_enc, k).masked_fill(~present, -1e9)
            picked = scores.argmax(dim=-1)
            out[f"read_A_state{k}"] = float((picked == slot_a).float().mean())
            out[f"read_B_state{k}"] = float((picked == slot_b).float().mean())

    for name in ("flip_A", "flip_B", "stay_B", "move_other"):
        t_scene = tw[name]["scene"].to(device)
        t_ans = tw[name]["answer"].to(device)
        t_val = tw[name]["valid"].to(device)
        t_states, t_traj, t_h = _fixed_rollout_with_noise(
            model, t_scene, batch.question, cfg, z_init, step_noise
        )
        t_pred = _decode(model, t_states, all_valid, t_h)
        mask = t_val & (base_pred == batch.answer) & (t_pred == t_ans)
        if int(mask.sum()) == 0:
            mask = t_val
        for k in range(k_max):
            swapped = base_states.clone()
            swapped[:, k] = t_states[:, k]
            pred = _decode(model, swapped, all_valid, h)
            target = t_ans if name.startswith("flip") else base_pred
            key = f"iia_state{k}_{name}" if name.startswith("flip") else f"ctrl_{name}_state{k}"
            out[key] = _rate(pred == target, mask)
            if name in ("flip_A", "flip_B"):
                curve = []
                for i in range(t_max + 1):
                    p_states, _, _ = _fixed_rollout_with_noise(
                        model,
                        batch.scene,
                        batch.question,
                        cfg,
                        z_init,
                        step_noise,
                        patch=(k, i, t_traj[:, k, i]),
                    )
                    p_pred = _decode(model, p_states, all_valid, h)
                    curve.append(_rate(p_pred == t_ans, mask))
                out[f"clock_state{k}_{name}"] = curve
        pred_all = _decode(model, t_states, all_valid, h)
        target_all = t_ans if name.startswith("flip") else base_pred
        out[f"swap_all_{name}"] = _rate(pred_all == target_all, mask)
        if name == "flip_B":
            for k in range(k_max):
                delta = t_states[:, k] - base_states[:, k]
                r = torch.randn(delta.shape, generator=gen, device=device)
                r = r / r.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
                r = r * delta.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
                noisy = base_states.clone()
                noisy[:, k] = base_states[:, k] + r
                n_pred = _decode(model, noisy, all_valid, h)
                out[f"ctrl_noise_state{k}"] = _rate(n_pred == base_pred, mask)
    return out
