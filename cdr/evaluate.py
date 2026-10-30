"""Matched-budget evaluation, a discrete bottleneck, and a training-free router.

The router watches the frozen sampler and stops adding reasoning states when
the decoded answer is confident. It does not update the policy. It is the
in-repo control for learned stopping, not a reimplementation of the LLaDA-V
routing paper.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdr.config import Config
from cdr.model import CDRModel
from cdr.optimize import state_measurements
from cdr.rollout import sample_trajectory
from cdr.tasks import Batch, quantize, sample_batch


@dataclass
class EvalResult:
    name: str
    accuracy: float
    mean_cost: float
    mean_inner_steps: float
    seconds_per_example: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "accuracy": self.accuracy,
            "mean_cost": self.mean_cost,
            "mean_inner_steps": self.mean_inner_steps,
            "seconds_per_example": self.seconds_per_example,
        }


class DiscreteBottleneck(nn.Module):
    """Quantized-scene classifier. Coarse bins drop spatial and temporal detail."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.bins = cfg.discrete_bins
        width = cfg.n_slots * cfg.feat_dim + cfg.question_dim
        self.net = nn.Sequential(
            nn.Linear(width, cfg.hidden),
            nn.Tanh(),
            nn.Linear(cfg.hidden, cfg.n_classes),
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        flat = quantize(batch.scene, self.bins).reshape(batch.scene.shape[0], -1)
        return self.net(torch.cat([flat, batch.question], dim=-1))


def train_discrete(cfg: Config, device: torch.device, steps: int | None = None) -> DiscreteBottleneck:
    torch.manual_seed(cfg.seed + 1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 1)
    model = DiscreteBottleneck(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    total = cfg.pretrain_steps + cfg.steps if steps is None else steps
    for _ in range(total):
        batch = sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch), batch.answer)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate_policy(model: CDRModel, cfg: Config, device: torch.device, name: str) -> EvalResult:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 100)
    model.eval()
    correct = 0
    total = 0
    cost = 0.0
    inner = 0.0
    started = time.perf_counter()
    for _ in range(cfg.eval_batches):
        batch = sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)
        rollout = sample_trajectory(model, batch, cfg)
        pred = model.decode(rollout.states, rollout.valid, rollout.h).argmax(dim=-1)
        correct += int((pred == batch.answer).sum())
        total += batch.answer.numel()
        cost += float(rollout.cost.sum())
        inner += float(rollout.inner_steps.sum())
    elapsed = time.perf_counter() - started
    executed = max(total, 1)
    return EvalResult(
        name=name,
        accuracy=correct / executed,
        mean_cost=cost / executed,
        mean_inner_steps=inner / executed,
        seconds_per_example=elapsed / executed,
    )


@torch.no_grad()
def evaluate_router(
    model: CDRModel,
    cfg: Config,
    device: torch.device,
    confidence: float = 0.8,
) -> EvalResult:
    """Stop adding reasoning states once the probe is confident. Denoising stays fixed."""
    saved = cfg.stop
    cfg.stop = "fixed"
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 100)
    model.eval()
    correct = 0
    total = 0
    cost = 0.0
    inner = 0.0
    started = time.perf_counter()
    try:
        for _ in range(cfg.eval_batches):
            batch = sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)
            rollout = sample_trajectory(model, batch, cfg)
            running_valid = torch.zeros_like(rollout.valid)
            chosen = torch.zeros(batch.answer.shape[0], dtype=torch.long, device=device)
            chosen_cost = torch.zeros(batch.answer.shape[0], device=device)
            committed = torch.zeros(batch.answer.shape[0], dtype=torch.bool, device=device)
            for k in range(cfg.k_max):
                running_valid[:, k] = True
                logits = model.decode(rollout.states, running_valid, rollout.h)
                probs = torch.softmax(logits, dim=-1)
                pred = probs.argmax(dim=-1)
                sure = probs.max(dim=-1).values >= confidence
                take = ~committed
                chosen = torch.where(take, pred, chosen)
                prefix_cost = (1.0 + rollout.inner_steps[:, : k + 1]).sum(dim=-1)
                chosen_cost = torch.where(take & sure, prefix_cost, chosen_cost)
                committed = committed | sure
            full_cost = rollout.cost
            chosen_cost = torch.where(committed, chosen_cost, full_cost)
            correct += int((chosen == batch.answer).sum())
            total += batch.answer.numel()
            cost += float(chosen_cost.sum())
            inner += float(chosen_cost.sum())  # router cost already counts inner steps + states
    finally:
        cfg.stop = saved
    elapsed = time.perf_counter() - started
    executed = max(total, 1)
    return EvalResult("training_free_router", correct / executed, cost / executed, inner / executed, elapsed / executed)


@torch.no_grad()
def evaluate_discrete(model: DiscreteBottleneck, cfg: Config, device: torch.device) -> EvalResult:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 100)
    model.eval()
    correct = 0
    total = 0
    started = time.perf_counter()
    for _ in range(cfg.eval_batches):
        batch = sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, generator).to(device)
        pred = model(batch).argmax(dim=-1)
        correct += int((pred == batch.answer).sum())
        total += batch.answer.numel()
    elapsed = time.perf_counter() - started
    executed = max(total, 1)
    # One forward pass, no denoising trajectory.
    return EvalResult("discrete_bottleneck", correct / executed, 1.0, 0.0, elapsed / executed)


def probe_trace(model: CDRModel, batch: Batch, cfg: Config) -> dict[str, list[float]]:
    """Intermediate measurements for one batch, for the trajectory figure."""
    rollout = sample_trajectory(model, batch, cfg)
    rewards = state_measurements(model, rollout, batch, cfg)
    traces = {"ground": [], "struct": [], "answer": [], "attention": []}
    for k in range(cfg.k_max):
        alive = rollout.valid[:, k]
        if not bool(alive.any()):
            break
        traces["ground"].append(float(rewards["r_ground"][alive, k].mean()))
        traces["struct"].append(float(rewards["r_struct"][alive, k].mean()))
        prefix = rollout.valid.clone()
        prefix[:, k + 1 :] = False
        pred = model.decode(rollout.states, prefix, rollout.h).argmax(-1)
        traces["answer"].append(float((pred[alive] == batch.answer[alive]).float().mean()))
        traces["attention"].append(float(rollout.attention[alive, k].mean()))
    return traces
