"""Synthetic spatial and temporal tasks with known causal factors.

Scenes are continuous. A discrete-bottleneck baseline quantizes the same
features, which is the in-repo stand-in for a text expressivity limit.
Published Coconut and Uni-LaDiR checkpoints are not bundled.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    scene: torch.Tensor
    question: torch.Tensor
    answer: torch.Tensor
    relation: torch.Tensor
    unrelated: torch.Tensor
    factor_id: torch.Tensor
    side: torch.Tensor | None = None

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            scene=self.scene.to(device),
            question=self.question.to(device),
            answer=self.answer.to(device),
            relation=self.relation.to(device),
            unrelated=self.unrelated.to(device),
            factor_id=self.factor_id.to(device),
            side=None if self.side is None else self.side.to(device),
        )


def _spatial_batch(batch_size: int, n_slots: int, generator: torch.Generator) -> Batch:
    # features: x, y, depth, color, shape. Shape is unused by the predicates.
    scene = torch.rand(batch_size, n_slots, 5, generator=generator) * 2 - 1
    scene[:, :, 2] = scene[:, :, 2].abs()
    scene[:, :, 3] = (scene[:, :, 3] + 1) * 0.5
    qtype = torch.randint(0, 3, (batch_size,), generator=generator)
    i = torch.randint(0, n_slots, (batch_size,), generator=generator)
    j = torch.randint(0, n_slots, (batch_size,), generator=generator)
    same = i.eq(j)
    j = torch.where(same, (j + 1) % n_slots, j)
    xi = scene[torch.arange(batch_size), i, 0]
    xj = scene[torch.arange(batch_size), j, 0]
    di = scene[torch.arange(batch_size), i, 2]
    dj = scene[torch.arange(batch_size), j, 2]
    left = (xi < xj).to(torch.long)
    closer = (di < dj).to(torch.long)
    count = (scene[:, :, 0] < 0).sum(dim=-1).to(torch.long).clamp(max=4)
    answer = torch.where(qtype == 0, left, torch.where(qtype == 1, closer, count))
    relation = answer.clone()
    color_i = scene[torch.arange(batch_size), i, 3]
    color_j = scene[torch.arange(batch_size), j, 3]
    unrelated = (color_i > color_j).to(torch.long)
    question = torch.stack([qtype.float() / 2, i.float() / n_slots, j.float() / n_slots], dim=-1)
    return Batch(scene, question, answer, relation, unrelated, qtype)


def _temporal_batch(batch_size: int, n_slots: int, generator: torch.Generator) -> Batch:
    """One moving object across n_slots frames. Answer is the action stage.

    Stages: 0 approach, 1 contact, 2 place. Frame positions are monotonic
    toward a target and then away, so coarse quantization drops the contact.
    """
    target = torch.rand(batch_size, 1, generator=generator)
    approach = torch.linspace(0, 1, steps=n_slots)
    # Contact sits in the middle frame; place reverses direction after it.
    mid = n_slots // 2
    positions = []
    for t in range(n_slots):
        if t <= mid:
            alpha = t / max(mid, 1)
            pos = alpha * target.squeeze(-1)
        else:
            alpha = (t - mid) / max(n_slots - mid - 1, 1)
            pos = (1 - alpha) * target.squeeze(-1) + alpha * (target.squeeze(-1) - 0.5)
        positions.append(pos)
    pos = torch.stack(positions, dim=1)
    scene = torch.zeros(batch_size, n_slots, 5)
    scene[:, :, 0] = pos
    scene[:, :, 1] = torch.linspace(-1, 1, n_slots)
    scene[:, :, 2] = (pos - target).abs()
    frame = torch.randint(0, n_slots, (batch_size,), generator=generator)
    stage = torch.where(frame < mid, 0, torch.where(frame == mid, 1, 2)).to(torch.long)
    question = torch.stack(
        [frame.float() / n_slots, target.squeeze(-1), torch.zeros(batch_size)],
        dim=-1,
    )
    # Unrelated attribute: sign of a nuisance feature that the stage does not use.
    nuisance = torch.randint(0, 2, (batch_size,), generator=generator)
    scene[:, :, 3] = nuisance.float()[:, None]
    return Batch(scene, question, stage, stage.clone(), nuisance, frame)


def sample_batch(
    task: str,
    batch_size: int,
    n_slots: int,
    generator: torch.Generator,
) -> Batch:
    if task == "spatial":
        return _spatial_batch(batch_size, n_slots, generator)
    if task == "temporal":
        return _temporal_batch(batch_size, n_slots, generator)
    raise ValueError(task)


def quantize(scene: torch.Tensor, bins: int) -> torch.Tensor:
    """Map continuous features in [-1, 1] to bin centers. Depth/color may exceed that range slightly."""
    clipped = scene.clamp(-1, 1)
    idx = ((clipped + 1) * 0.5 * bins).floor().clamp(max=bins - 1)
    centers = (idx + 0.5) / bins * 2 - 1
    return centers
