"""Cross-modal measurements at a committed reasoning state.

R_ans reads the decoded answer. R_ground and R_struct do not: grounding
compares the latent with a frozen function of the scene, and structural
consistency checks a probe that sees only the latent against a predicate
computed from the scene.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def answer_reward(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """R_ans = 1[y = y*]. pred and target are integer class ids, shape (B,)."""
    return (pred == target).to(dtype=torch.float32)


def marginalized_answer_reward(
    logits: torch.Tensor,
    target: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    """Mean correctness of n_samples draws from the decoder, shape (B,)."""
    if n_samples <= 1:
        return answer_reward(logits.argmax(dim=-1), target)
    probs = torch.softmax(logits, dim=-1)
    draws = torch.multinomial(probs, n_samples, replacement=True)
    hits = draws.eq(target[:, None]).to(dtype=torch.float32)
    return hits.mean(dim=-1)


def grounding_reward(pooled_state: torch.Tensor, target_embed: torch.Tensor) -> torch.Tensor:
    """(cosine similarity + 1) / 2 in [0, 1]. Neither argument may be a label."""
    cos = F.cosine_similarity(pooled_state, target_embed, dim=-1, eps=1e-8)
    return (cos + 1.0) * 0.5


def structural_reward(pred: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
    """Executable agreement between a latent probe and a scene predicate."""
    return (pred == relation).to(dtype=torch.float32)


def compose_reward(
    r_ans: torch.Tensor,
    r_ground: torch.Tensor,
    r_struct: torch.Tensor,
    lambda_ans: float,
    lambda_ground: float,
    lambda_struct: float,
) -> torch.Tensor:
    return lambda_ans * r_ans + lambda_ground * r_ground + lambda_struct * r_struct
