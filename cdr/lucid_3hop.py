"""LUCID 3-Hop Relational Chain (K=3) with Per-State Human-Readable Probes and 3-State Twins.

Implements the 3-step outer-loop architecture from Pages 7-9 of
Causal_Latent_Diffusion_Reasoning1.pdf:
  Query: "What shape is the object immediately to the [right/left] of the [color A] object?"
  - Outer State k=0 (z^{(1)}): Locates anchor object A (color_A -> slot_A, x_A, shape_A).
    Human-readable probe D_1: "There is a [color A] [shape A] at x=..."
  - Outer State k=1 (z^{(2)}): Resolves spatial relation relative to z^{(1)} (finds neighbor B
    on the queried side of A -> slot_B, x_B).
    Human-readable probe D_2: "The [color B] object is positioned to the [right/left] of the [color A] [shape A]"
  - Outer State k=2 (z^{(3)}): Extracts target attribute of B (shape_B in {cube, sphere, cylinder}).
    Human-readable probe D_3: "The requested object is the [color B] [shape B]" -> Answer: [shape B].
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdr.clevr_data import COLORS, SHAPES
from cdr.credit import (
    broadcast_advantage,
    inner_step_targets,
    state_measured_advantage,
    terminal_critic_advantage,
)
from cdr.model import bernoulli_log_prob, gaussian_log_prob, sigma_at
from cdr.rewards import grounding_reward, structural_reward
from cdr.train import current_git_sha, device_label, seed_everything

N_OBJECTS = 10
FEAT_DIM = len(COLORS) + len(SHAPES) + 3 + 1  # 8 colors + 3 shapes + (x, y, z) + present = 15
QUESTION_DIM = len(COLORS) + 2  # 8 anchor colors + 2 relations (0=left, 1=right) = 10
N_SHAPES = len(SHAPES)  # 3 (cube, sphere, cylinder)
X_IDX = len(COLORS) + len(SHAPES)  # index 11 is normalized x in [0, 1]


@dataclass
class Lucid3HopConfig:
    seed: int = 0
    k_max: int = 3
    t_max: int = 4
    slot_dim: int = 32
    hidden: int = 128
    sigma: float = 0.25
    gamma: float = 0.99
    clip_eps: float = 0.2
    kl_beta: float = 0.01
    lr: float = 1e-3
    batch_size: int = 64
    group_size: int = 4
    pretrain_steps: int = 400
    steps: int = 1000
    credit: str = "state_measured"
    stop: str = "fixed"
    lambda_ans: float = 1.0
    lambda_ground: float = 0.4
    lambda_struct: float = 0.4
    lambda_comp: float = 0.01


def cache_3hop_path(root: str | Path, split: str, limit: int) -> Path:
    return Path(root) / "cdr_3hop" / f"{split}_{limit}.pt"


def _obj_feat(obj: dict) -> torch.Tensor:
    feat = torch.zeros(FEAT_DIM)
    feat[COLORS.index(obj["color"])] = 1.0
    feat[len(COLORS) + SHAPES.index(obj["shape"])] = 1.0
    px, py, _ = obj["pixel_coords"]
    feat[X_IDX : X_IDX + 3] = torch.tensor(
        [px / 480.0, py / 320.0, obj["3d_coords"][2] / 3.0], dtype=torch.float32
    )
    feat[-1] = 1.0
    return feat


def _scene_3hop_rows(scene: dict) -> list[dict]:
    objects = scene["objects"][:N_OBJECTS]
    if len(objects) < 3:
        return []
    by_color: dict[str, list[int]] = {c: [] for c in COLORS}
    for idx, obj in enumerate(objects):
        by_color[obj["color"]].append(idx)
    unique_colors = [c for c, idxs in by_color.items() if len(idxs) == 1]
    if len(unique_colors) < 2:
        return []

    slots = torch.zeros(N_OBJECTS, FEAT_DIM)
    for idx, obj in enumerate(objects):
        slots[idx] = _obj_feat(obj)

    xs = [obj["pixel_coords"][0] / 480.0 for obj in objects]
    rows = []
    for color_a in unique_colors:
        a_idx = by_color[color_a][0]
        xa = xs[a_idx]
        shape_a = SHAPES.index(objects[a_idx]["shape"])
        for rel_dir in (0, 1):  # 0 = left of A, 1 = right of A
            candidates = [
                j
                for j in range(len(objects))
                if j != a_idx
                and ((xs[j] < xa - 0.04) if rel_dir == 0 else (xs[j] > xa + 0.04))
            ]
            if not candidates:
                continue
            # Closest neighbor in the queried direction
            b_idx = min(candidates, key=lambda j: abs(xs[j] - xa))
            color_b = COLORS.index(objects[b_idx]["color"])
            shape_b = SHAPES.index(objects[b_idx]["shape"])
            q = torch.zeros(QUESTION_DIM)
            q[COLORS.index(color_a)] = 1.0
            q[len(COLORS) + rel_dir] = 1.0
            rows.append(
                {
                    "scene": slots,
                    "question": q,
                    "answer": torch.tensor(shape_b, dtype=torch.long),
                    "slot_a": torch.tensor(a_idx, dtype=torch.long),
                    "slot_b": torch.tensor(b_idx, dtype=torch.long),
                    "color_a": torch.tensor(COLORS.index(color_a), dtype=torch.long),
                    "shape_a": torch.tensor(shape_a, dtype=torch.long),
                    "color_b": torch.tensor(color_b, dtype=torch.long),
                    "shape_b": torch.tensor(shape_b, dtype=torch.long),
                    "rel_dir": torch.tensor(rel_dir, dtype=torch.long),
                }
            )
    return rows


def build_3hop_cache(root: str | Path, split: str, limit: int, seed: int = 0) -> Path:
    dest = cache_3hop_path(root, split, limit)
    if dest.exists():
        return dest
    scenes_path = Path(root) / "scenes" / f"CLEVR_{split}_scenes.json"
    scenes = json.loads(scenes_path.read_text())["scenes"]
    rows: list[dict] = []
    for scene in scenes:
        rows.extend(_scene_3hop_rows(scene))
        if len(rows) >= limit * 4:
            break
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(rows), generator=gen)[:limit]
    chosen = [rows[int(i)] for i in perm]
    blob = {k: torch.stack([r[k] for r in chosen]) for k in chosen[0]}
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, dest)
    return dest


def load_3hop(root: str | Path, split: str, limit: int, device: torch.device) -> dict[str, torch.Tensor]:
    path = build_3hop_cache(root, split, limit, seed=0)
    blob = torch.load(path, weights_only=False, map_location=device)
    return {k: v.to(device) for k, v in blob.items()}


def build_3hop_twins(data: dict[str, torch.Tensor], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Construct 3-hop counterfactual twins targeting each of the 3 reasoning states:
    - flip_anchor (state 0): Move anchor A across another object C of a different shape so C becomes the closest neighbor in direction rel_dir.
    - flip_neighbor (state 1): Move another object C (with shape_C != shape_B) between A and B so C becomes the closest neighbor in direction rel_dir.
    - flip_shape (state 2): Change target neighbor B's shape to a different shape without moving any coordinates.
    - stay (invariance control): Perturb B's x-coordinate slightly while keeping it the closest neighbor to A.
    - move_other (irrelevant control): Move a distractor object D != A, B to the opposite side of A.
    """
    g = torch.Generator(device=data["scene"].device).manual_seed(seed)
    scene = data["scene"]
    question = data["question"]
    ans = data["answer"]
    slot_a = data["slot_a"]
    slot_b = data["slot_b"]
    rel_dir = data["rel_dir"]
    bsz = scene.shape[0]
    rows = torch.arange(bsz, device=scene.device)
    xa = scene[rows, slot_a, X_IDX]
    xb = scene[rows, slot_b, X_IDX]
    present = scene[..., -1] > 0

    # Find a third present object C with a different shape than B
    slot_shapes = scene[..., len(COLORS) : len(COLORS) + N_SHAPES].argmax(dim=-1)
    diff_shape = present & (slot_shapes != ans[:, None])
    diff_shape[rows, slot_a] = False
    diff_shape[rows, slot_b] = False
    has_c = diff_shape.any(dim=-1)
    weights_c = diff_shape.float() + (~has_c)[:, None].float()
    slot_c = torch.multinomial(weights_c, 1, generator=g).squeeze(-1)
    xc = scene[rows, slot_c, X_IDX]
    yc = slot_shapes[rows, slot_c]

    out = {}

    # 1. flip_anchor: move A just to the other side of C so C is now the closest neighbor in rel_dir
    s_anchor = scene.clone()
    offset = torch.where(rel_dir == 1, torch.full_like(xa, -0.06), torch.full_like(xa, 0.06))
    new_xa = (xc + offset).clamp(0.04, 0.96)
    s_anchor[rows, slot_a, X_IDX] = new_xa
    # Also push old B far away in the opposite direction so C is unambiguously closest
    far_x = torch.where(rel_dir == 1, torch.full_like(xb, 0.02), torch.full_like(xb, 0.98))
    s_anchor[rows, slot_b, X_IDX] = far_x
    valid_anchor = has_c & (yc != ans) & ((xc > 0.12) if True else has_c)
    out["flip_anchor"] = {
        "scene": s_anchor,
        "question": question,
        "answer": yc,
        "slot_a": slot_a,
        "slot_b": slot_c,
        "valid": valid_anchor & (yc != ans),
    }

    # 2. flip_neighbor: move C to sit right between A and B (at xa +/- 0.05) while pushing B further
    s_neigh = scene.clone()
    step_dir = torch.where(rel_dir == 1, torch.full_like(xa, 0.05), torch.full_like(xa, -0.05))
    far_b = torch.where(rel_dir == 1, (xa + 0.25).clamp(max=0.97), (xa - 0.25).clamp(min=0.03))
    s_neigh[rows, slot_c, X_IDX] = (xa + step_dir).clamp(0.03, 0.97)
    s_neigh[rows, slot_b, X_IDX] = far_b
    valid_neigh = has_c & (yc != ans) & ((xa < 0.85) | (rel_dir == 0)) & ((xa > 0.15) | (rel_dir == 1))
    out["flip_neighbor"] = {
        "scene": s_neigh,
        "question": question,
        "answer": yc,
        "slot_a": slot_a,
        "slot_b": slot_c,
        "valid": valid_neigh,
    }

    # 3. flip_shape: keep all object positions identical, only flip B's shape one-hot to (ans + 1) % 3
    s_shape = scene.clone()
    new_shape = (ans + 1) % N_SHAPES
    s_shape[rows, slot_b, len(COLORS) : len(COLORS) + N_SHAPES] = F.one_hot(
        new_shape, N_SHAPES
    ).to(scene.dtype)
    out["flip_shape"] = {
        "scene": s_shape,
        "question": question,
        "answer": new_shape,
        "slot_a": slot_a,
        "slot_b": slot_b,
        "valid": torch.ones(bsz, dtype=torch.bool, device=scene.device),
    }

    # 4. stay control: nudge B by a small delta (0.015) keeping relative order unchanged
    s_stay = scene.clone()
    nudge = torch.where(rel_dir == 1, torch.full_like(xb, 0.015), torch.full_like(xb, -0.015))
    s_stay[rows, slot_b, X_IDX] = (xb + nudge).clamp(0.02, 0.98)
    out["stay"] = {
        "scene": s_stay,
        "question": question,
        "answer": ans,
        "slot_a": slot_a,
        "slot_b": slot_b,
        "valid": torch.ones(bsz, dtype=torch.bool, device=scene.device),
    }

    # 5. move_other control: move C to the non-queried side of A so it cannot affect the answer
    s_other = scene.clone()
    opp_x = torch.where(rel_dir == 1, (xa - 0.15).clamp(min=0.02), (xa + 0.15).clamp(max=0.98))
    s_other[rows, slot_c, X_IDX] = opp_x
    out["move_other"] = {
        "scene": s_other,
        "question": question,
        "answer": ans,
        "slot_a": slot_a,
        "slot_b": slot_b,
        "valid": has_c,
    }
    return out


class Lucid3HopModel(nn.Module):
    """Two-clock latent diffusion reasoner for K=3 multi-hop chains with human-readable state probes."""

    def __init__(self, cfg: Lucid3HopConfig):
        super().__init__()
        self.cfg = cfg
        h, d = cfg.hidden, cfg.slot_dim
        self.slot_embed = nn.Sequential(nn.Linear(FEAT_DIM, h), nn.GELU(), nn.Linear(h, h))
        self.question_embed = nn.Sequential(nn.Linear(QUESTION_DIM, h), nn.GELU(), nn.Linear(h, h))
        self.latent_embed = nn.Linear(d, h)
        self.prefix_embed = nn.Linear(d, h)
        self.time_embed = nn.Embedding(cfg.t_max + 1, h)
        self.state_embed = nn.Embedding(cfg.k_max + 1, h)

        self.pointer_query = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.pointer_key = nn.Linear(h, h)
        self.pointer_rel = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, 1))
        self.slot_value = nn.Linear(h, h)
        self.clean_head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, d))

        self.decode_head = nn.Sequential(
            nn.Linear(h + cfg.k_max * d, h),
            nn.GELU(),
            nn.Linear(h, N_SHAPES),
        )
        self.value_head = nn.Sequential(nn.Linear(h + d + h, h), nn.Tanh(), nn.Linear(h, 1))
        self.reason_head = nn.Linear(h + d + h, 1)
        self.denoise_head = nn.Linear(d + h + h + h, 1)

        # Per-state human-readable probe heads (D_1, D_2, D_3 on pages 7-8 of LUCID PDF)
        self.probe_color_a = nn.Linear(d, len(COLORS))
        self.probe_shape_a = nn.Linear(d, N_SHAPES)
        self.probe_xa = nn.Linear(d, 1)
        self.probe_color_b = nn.Linear(d, len(COLORS))
        self.probe_rel = nn.Linear(d, 2)
        self.probe_xb = nn.Linear(d, 1)
        self.probe_shape_b = nn.Linear(d, N_SHAPES)
        self.struct_head = nn.Linear(d, 6)

        # Frozen grounding projection per state: projects [color_oh(8), shape_oh(3), coords(3)] -> d
        g_proj = torch.randn(14, d) / math.sqrt(14.0)
        self.register_buffer("ground_proj", g_proj)
        object.__setattr__(self, "_reference", None)

    def encode(self, scene: torch.Tensor, question: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        present = scene[..., -1] > 0
        tokens = self.slot_embed(scene) * present.unsqueeze(-1).to(scene.dtype)
        h = self.question_embed(question)
        return tokens, h, present

    def pointer_scores(
        self, tokens: torch.Tensor, present: torch.Tensor, h: torch.Tensor, prefix: torch.Tensor, k: int
    ) -> torch.Tensor:
        idx = torch.full((tokens.shape[0],), k, dtype=torch.long, device=tokens.device)
        q = self.pointer_query(h + self.prefix_embed(prefix) + self.state_embed(idx))
        keys = self.pointer_key(tokens)
        scores = torch.einsum("bnh,bh->bn", keys, q) / math.sqrt(tokens.shape[-1])
        # Pairwise spatial relation interaction with prefix for k >= 1
        rel_interact = self.pointer_rel(torch.cat([tokens, self.prefix_embed(prefix).unsqueeze(1).expand_as(tokens), h.unsqueeze(1).expand_as(tokens)], dim=-1)).squeeze(-1)
        if k > 0:
            scores = scores + rel_interact
        return scores.masked_fill(~present, -1e9)

    def transition_mean(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        tokens: torch.Tensor,
        present: torch.Tensor,
        h: torch.Tensor,
        prefix: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.pointer_scores(tokens, present, h, prefix, k)
        probs = torch.softmax(scores, dim=-1)
        hard = F.one_hot(probs.argmax(dim=-1), probs.shape[-1]).to(probs.dtype)
        weights = hard + probs - probs.detach()
        read_vec = torch.einsum("bn,bnh->bh", weights, self.slot_value(tokens))
        idx = torch.full((tokens.shape[0],), k, dtype=torch.long, device=tokens.device)
        ctx = F.gelu(
            self.latent_embed(latent)
            + self.time_embed(t)
            + h
            + self.prefix_embed(prefix)
            + self.state_embed(idx)
        )
        clean = self.clean_head(torch.cat([read_vec, ctx], dim=-1))
        beta = 0.5 * t.to(latent.dtype).unsqueeze(-1) / float(self.cfg.t_max)
        mean = (1.0 - beta) * latent + beta * clean
        return mean, probs

    def decode(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        masked = states * valid.to(states.dtype).unsqueeze(-1)
        if masked.shape[1] < self.cfg.k_max:
            pad = masked.new_zeros(masked.shape[0], self.cfg.k_max - masked.shape[1], masked.shape[2])
            masked = torch.cat([masked, pad], dim=1)
        flat = masked.reshape(states.shape[0], -1)
        return self.decode_head(torch.cat([h, flat], dim=-1))

    def pool(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        m = valid.to(states.dtype).unsqueeze(-1)
        return (states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def values(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        out = []
        running = torch.zeros_like(valid)
        for k in range(states.shape[1]):
            running = running.clone()
            running[:, k] = valid[:, k]
            pooled = self.pool(states, running)
            idx = running.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
            feat = torch.cat([h, pooled, self.state_embed(idx)], dim=-1)
            out.append(self.value_head(feat).squeeze(-1))
        return torch.stack(out, dim=1)

    def reason_logit(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(states, valid)
        idx = valid.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
        return self.reason_head(torch.cat([h, pooled, self.state_embed(idx)], dim=-1)).squeeze(-1)

    def denoise_logit(
        self, latent: torch.Tensor, t: torch.Tensor, h: torch.Tensor, prefix: torch.Tensor
    ) -> torch.Tensor:
        return self.denoise_head(
            torch.cat([latent, h, self.time_embed(t), self.prefix_embed(prefix)], dim=-1)
        ).squeeze(-1)

    def target_slot_for_state(self, batch: dict[str, torch.Tensor], k: int) -> torch.Tensor:
        if k == 0:
            return batch["slot_a"]
        return batch["slot_b"]

    def state_ground_target(self, batch: dict[str, torch.Tensor], k: int) -> torch.Tensor:
        rows = torch.arange(batch["scene"].shape[0], device=batch["scene"].device)
        if k == 0:
            sfeat = batch["scene"][rows, batch["slot_a"], :14].clone() * 2.0 - 1.0
            sfeat[:, X_IDX : X_IDX + 3] *= 3.0
            return sfeat @ self.ground_proj
        if k == 1:
            sfeat = torch.zeros(batch["scene"].shape[0], 14, device=batch["scene"].device)
            sfeat[:, : len(COLORS)] = batch["scene"][rows, batch["slot_b"], : len(COLORS)] * 2.0 - 1.0
            sfeat[:, X_IDX : X_IDX + 3] = (batch["scene"][rows, batch["slot_b"], X_IDX : X_IDX + 3] * 2.0 - 1.0) * 3.0
            return sfeat @ self.ground_proj
        sfeat = torch.zeros(batch["scene"].shape[0], 14, device=batch["scene"].device)
        sfeat[:, len(COLORS) : len(COLORS) + N_SHAPES] = (
            batch["scene"][rows, batch["slot_b"], len(COLORS) : len(COLORS) + N_SHAPES] * 3.0
        )
        return sfeat @ self.ground_proj

    def state_struct_target(self, batch: dict[str, torch.Tensor], k: int) -> torch.Tensor:
        rows = torch.arange(batch["scene"].shape[0], device=batch["scene"].device)
        if k == 0:
            x = batch["scene"][rows, batch["slot_a"], X_IDX]
            return (x.clamp(0.0, 0.999) * 6).to(torch.long)
        if k == 1:
            x = batch["scene"][rows, batch["slot_b"], X_IDX]
            return (x.clamp(0.0, 0.999) * 6).to(torch.long)
        return batch["shape_b"]

    def human_readable_interpretation(self, states: torch.Tensor, example_idx: int = 0) -> list[str]:
        """Generate the 3 human-readable thought interpretations shown on Pages 7-8 of LUCID PDF."""
        z = states[example_idx]
        ca = COLORS[int(self.probe_color_a(z[0]).argmax())]
        sa = SHAPES[int(self.probe_shape_a(z[0]).argmax())]
        xa = float(self.probe_xa(z[0]).item())
        lines = [f"z^(1) [State 1]: Anchor is a {ca} {sa} at x={xa:.2f}"]
        if z.shape[0] > 1:
            cb = COLORS[int(self.probe_color_b(z[1]).argmax())]
            rel = "right" if int(self.probe_rel(z[1]).argmax()) == 1 else "left"
            xb = float(self.probe_xb(z[1]).item())
            lines.append(
                f"z^(2) [State 2]: The {cb} object (x={xb:.2f}) is positioned to the {rel} of the {ca} {sa}"
            )
        if z.shape[0] > 2:
            cb2 = COLORS[int(self.probe_color_b(z[min(1, z.shape[0] - 1)]).argmax())]
            sb = SHAPES[int(self.probe_shape_b(z[2]).argmax())]
            lines.append(f"z^(3) [State 3]: The requested target object is the {cb2} {sb}")
        return lines

    def freeze_reference(self) -> None:
        ref = copy.deepcopy(self)
        object.__setattr__(ref, "_reference", None)
        for p in ref.parameters():
            p.requires_grad_(False)
        ref.eval()
        object.__setattr__(self, "_reference", ref)

    @property
    def reference(self) -> "Lucid3HopModel | None":
        return self.__dict__.get("_reference")


@torch.no_grad()
def sample_3hop_rollout(
    model: Lucid3HopModel, batch: dict[str, torch.Tensor], cfg: Lucid3HopConfig
) -> dict[str, torch.Tensor]:
    device = batch["scene"].device
    bsz = batch["scene"].shape[0]
    k_max, t_max, d = cfg.k_max, cfg.t_max, cfg.slot_dim
    reason_stop = cfg.stop in ("reason", "both")
    denoise_stop = cfg.stop in ("denoise", "both")
    tokens, h, present = model.encode(batch["scene"], batch["question"])

    states = torch.zeros(bsz, k_max, d, device=device)
    valid = torch.zeros(bsz, k_max, dtype=torch.bool, device=device)
    step_mask = torch.zeros(bsz, k_max, t_max, dtype=torch.bool, device=device)
    z_in = torch.zeros(bsz, k_max, t_max, d, device=device)
    z_out = torch.zeros_like(z_in)
    t_index = torch.zeros(bsz, k_max, t_max, dtype=torch.long, device=device)
    boundary = torch.full((bsz, k_max), -1, dtype=torch.long, device=device)
    halt_action = torch.full((bsz, k_max, t_max), -1, dtype=torch.long, device=device)

    generating = torch.ones(bsz, dtype=torch.bool, device=device)
    for k in range(k_max):
        if k > 0 and reason_stop:
            logit = model.reason_logit(states, valid.clone(), h)
            draw = torch.bernoulli(torch.sigmoid(logit)).to(torch.long)
            boundary[:, k] = torch.where(generating, draw, torch.full_like(draw, -1))
            generating = generating & draw.eq(0)
        if not bool(generating.any()):
            break
        latent = torch.randn(bsz, d, device=device)
        denoising = generating.clone()
        prefix = model.pool(states, valid)
        for step in range(t_max):
            t_val = t_max - step
            t_now = torch.full((bsz,), t_val, dtype=torch.long, device=device)
            if step > 0 and denoise_stop:
                logit = model.denoise_logit(latent, t_now, h, prefix)
                halt = torch.bernoulli(torch.sigmoid(logit)).to(torch.long)
                halt_action[:, k, step] = torch.where(denoising, halt, torch.full_like(halt, -1))
                z_in[:, k, step] = latent
                t_index[:, k, step] = t_val
                denoising = denoising & halt.eq(0)
            if not bool(denoising.any()):
                break
            mean, _ = model.transition_mean(latent, t_now, tokens, present, h, prefix, k)
            sig = sigma_at(t_now, t_max, cfg.sigma)
            nxt = mean + sig.unsqueeze(-1) * torch.randn_like(latent)
            z_in[:, k, step] = latent
            z_out[:, k, step] = torch.where(denoising.unsqueeze(-1), nxt, latent)
            step_mask[:, k, step] = denoising
            t_index[:, k, step] = t_val
            latent = torch.where(denoising.unsqueeze(-1), nxt, latent)
        states[:, k] = latent
        valid[:, k] = generating

    inner_steps = step_mask.to(torch.float32).sum(dim=-1)
    cost = (valid.to(torch.float32) * (1.0 + inner_steps)).sum(dim=-1)
    return {
        "states": states,
        "valid": valid,
        "step_mask": step_mask,
        "z_in": z_in,
        "z_out": z_out,
        "t_index": t_index,
        "boundary": boundary,
        "halt_action": halt_action,
        "inner_steps": inner_steps,
        "cost": cost,
        "h": h,
    }


def _log_prob_and_kl(
    model: Lucid3HopModel,
    rollout: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: Lucid3HopConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, h, present = model.encode(batch["scene"], batch["question"])
    bsz, k_max, t_max, _ = rollout["z_in"].shape
    log_rho = torch.zeros(bsz, k_max, device=tokens.device)
    reason_stop = cfg.stop in ("reason", "both")
    denoise_stop = cfg.stop in ("denoise", "both")
    kl_total = torch.zeros((), device=tokens.device)
    kl_count = torch.zeros((), device=tokens.device)

    for k in range(k_max):
        before = torch.zeros_like(rollout["valid"])
        if k > 0:
            before[:, :k] = rollout["valid"][:, :k]
        prefix = model.pool(rollout["states"], before)
        for step in range(t_max):
            t_now = rollout["t_index"][:, k, step]
            if denoise_stop:
                dec = rollout["halt_action"][:, k, step]
                act = dec >= 0
                if bool(act.any()):
                    logit = model.denoise_logit(rollout["z_in"][:, k, step], t_now, h, prefix)
                    lp = bernoulli_log_prob(logit, dec.clamp_min(0))
                    log_rho[:, k] = log_rho[:, k] + torch.where(act, lp, torch.zeros_like(lp))
            take = rollout["step_mask"][:, k, step]
            if not bool(take.any()):
                continue
            mean, _ = model.transition_mean(
                rollout["z_in"][:, k, step], t_now, tokens, present, h, prefix, k
            )
            sig = sigma_at(t_now, cfg.t_max, cfg.sigma)
            lp = gaussian_log_prob(
                rollout["z_out"][:, k, step].unsqueeze(1), mean.unsqueeze(1), sig
            )
            log_rho[:, k] = log_rho[:, k] + torch.where(take, lp, torch.zeros_like(lp))
            if model.reference is not None:
                ref_tokens, ref_h, ref_present = model.reference.encode(batch["scene"], batch["question"])
                ref_mean, _ = model.reference.transition_mean(
                    rollout["z_in"][:, k, step], t_now, ref_tokens, ref_present, ref_h, prefix, k
                )
                step_kl = (0.5 * ((mean - ref_mean) ** 2) / (sig.unsqueeze(-1) ** 2)).sum(dim=-1)
                kl_total = kl_total + torch.where(take, step_kl, torch.zeros_like(step_kl)).sum()
                kl_count = kl_count + take.to(step_kl.dtype).sum()
        if reason_stop and k > 0:
            dec = rollout["boundary"][:, k]
            act = dec >= 0
            if bool(act.any()):
                logit = model.reason_logit(rollout["states"], before, h)
                lp = bernoulli_log_prob(logit, dec.clamp_min(0))
                log_rho[:, k - 1] = log_rho[:, k - 1] + torch.where(act, lp, torch.zeros_like(lp))

    return log_rho * rollout["valid"].to(log_rho.dtype), kl_total / kl_count.clamp_min(1.0)


def _expand_batch(batch: dict[str, torch.Tensor], group_size: int) -> dict[str, torch.Tensor]:
    return {k: v.repeat_interleave(group_size, dim=0) for k, v in batch.items()}


def pretrain_3hop_step(
    model: Lucid3HopModel, batch: dict[str, torch.Tensor], cfg: Lucid3HopConfig
) -> torch.Tensor:
    tokens, h, present = model.encode(batch["scene"], batch["question"])
    bsz = batch["scene"].shape[0]
    t = torch.full((bsz,), cfg.t_max, dtype=torch.long, device=tokens.device)
    prefix = torch.zeros(bsz, cfg.slot_dim, device=tokens.device)
    latent = torch.randn(bsz, cfg.slot_dim, device=tokens.device)
    mean0, _ = model.transition_mean(latent, t, tokens, present, h, prefix, 0)
    tgt0 = model.state_ground_target(batch, 0).detach()
    loss = F.mse_loss(mean0, tgt0)
    scores0 = model.pointer_scores(tokens, present, h, prefix, 0)
    loss = loss + F.cross_entropy(scores0, batch["slot_a"])
    states = torch.zeros(bsz, cfg.k_max, cfg.slot_dim, device=tokens.device)
    states[:, 0] = mean0.detach()
    valid = torch.zeros(bsz, cfg.k_max, dtype=torch.bool, device=tokens.device)
    valid[:, 0] = True
    loss = loss + F.cross_entropy(model.decode(states, valid, h), batch["answer"])
    return loss


def rl_3hop_step(
    model: Lucid3HopModel, batch: dict[str, torch.Tensor], cfg: Lucid3HopConfig
) -> dict[str, float]:
    grouped = _expand_batch(batch, cfg.group_size)
    rollout = sample_3hop_rollout(model, grouped, cfg)
    bsz, k_max = rollout["valid"].shape
    device = grouped["scene"].device

    r_ans = torch.zeros(bsz, k_max, device=device)
    r_ground = torch.zeros_like(r_ans)
    r_struct = torch.zeros_like(r_ans)
    lengths = rollout["valid"].to(torch.long).sum(dim=-1).clamp_min(1)
    last = lengths - 1

    with torch.no_grad():
        for k in range(k_max):
            alive = rollout["valid"][:, k]
            if not bool(alive.any()):
                continue
            g_tgt = model.state_ground_target(grouped, k)
            s_tgt = model.state_struct_target(grouped, k)
            r_ground[:, k] = grounding_reward(rollout["states"][:, k], g_tgt)
            s_pred = model.struct_head(rollout["states"][:, k]).argmax(dim=-1)
            r_struct[:, k] = structural_reward(s_pred, s_tgt)
            is_last = last.eq(k) & alive
            if bool(is_last.any()):
                pref = rollout["valid"].clone()
                pref[:, k + 1 :] = False
                pred = model.decode(rollout["states"], pref, rollout["h"]).argmax(dim=-1)
                scored = (pred == grouped["answer"]).to(torch.float32)
                r_ans[:, k] = torch.where(is_last, scored, torch.zeros_like(scored))

    measured = cfg.lambda_ans * r_ans + cfg.lambda_ground * r_ground + cfg.lambda_struct * r_struct
    step_cost = rollout["valid"].to(measured.dtype) * (1.0 + rollout["inner_steps"])
    optimized = measured - cfg.lambda_comp * step_cost
    terminal = r_ans[torch.arange(bsz, device=device), last]
    terminal_with_cost = terminal - cfg.lambda_comp * step_cost.sum(dim=-1)

    values = model.values(rollout["states"], rollout["valid"], rollout["h"])
    value_target = None
    if cfg.credit == "broadcast":
        adv = broadcast_advantage(terminal_with_cost, rollout["valid"], cfg.group_size)
    elif cfg.credit == "terminal_critic":
        adv, value_target = terminal_critic_advantage(
            terminal_with_cost, rollout["valid"], values, cfg.gamma
        )
    else:
        adv, value_target = state_measured_advantage(optimized, rollout["valid"], values, cfg.gamma)
        if cfg.credit == "inner_step":
            inner_vals = values.unsqueeze(-1).expand(-1, -1, cfg.t_max)
            inner_adv, _ = inner_step_targets(
                optimized, rollout["step_mask"], inner_vals, cfg.gamma
            )
            m = rollout["step_mask"].to(inner_adv.dtype)
            adv = (inner_adv * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)

    with torch.no_grad():
        old_lp, _ = _log_prob_and_kl(model, rollout, grouped, cfg)
    new_lp, kl = _log_prob_and_kl(model, rollout, grouped, cfg)
    ratio = torch.exp((new_lp - old_lp).clamp(-20, 20))
    adv_d = adv.detach()
    if int(rollout["valid"].sum()) > 1:
        act_adv = adv_d[rollout["valid"]]
        adv_d = (adv_d - act_adv.mean()) / act_adv.std(unbiased=False).clamp_min(1e-5)
    surr = torch.minimum(ratio * adv_d, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_d)
    pg_loss = -(surr * rollout["valid"].to(surr.dtype)).sum() / rollout["valid"].to(surr.dtype).sum().clamp_min(1.0)
    pg_loss = pg_loss + cfg.kl_beta * kl

    tokens, h, present = model.encode(grouped["scene"], grouped["question"])
    ans_loss = F.cross_entropy(model.decode(rollout["states"].detach(), rollout["valid"], h), grouped["answer"])
    val_loss = torch.zeros((), device=device)
    if value_target is not None:
        v_pred = model.values(rollout["states"].detach(), rollout["valid"], h.detach())
        vm = rollout["valid"].to(v_pred.dtype)
        val_loss = ((v_pred - value_target.detach()) ** 2 * vm).sum() / vm.sum().clamp_min(1.0)

    # Per-state verifier & human-readable probe training
    verifier_loss = torch.zeros((), device=device)
    use_verifier = cfg.credit in ("state_measured", "inner_step") and (
        cfg.lambda_ground > 0.0 or cfg.lambda_struct > 0.0
    )
    if use_verifier:
        states_built = []
        for k in range(cfg.k_max):
            lat = rollout["z_in"][:, k, 0]
            pref = (
                torch.stack(states_built, dim=1).mean(dim=1)
                if states_built
                else torch.zeros(bsz, cfg.slot_dim, device=device)
            )
            for s in range(cfg.t_max):
                t_now = torch.full((bsz,), cfg.t_max - s, dtype=torch.long, device=device)
                lat, _ = model.transition_mean(lat, t_now, tokens, present, h, pref, k)
            states_built.append(lat)
            g_tgt = model.state_ground_target(grouped, k).detach()
            s_tgt = model.state_struct_target(grouped, k)
            slot_tgt = model.target_slot_for_state(grouped, k)
            p_scores = model.pointer_scores(tokens, present, h, pref, k)
            verifier_loss = (
                verifier_loss
                + cfg.lambda_ground * F.mse_loss(lat, g_tgt)
                + cfg.lambda_ground * F.cross_entropy(p_scores, slot_tgt)
                + cfg.lambda_struct * F.cross_entropy(model.struct_head(lat), s_tgt)
            )
        full_s = torch.stack(states_built, dim=1)
        full_v = torch.ones(bsz, cfg.k_max, dtype=torch.bool, device=device)
        verifier_loss = verifier_loss + F.cross_entropy(model.decode(full_s, full_v, h), grouped["answer"])
        if cfg.stop in ("denoise", "both") and cfg.t_max > 1:
            for k in range(cfg.k_max):
                pref = (
                    full_s[:, :k].mean(dim=1).detach()
                    if k > 0
                    else torch.zeros(bsz, cfg.slot_dim, device=device)
                )
                g_tgt = model.state_ground_target(grouped, k).detach()
                for step in range(1, cfg.t_max):
                    t_now = torch.full((bsz,), cfg.t_max - step, dtype=torch.long, device=device)
                    zin = rollout["z_in"][:, k, step].detach()
                    with torch.no_grad():
                        cos = F.cosine_similarity(zin, g_tgt, dim=-1)
                        halt_tgt = ((step == cfg.t_max - 1) & (cos > 0.72)).float()
                    d_logit = model.denoise_logit(zin, t_now, h.detach(), pref)
                    verifier_loss = verifier_loss + 0.1 * F.binary_cross_entropy_with_logits(
                        d_logit, halt_tgt
                    )

    # Train detached human-readable interpretation probes on committed states (does not affect policy gradients)
    rows = torch.arange(bsz, device=device)
    xa = grouped["scene"][rows, grouped["slot_a"], X_IDX]
    xb = grouped["scene"][rows, grouped["slot_b"], X_IDX]
    z0 = rollout["states"][:, 0].detach()
    probe_loss = (
        F.cross_entropy(model.probe_color_a(z0), grouped["color_a"])
        + F.cross_entropy(model.probe_shape_a(z0), grouped["shape_a"])
        + F.mse_loss(model.probe_xa(z0).squeeze(-1), xa)
    )
    if cfg.k_max > 1:
        z1 = rollout["states"][:, 1].detach()
        probe_loss = (
            probe_loss
            + F.cross_entropy(model.probe_color_b(z1), grouped["color_b"])
            + F.cross_entropy(model.probe_rel(z1), grouped["rel_dir"])
            + F.mse_loss(model.probe_xb(z1).squeeze(-1), xb)
        )
    if cfg.k_max > 2:
        z2 = rollout["states"][:, 2].detach()
        probe_loss = probe_loss + F.cross_entropy(model.probe_shape_b(z2), grouped["shape_b"])

    total_loss = pg_loss + ans_loss + val_loss + verifier_loss + 0.2 * probe_loss
    with torch.no_grad():
        acc = (
            model.decode(rollout["states"], rollout["valid"], rollout["h"]).argmax(dim=-1)
            == grouped["answer"]
        ).float().mean()
    return {
        "loss": total_loss,
        "accuracy": float(acc),
        "cost": float(rollout["cost"].mean()),
    }


@torch.no_grad()
def _fixed_3hop_rollout(
    model: Lucid3HopModel,
    scene: torch.Tensor,
    question: torch.Tensor,
    cfg: Lucid3HopConfig,
    z_init: torch.Tensor,
    step_noise: torch.Tensor,
    patch: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = scene.shape[0]
    k_max, t_max, d = cfg.k_max, cfg.t_max, cfg.slot_dim
    tokens, h, present = model.encode(scene, question)
    states = torch.zeros(bsz, k_max, d, device=scene.device)
    valid = torch.zeros(bsz, k_max, dtype=torch.bool, device=scene.device)
    traj = torch.zeros(bsz, k_max, t_max + 1, d, device=scene.device)
    picked_slots = torch.zeros(bsz, k_max, dtype=torch.long, device=scene.device)

    for k in range(k_max):
        prefix = model.pool(states, valid)
        latent = z_init[k].clone()
        if patch is not None and patch[0] == k and patch[1] == 0:
            latent = patch[2].clone()
        traj[:, k, 0] = latent
        for s in range(t_max):
            t_now = torch.full((bsz,), t_max - s, dtype=torch.long, device=scene.device)
            mean, probs = model.transition_mean(latent, t_now, tokens, present, h, prefix, k)
            sig = sigma_at(t_now, t_max, cfg.sigma)
            latent = mean + sig.unsqueeze(-1) * step_noise[k, s]
            if patch is not None and patch[0] == k and patch[1] == s + 1:
                latent = patch[2].clone()
            traj[:, k, s + 1] = latent
            if s == t_max - 1:
                picked_slots[:, k] = probs.argmax(dim=-1)
        states[:, k] = latent
        valid[:, k] = True
    return states, traj, h, picked_slots


@torch.no_grad()
def evaluate_3hop(
    model: Lucid3HopModel, val_data: dict[str, torch.Tensor], cfg: Lucid3HopConfig, seed: int = 0
) -> dict[str, object]:
    model.eval()
    rollout = sample_3hop_rollout(model, val_data, cfg)
    preds = model.decode(rollout["states"], rollout["valid"], rollout["h"]).argmax(dim=-1)
    acc = float((preds == val_data["answer"]).float().mean())
    cost = float(rollout["cost"].mean())
    n_val = int(val_data["answer"].shape[0])
    se = math.sqrt(acc * (1.0 - acc) / max(n_val, 1))

    # Common-random-numbers 3-state twin evaluation
    device = val_data["scene"].device
    gen = torch.Generator(device=device).manual_seed(seed + 101)
    z_init = torch.randn(cfg.k_max, n_val, cfg.slot_dim, generator=gen, device=device)
    step_noise = torch.randn(cfg.k_max, cfg.t_max, n_val, cfg.slot_dim, generator=gen, device=device)

    base_states, base_traj, h, picked = _fixed_3hop_rollout(
        model, val_data["scene"], val_data["question"], cfg, z_init, step_noise
    )
    all_valid = torch.ones(n_val, cfg.k_max, dtype=torch.bool, device=device)
    base_pred = model.decode(base_states, all_valid, h).argmax(dim=-1)

    causal: dict[str, object] = {}
    for k in range(cfg.k_max):
        causal[f"read_A_state{k}"] = float((picked[:, k] == val_data["slot_a"]).float().mean())
        causal[f"read_B_state{k}"] = float((picked[:, k] == val_data["slot_b"]).float().mean())

    # Probe accuracies across inner steps t=T..0 (matching pages 7-8 of LUCID PDF)
    probe_trace: dict[str, list[float]] = {"probe_color_a": [], "probe_rel": [], "probe_shape_b": []}
    for i in range(cfg.t_max + 1):
        z0_i = base_traj[:, 0, i]
        probe_trace["probe_color_a"].append(
            float((model.probe_color_a(z0_i).argmax(-1) == val_data["color_a"]).float().mean())
        )
        if cfg.k_max > 1:
            z1_i = base_traj[:, 1, i]
            probe_trace["probe_rel"].append(
                float((model.probe_rel(z1_i).argmax(-1) == val_data["rel_dir"]).float().mean())
            )
        if cfg.k_max > 2:
            z2_i = base_traj[:, 2, i]
            probe_trace["probe_shape_b"].append(
                float((model.probe_shape_b(z2_i).argmax(-1) == val_data["shape_b"]).float().mean())
            )
    causal["probe_trace"] = probe_trace
    sample_idx = 0
    if cfg.k_max >= 2:
        xa_p = model.probe_xa(base_states[:, 0]).squeeze(-1)
        xb_p = model.probe_xb(base_states[:, 1]).squeeze(-1)
        rel_p = model.probe_rel(base_states[:, 1]).argmax(dim=-1)
        consistent = (base_pred == val_data["answer"]) & (
            ((rel_p == 0) & (xb_p < xa_p - 0.02)) | ((rel_p == 1) & (xb_p > xa_p + 0.02))
        )
        if bool(consistent.any()):
            sample_idx = int(torch.nonzero(consistent, as_tuple=False)[0].item())
    causal["sample_interpretation"] = model.human_readable_interpretation(base_states, sample_idx)

    tw = build_3hop_twins(val_data, seed=seed)
    for name, t_dict in tw.items():
        t_states, t_traj, t_h, _ = _fixed_3hop_rollout(
            model, t_dict["scene"], t_dict["question"], cfg, z_init, step_noise
        )
        t_pred = model.decode(t_states, all_valid, t_h).argmax(dim=-1)
        mask = t_dict["valid"] & (base_pred == val_data["answer"]) & (t_pred == t_dict["answer"])
        if int(mask.sum()) == 0:
            mask = t_dict["valid"]
        for k in range(cfg.k_max):
            # In a sequential chain z^(1) -> z^(2) -> z^(3), intervening on state k at committed step (i = t_max)
            # and re-running downstream states k+1..K-1 measures the true causal effect IIA_k of state k!
            p_states_k, _, _, _ = _fixed_3hop_rollout(
                model,
                val_data["scene"],
                val_data["question"],
                cfg,
                z_init,
                step_noise,
                patch=(k, cfg.t_max, t_states[:, k]),
            )
            p_swap = model.decode(p_states_k, all_valid, h).argmax(dim=-1)
            tgt = t_dict["answer"] if name.startswith("flip") else base_pred
            key = f"iia_state{k}_{name}" if name.startswith("flip") else f"ctrl_{name}_state{k}"
            causal[key] = float((p_swap == tgt)[mask].float().mean())
            if name.startswith("flip"):
                curve = []
                for i in range(cfg.t_max + 1):
                    p_states, _, _, _ = _fixed_3hop_rollout(
                        model,
                        val_data["scene"],
                        val_data["question"],
                        cfg,
                        z_init,
                        step_noise,
                        patch=(k, i, t_traj[:, k, i]),
                    )
                    p_i = model.decode(p_states, all_valid, h).argmax(dim=-1)
                    curve.append(float((p_i == t_dict["answer"])[mask].float().mean()))
                causal[f"clock_state{k}_{name}"] = curve
        p_all = model.decode(t_states, all_valid, h).argmax(dim=-1)
        tgt_all = t_dict["answer"] if name.startswith("flip") else base_pred
        causal[f"swap_all_{name}"] = float((p_all == tgt_all)[mask].float().mean())

    return {
        "accuracy": acc,
        "val_se": se,
        "mean_cost": cost,
        "n_val": n_val,
        "causal": causal,
    }


def train_3hop(
    cfg: Lucid3HopConfig,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    out_dir: Path | None = None,
    method: str | None = None,
) -> dict[str, object]:
    seed_everything(cfg.seed, deterministic=True)
    device = train_data["scene"].device
    model = Lucid3HopModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n_train = train_data["scene"].shape[0]
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    def sample_batch() -> dict[str, torch.Tensor]:
        idx = torch.randint(0, n_train, (cfg.batch_size,), generator=gen, device=device)
        return {k: v[idx] for k, v in train_data.items()}

    for _ in range(cfg.pretrain_steps):
        opt.zero_grad(set_to_none=True)
        loss = pretrain_3hop_step(model, sample_batch(), cfg)
        loss.backward()
        opt.step()

    model.freeze_reference()
    for _ in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        stats = rl_3hop_step(model, sample_batch(), cfg)
        stats["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    resolved_method = method or (
        f"k{cfg.k_max}_{cfg.credit}" if cfg.stop == "fixed" else f"k{cfg.k_max}_{cfg.stop}_stops"
    )
    res = evaluate_3hop(model, val_data, cfg, seed=cfg.seed)
    counts = torch.bincount(val_data["answer"], minlength=N_SHAPES).float()
    res["method"] = resolved_method
    res["mode"] = "lucid_3hop"
    res["backbone"] = "slots"
    res["seed"] = cfg.seed
    res["steps"] = cfg.steps
    res["pretrain_steps"] = cfg.pretrain_steps
    res["k_max"] = cfg.k_max
    res["majority"] = float((counts.max() / counts.sum().clamp_min(1.0)).item())
    res["git_sha"] = current_git_sha()
    res["device"] = device_label(device)
    res["config"] = asdict(cfg)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": asdict(cfg)}, out_dir / "checkpoint.pt")
        (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="LUCID 3-hop relational chain trainer & evaluator")
    parser.add_argument("--root", default="data/CLEVR_v1.0")
    parser.add_argument("--method", default="k3_state_measured")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--pretrain-steps", type=int, default=400)
    parser.add_argument("--train-limit", type=int, default=8000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_3hop(args.root, "train", args.train_limit, device)
    val_data = load_3hop(args.root, "val", args.val_limit, device)

    k_max = 3
    credit = "state_measured"
    stop = "fixed"
    lg, ls = 0.4, 0.4
    if args.method == "k1_state_measured":
        k_max = 1
    elif args.method == "k2_state_measured":
        k_max = 2
    elif args.method == "k3_broadcast":
        credit = "broadcast"
    elif args.method == "k3_terminal":
        credit = "terminal_critic"
    elif args.method == "k3_answer_only":
        lg, ls = 0.0, 0.0
    elif args.method == "k3_both_stops":
        stop = "both"

    cfg = Lucid3HopConfig(
        seed=args.seed,
        k_max=k_max,
        steps=args.steps,
        pretrain_steps=args.pretrain_steps,
        credit=credit,
        stop=stop,
        lambda_ground=lg,
        lambda_struct=ls,
    )
    res = train_3hop(cfg, train_data, val_data, Path(args.out_dir), method=args.method)
    print(
        json.dumps(
            {
                "method": args.method,
                "seed": args.seed,
                "k_max": k_max,
                "accuracy": res["accuracy"],
                "val_se": res["val_se"],
                "mean_cost": res["mean_cost"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
