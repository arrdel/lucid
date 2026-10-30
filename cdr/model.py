"""Latent diffusion policy with two stopping heads.

Inner transitions are Gaussian, so each denoising step has a score-function
gradient. A frozen copy of the weights provides the KL anchor used during
policy optimization.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdr.config import Config


def local_color_mask(image: torch.Tensor) -> torch.Tensor:
    """Fixed red/green/blue occupancy. Mean RGB is mostly background on CLEVR."""
    red_channel, green_channel, blue_channel = image[:, 0:1], image[:, 1:2], image[:, 2:3]
    red = ((red_channel > green_channel + 0.05) & (red_channel > blue_channel + 0.05)).to(image.dtype)
    green = ((green_channel > red_channel + 0.05) & (green_channel > blue_channel + 0.05)).to(image.dtype)
    blue = ((blue_channel > red_channel + 0.05) & (blue_channel > green_channel + 0.05)).to(image.dtype)
    return torch.cat([red, green, blue], dim=1)


def sigma_at(t: torch.Tensor, t_max: int, sigma: float) -> torch.Tensor:
    scale = sigma * t.to(dtype=torch.float32) / float(t_max)
    return scale.clamp_min(1e-3)


def gaussian_log_prob(sample: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Diagonal Gaussian log-density summed over slots and latent dim."""
    sig = sigma.view(-1, 1, 1)
    var = sig ** 2
    quad = (sample - mean) ** 2 / var
    log_norm = math.log(2 * math.pi) + torch.log(var)
    return -0.5 * (quad + log_norm).sum(dim=(-1, -2))


def bernoulli_log_prob(logit: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Log-probability of a {0, 1} action. action == 1 is the positive class."""
    signed = (1 - 2 * action.to(dtype=logit.dtype)) * logit
    return -F.softplus(signed)


class CDRModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        slot_in = cfg.feat_dim + 3 if cfg.use_images else cfg.feat_dim
        self.slot_embed = nn.Linear(slot_in, h)
        self.question_embed = nn.Linear(cfg.question_dim, h)
        self.latent_embed = nn.Linear(cfg.slot_dim, h)
        self.prefix_embed = nn.Linear(cfg.slot_dim, h)
        self.time_embed = nn.Embedding(cfg.t_max + 1, h)
        self.state_index_embed = nn.Embedding(cfg.k_max + 1, h)
        heads = 4 if h % 4 == 0 else 1
        self.attend = nn.MultiheadAttention(h, heads, batch_first=True)
        self.predict = nn.Linear(h, cfg.slot_dim)
        answer_in = h + (cfg.k_max * cfg.slot_dim if cfg.one_object else cfg.slot_dim)
        self.decode_head = nn.Sequential(
            nn.Linear(answer_in, h),
            nn.Tanh(),
            nn.Linear(h, cfg.n_classes),
        )
        self.read_score = nn.Linear(h, h) if cfg.one_object else None
        self.pointer_query = (
            nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h)) if cfg.one_object else None
        )
        self.value_head = nn.Sequential(
            nn.Linear(h + cfg.slot_dim + h, h),
            nn.Tanh(),
            nn.Linear(h, 1),
        )
        self.reason_head = nn.Linear(h + cfg.slot_dim + h, 1)
        self.denoise_head = nn.Linear(cfg.slot_dim + h + h + h, 1)
        n_struct = cfg.struct_classes or cfg.n_classes
        self.struct_head = nn.Linear(cfg.slot_dim, n_struct)
        self.attr_head = nn.Linear(cfg.slot_dim, 2)
        proj = torch.randn(cfg.n_slots * cfg.feat_dim, cfg.slot_dim) / math.sqrt(max(cfg.feat_dim, 1))
        self.register_buffer("scene_proj", proj)
        coord_proj = torch.randn(3, cfg.slot_dim)
        self.register_buffer("coord_proj", coord_proj)
        if cfg.side_dim > 0:
            side = torch.randn(cfg.side_dim, cfg.slot_dim) / math.sqrt(cfg.side_dim)
            self.register_buffer("side_proj", side)
        self.stem = None
        if cfg.use_images:
            width = cfg.feat_dim
            self.stem = nn.Sequential(
                nn.Conv2d(3, width // 2, 4, 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(width // 2, width, 4, 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, 3, 1, 1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((cfg.grid, cfg.grid)),
            )
        object.__setattr__(self, "_reference", None)

    def encode(self, scene: torch.Tensor, question: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if scene.ndim == 4:
            if self.stem is None:
                raise RuntimeError("image inputs require use_images=True")
            feat = self.stem(scene)
            color = F.adaptive_avg_pool2d(local_color_mask(scene), feat.shape[-2:])
            tokens = self.slot_embed(torch.cat([feat, color], dim=1).flatten(2).transpose(1, 2))
        else:
            tokens = self.slot_embed(scene)
            if self.cfg.one_object:
                present = (scene.abs().sum(dim=-1, keepdim=True) > 0).to(tokens.dtype)
                tokens = tokens * present
        h = self.question_embed(question)
        if not self.cfg.one_object:
            h = h + tokens.mean(dim=1)
        return tokens, h

    def _pointer_scores(self, tokens: torch.Tensor, h: torch.Tensor, k: int) -> torch.Tensor:
        index = torch.full((tokens.shape[0],), k, device=tokens.device, dtype=torch.long)
        query = h + self.state_index_embed(index)
        if self.pointer_query is not None:
            query = self.pointer_query(query)
        projected = self.read_score(tokens)
        return torch.einsum("bth,bh->bt", projected, query)

    def queried_slot(self, scene: torch.Tensor, question: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Executable target slot (index, features) for the k-th queried color."""
        present = scene.abs().sum(dim=-1) > 0
        n_queries = max(question.shape[-1] // 8, 1)
        kc = min(k, n_queries - 1)
        if question.shape[-1] >= (kc + 1) * 8 and scene.shape[-1] >= 8:
            target_color = question[:, kc * 8 : (kc + 1) * 8].argmax(dim=-1)
            slot_color = scene[:, :, :8].argmax(dim=-1)
            match = (slot_color == target_color[:, None]) & present
            target = match.to(torch.float32).argmax(dim=-1)
        else:
            target = torch.zeros(scene.shape[0], dtype=torch.long, device=scene.device)
        rows = torch.arange(scene.shape[0], device=scene.device)
        return target, scene[rows, target]

    def pointer_loss(self, scene: torch.Tensor, question: torch.Tensor, k: int) -> torch.Tensor:
        """Executable target: state k should read the object of the k-th queried color."""
        tokens, h = self.encode(scene, question)
        scores = self._pointer_scores(tokens, h, k)
        present = scene.abs().sum(dim=-1) > 0
        scores = scores.masked_fill(~present, -1e9)
        target, _ = self.queried_slot(scene, question, k)
        return F.cross_entropy(scores, target)

    def state_ground_target(
        self, scene: torch.Tensor, question: torch.Tensor, side: torch.Tensor | None, k: int = 0
    ) -> torch.Tensor:
        if self.cfg.one_object and scene.ndim == 3 and scene.shape[-1] >= 14 and question.shape[-1] >= 8:
            _, sfeat = self.queried_slot(scene, question, k)
            coords = sfeat[:, 11:14] * 2.0 - 1.0
            return coords @ self.coord_proj
        if side is not None:
            return self.side_embedding(side)
        return self.scene_embedding(scene)

    def state_struct_target(
        self, scene: torch.Tensor, question: torch.Tensor, relation: torch.Tensor, k: int = 0
    ) -> torch.Tensor:
        if self.cfg.one_object and scene.ndim == 3 and scene.shape[-1] >= 12 and question.shape[-1] >= 8:
            _, sfeat = self.queried_slot(scene, question, k)
            n_bins = self.cfg.struct_classes or self.cfg.n_classes
            return (sfeat[:, 11].clamp(0.0, 0.999) * n_bins).to(torch.long)
        return relation

    def side_embedding(self, side: torch.Tensor) -> torch.Tensor:
        return side @ self.side_proj

    def scene_embedding(self, scene: torch.Tensor) -> torch.Tensor:
        flat = scene.reshape(scene.shape[0], -1)
        return flat @ self.scene_proj

    def transition_mean(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        tokens: torch.Tensor,
        h: torch.Tensor,
        prefix: torch.Tensor,
        state_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.latent_embed(latent)
        hidden = hidden + self.time_embed(t)[:, None, :]
        hidden = hidden + h[:, None, :] + self.prefix_embed(prefix)[:, None, :]
        if self.cfg.one_object and self.read_score is not None:
            present = tokens.abs().sum(dim=-1) > 0
            scores = self._pointer_scores(tokens, h, state_k)
            scores = scores.masked_fill(~present, -1e9)
            probs = torch.softmax(scores, dim=-1)
            hard = torch.zeros_like(probs).scatter(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
            choice = hard + probs - probs.detach()
            chosen = torch.einsum("bt,bth->bh", choice, tokens)
            clean = self.predict(chosen).unsqueeze(1)
            beta = 0.5 * t.to(dtype=latent.dtype)[:, None, None] / float(self.cfg.t_max)
            mean = (1.0 - beta) * latent + beta * clean
            placeholder = torch.ones(mean.shape[0], mean.shape[1], mean.shape[1], device=mean.device)
            return mean, placeholder
        mixed, weights = self.attend(hidden, tokens, tokens, need_weights=True, average_attn_weights=True)
        clean = self.predict(mixed)
        beta = 0.5 * t.to(dtype=latent.dtype)[:, None, None] / float(self.cfg.t_max)
        mean = (1.0 - beta) * latent + beta * clean
        return mean, weights

    def pool(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = valid.to(dtype=states.dtype)[:, :, None, None]
        summed = (states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (summed / denom).mean(dim=1)

    def decode(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self.cfg.one_object:
            per_state = states.mean(dim=2) * valid.to(dtype=states.dtype).unsqueeze(-1)
            missing = self.cfg.k_max - per_state.shape[1]
            if missing > 0:
                pad = per_state.new_zeros(per_state.shape[0], missing, per_state.shape[2])
                per_state = torch.cat([per_state, pad], dim=1)
            pooled = per_state.reshape(states.shape[0], -1)
        else:
            pooled = self.pool(states, valid)
        return self.decode_head(torch.cat([h, pooled], dim=-1))

    def values(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Value of each prefix s_k = (x, z^{(1:k)}, k). Shape (B, K)."""
        batch, k_max, _, _ = states.shape
        out = []
        running = torch.zeros_like(valid)
        for k in range(k_max):
            running = running.clone()
            running[:, k] = valid[:, k]
            pooled = self.pool(states, running)
            index = running.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
            feat = torch.cat([h, pooled, self.state_index_embed(index)], dim=-1)
            out.append(self.value_head(feat).squeeze(-1))
        return torch.stack(out, dim=1)

    def reason_logit(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(states, valid)
        index = valid.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
        feat = torch.cat([h, pooled, self.state_index_embed(index)], dim=-1)
        return self.reason_head(feat).squeeze(-1)

    def denoise_logit(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        h: torch.Tensor,
        prefix: torch.Tensor,
    ) -> torch.Tensor:
        feat = torch.cat(
            [latent.mean(dim=1), h, self.time_embed(t), self.prefix_embed(prefix)],
            dim=-1,
        )
        return self.denoise_head(feat).squeeze(-1)

    def struct_logits(self, state: torch.Tensor) -> torch.Tensor:
        return self.struct_head(state.mean(dim=1))

    def attr_logits(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.attr_head(self.pool(states, valid))

    @property
    def reference(self) -> "CDRModel | None":
        return self.__dict__.get("_reference")

    def freeze_reference(self) -> None:
        ref = copy.deepcopy(self)
        object.__setattr__(ref, "_reference", None)
        for param in ref.parameters():
            param.requires_grad_(False)
        ref.eval()
        object.__setattr__(self, "_reference", ref)

    def reference_mean(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        tokens: torch.Tensor,
        h: torch.Tensor,
        prefix: torch.Tensor,
        state_k: int = 0,
    ) -> torch.Tensor:
        if self.reference is None:
            raise RuntimeError("freeze_reference() was not called")
        mean, _ = self.reference.transition_mean(latent, t, tokens, h, prefix, state_k)
        return mean
