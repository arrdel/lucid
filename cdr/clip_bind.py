"""Two-hop spatial binding on real rendered CLEVR images with frozen CLIP ViT-B/32 patch tokens.

At inference time the policy sees only the 7x7 = 49 frozen CLIP visual patch
tokens (augmented with local patch RGB statistics and 2D normalized patch-grid
coordinates) and the 16-D two-color query. Scene-graph patch indices and 3D
coordinates are used strictly by the training-time verifier (for `state_measured`
credit) and to construct patch-level counterfactual twins (`flip_A`, `flip_B`,
`stay_B`, `move_other`).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor

from cdr.clevr_data import COLORS
from cdr.credit import broadcast_advantage, state_measured_advantage, terminal_critic_advantage
from cdr.model import bernoulli_log_prob, gaussian_log_prob, sigma_at
from cdr.rewards import compose_reward, grounding_reward, structural_reward
from cdr.train import current_git_sha, device_label, seed_everything

CLIP_ID = "openai/clip-vit-base-patch32"
GRID = 7
N_PATCHES = GRID * GRID
APP_DIM = 768 * 2 + 9
PATCH_DIM = APP_DIM + 2
QUESTION_DIM = len(COLORS) * 2


def cache_path(root: str | Path, split: str, n_images: int) -> Path:
    return Path(root) / "cdr_clip_bind" / f"{split}_{n_images}_v2.pt"


def _patch_grid_coords() -> torch.Tensor:
    ys, xs = torch.meshgrid(
        (torch.arange(GRID, dtype=torch.float32) + 0.5) / GRID,
        (torch.arange(GRID, dtype=torch.float32) + 0.5) / GRID,
        indexing="ij",
    )
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


@torch.inference_mode()
def build_clip_bind_cache(
    root: str | Path,
    split: str,
    n_images: int,
    device: torch.device,
    batch_size: int = 64,
    max_pairs: int = 8000,
) -> Path:
    dest = cache_path(root, split, n_images)
    if dest.exists():
        return dest
    from transformers import CLIPVisionModel

    root_path = Path(root)
    scenes_raw = json.loads((root_path / "scenes" / f"CLEVR_{split}_scenes.json").read_text())["scenes"][:n_images]
    vision = CLIPVisionModel.from_pretrained(CLIP_ID).eval().to(device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    img_dir = root_path / "images" / split
    patches_list = []
    for start in range(0, len(scenes_raw), batch_size):
        chunk = scenes_raw[start : start + batch_size]
        imgs = torch.stack(
            [to_tensor(Image.open(img_dir / s["image_filename"]).convert("RGB")) for s in chunk]
        ).to(device)
        imgs_224 = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
        pv = (imgs_224 - mean) / std
        conv_tok = F.normalize(
            vision.vision_model.embeddings.patch_embedding(pv).flatten(2).transpose(1, 2).float(), dim=-1
        )
        out = vision(pixel_values=pv, output_hidden_states=True)
        h1_tok = F.normalize(out.hidden_states[1][:, 1:, :].float(), dim=-1)
        p_rgb = imgs_224.unfold(2, 32, 32).unfold(3, 32, 32)
        rgb_mean = p_rgb.mean(dim=(-1, -2)).permute(0, 2, 3, 1).reshape(len(chunk), N_PATCHES, 3)
        rgb_max = p_rgb.amax(dim=(-1, -2)).permute(0, 2, 3, 1).reshape(len(chunk), N_PATCHES, 3)
        rgb_std = p_rgb.std(dim=(-1, -2)).permute(0, 2, 3, 1).reshape(len(chunk), N_PATCHES, 3)
        feat = torch.cat([conv_tok, h1_tok, rgb_mean, rgb_max, rgb_std], dim=-1).cpu()
        patches_list.append(feat)
    patches = torch.cat(patches_list, dim=0)

    img_indices, questions, answers = [], [], []
    patch_a_list, patch_b_list, coord_a_list, coord_b_list = [], [], [], []

    for img_i, scene in enumerate(scenes_raw):
        groups: dict[str, list[int]] = {c: [] for c in COLORS}
        for idx, obj in enumerate(scene["objects"]):
            groups[obj["color"]].append(idx)
        unique = [c for c, idxs in groups.items() if len(idxs) == 1]
        objs = scene["objects"]
        for ca in unique:
            for cb in unique:
                if ca == cb:
                    continue
                oa = objs[groups[ca][0]]
                ob = objs[groups[cb][0]]
                xa, ya = oa["pixel_coords"][0] / 480.0, oa["pixel_coords"][1] / 320.0
                xb, yb = ob["pixel_coords"][0] / 480.0, ob["pixel_coords"][1] / 320.0
                col_a = int(min(max(xa * GRID, 0), GRID - 1))
                row_a = int(min(max(ya * GRID, 0), GRID - 1))
                col_b = int(min(max(xb * GRID, 0), GRID - 1))
                row_b = int(min(max(yb * GRID, 0), GRID - 1))
                if col_a == col_b:
                    continue
                pa = row_a * GRID + col_a
                pb = row_b * GRID + col_b
                if pa == pb:
                    continue
                q = torch.zeros(QUESTION_DIM)
                q[COLORS.index(ca)] = 1.0
                q[len(COLORS) + COLORS.index(cb)] = 1.0
                img_indices.append(img_i)
                questions.append(q)
                answers.append(1 if col_a < col_b else 0)
                patch_a_list.append(pa)
                patch_b_list.append(pb)
                coord_a_list.append([(col_a + 0.5) / GRID, (row_a + 0.5) / GRID, oa["3d_coords"][2] / 3.0])
                coord_b_list.append([(col_b + 0.5) / GRID, (row_b + 0.5) / GRID, ob["3d_coords"][2] / 3.0])

    gen = torch.Generator().manual_seed(0)
    total = len(answers)
    keep = min(total, max_pairs)
    perm = torch.randperm(total, generator=gen)[:keep]

    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "patches": patches,
            "grid_coords": _patch_grid_coords(),
            "img_idx": torch.tensor(img_indices, dtype=torch.long)[perm],
            "question": torch.stack(questions)[perm],
            "answer": torch.tensor(answers, dtype=torch.long)[perm],
            "patch_a": torch.tensor(patch_a_list, dtype=torch.long)[perm],
            "patch_b": torch.tensor(patch_b_list, dtype=torch.long)[perm],
            "coord_a": torch.tensor(coord_a_list, dtype=torch.float32)[perm],
            "coord_b": torch.tensor(coord_b_list, dtype=torch.float32)[perm],
        },
        dest,
    )
    del vision
    return dest


class CLIPBindData:
    def __init__(self, path: str | Path, device: torch.device):
        blob = torch.load(path, weights_only=False)
        self.patches = blob["patches"].to(device)
        self.grid_coords = blob["grid_coords"].to(device)
        self.img_idx = blob["img_idx"].to(device)
        self.question = blob["question"].to(device)
        self.answer = blob["answer"].to(device)
        self.patch_a = blob["patch_a"].to(device)
        self.patch_b = blob["patch_b"].to(device)
        self.coord_a = blob["coord_a"].to(device)
        self.coord_b = blob["coord_b"].to(device)

    def __len__(self) -> int:
        return int(self.answer.shape[0])

    def scene_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        vis = self.patches[self.img_idx[idx]]
        coords = self.grid_coords.unsqueeze(0).expand(vis.shape[0], -1, -1)
        return torch.cat([vis, coords], dim=-1)


@dataclass
class CLIPBindCfg:
    method: str = "k2"
    seed: int = 0
    k_max: int = 2
    t_max: int = 3
    slot_dim: int = 32
    hidden: int = 128
    batch_size: int = 64
    group_size: int = 4
    pretrain_steps: int = 300
    steps: int = 900
    lr: float = 1e-3
    sigma: float = 0.20
    gamma: float = 0.99
    clip_eps: float = 0.2
    kl_beta: float = 0.01
    lambda_ans: float = 1.0
    lambda_ground: float = 0.5
    lambda_struct: float = 0.5
    lambda_comp: float = 0.01
    credit: str = "state_measured"
    stop: str = "fixed"


class CLIPBindPolicy(nn.Module):
    def __init__(self, cfg: CLIPBindCfg):
        super().__init__()
        self.cfg = cfg
        h, d = cfg.hidden, cfg.slot_dim
        self.clip_proj = nn.Sequential(nn.Linear(1536, h // 2), nn.LayerNorm(h // 2), nn.GELU())
        self.rgb_proj = nn.Sequential(nn.Linear(9, h // 2), nn.LayerNorm(h // 2), nn.GELU())
        self.app_embed = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.uv_embed = nn.Sequential(nn.Linear(2, h), nn.GELU(), nn.Linear(h, h))
        self.question_embed = nn.Linear(QUESTION_DIM, h)
        self.state_index_embed = nn.Embedding(cfg.k_max + 1, h)
        self.time_embed = nn.Embedding(cfg.t_max + 1, h)
        self.latent_embed = nn.Linear(d, h)
        self.prefix_embed = nn.Linear(d, h)
        self.pointer_query = nn.Sequential(nn.Linear(QUESTION_DIM + 3, h), nn.GELU(), nn.Linear(h, h))
        self.read_score = nn.Linear(h, h)
        self.predict = nn.Sequential(nn.Linear(h * 3, h), nn.GELU(), nn.Linear(h, d))
        self.decode_head = nn.Sequential(
            nn.Linear(h + cfg.k_max * d, h),
            nn.Tanh(),
            nn.Linear(h, 2),
        )
        self.value_head = nn.Sequential(nn.Linear(h + d + h, h), nn.Tanh(), nn.Linear(h, 1))
        self.reason_head = nn.Linear(h + d + h, 1)
        self.denoise_head = nn.Linear(d + h + h + h, 1)
        self.struct_head = nn.Linear(d, GRID)
        coord_proj = torch.randn(2, d)
        self.register_buffer("coord_proj", coord_proj)
        object.__setattr__(self, "_reference", None)
        object.__setattr__(self, "_last_question", None)

    def encode(self, scene: torch.Tensor, question: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        object.__setattr__(self, "_last_question", question)
        c_tok = self.clip_proj(scene[..., :1536])
        r_tok = self.rgb_proj(scene[..., 1536:APP_DIM])
        app = self.app_embed(torch.cat([c_tok, r_tok], dim=-1))
        uv = self.uv_embed(scene[..., APP_DIM:] * 2.0 - 1.0)
        h = self.question_embed(question)
        return app, uv, h

    def pointer_scores(self, app_tokens: torch.Tensor, h: torch.Tensor, k: int) -> torch.Tensor:
        q_raw = self._last_question
        koh = F.one_hot(torch.full((app_tokens.shape[0],), min(k, 2), dtype=torch.long, device=app_tokens.device), 3).float()
        q = self.pointer_query(torch.cat([q_raw, koh], dim=-1))
        _ = h
        return torch.einsum("bph,bh->bp", self.read_score(app_tokens), q) / math.sqrt(app_tokens.shape[-1])

    def transition_mean(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        app_tokens: torch.Tensor,
        uv_tokens: torch.Tensor,
        h: torch.Tensor,
        prefix: torch.Tensor,
        k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.pointer_scores(app_tokens, h, k)
        probs = torch.softmax(scores / 0.25, dim=-1)
        chosen_app = torch.einsum("bp,bph->bh", probs, app_tokens)
        chosen_uv = torch.einsum("bp,bph->bh", probs, uv_tokens)
        ctx = self.latent_embed(latent.squeeze(1)) + self.time_embed(t) + h + self.prefix_embed(prefix)
        clean = self.predict(torch.cat([chosen_app, chosen_uv, ctx], dim=-1)).unsqueeze(1)
        beta = 0.5 * t.to(latent.dtype)[:, None, None] / float(self.cfg.t_max)
        mean = (1.0 - beta) * latent + beta * clean
        return mean, probs

    def decode(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        per_state = states.mean(dim=2) * valid.to(states.dtype).unsqueeze(-1)
        missing = self.cfg.k_max - per_state.shape[1]
        if missing > 0:
            pad = per_state.new_zeros(per_state.shape[0], missing, per_state.shape[2])
            per_state = torch.cat([per_state, pad], dim=1)
        return self.decode_head(torch.cat([h, per_state.reshape(states.shape[0], -1)], dim=-1))

    def pool(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = valid.to(states.dtype)[:, :, None, None]
        return ((states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean(dim=1)

    def values(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        out = []
        running = torch.zeros_like(valid)
        for k in range(states.shape[1]):
            running = running.clone()
            running[:, k] = valid[:, k]
            pooled = self.pool(states, running)
            idx = running.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
            out.append(self.value_head(torch.cat([h, pooled, self.state_index_embed(idx)], dim=-1)).squeeze(-1))
        return torch.stack(out, dim=1)

    def reason_logit(self, states: torch.Tensor, valid: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(states, valid)
        idx = valid.to(torch.long).sum(dim=-1).clamp(max=self.cfg.k_max)
        return self.reason_head(torch.cat([h, pooled, self.state_index_embed(idx)], dim=-1)).squeeze(-1)

    def denoise_logit(self, latent: torch.Tensor, t: torch.Tensor, h: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([latent.mean(dim=1), h, self.time_embed(t), self.prefix_embed(prefix)], dim=-1)
        return self.denoise_head(feat).squeeze(-1)

    def ground_target(self, coord_a: torch.Tensor, coord_b: torch.Tensor, k: int) -> torch.Tensor:
        c = coord_a[:, :2] if k == 0 else coord_b[:, :2]
        return (c * 2.0 - 1.0) @ self.coord_proj

    def struct_target(self, patch_a: torch.Tensor, patch_b: torch.Tensor, k: int) -> torch.Tensor:
        p = patch_a if k == 0 else patch_b
        return p % GRID

    def freeze_reference(self) -> None:
        import copy

        ref = copy.deepcopy(self)
        object.__setattr__(ref, "_reference", None)
        for p in ref.parameters():
            p.requires_grad_(False)
        ref.eval()
        object.__setattr__(self, "_reference", ref)


@torch.no_grad()
def rollout_clip(model: CLIPBindPolicy, scene: torch.Tensor, question: torch.Tensor) -> dict[str, torch.Tensor]:
    cfg = model.cfg
    bsz = scene.shape[0]
    device = scene.device
    k_max, t_max, d = cfg.k_max, cfg.t_max, cfg.slot_dim
    reason_stop = cfg.stop in ("reason", "both")
    denoise_stop = cfg.stop in ("denoise", "both")
    app_tokens, uv_tokens, h = model.encode(scene, question)

    states = torch.zeros(bsz, k_max, 1, d, device=device)
    valid = torch.zeros(bsz, k_max, dtype=torch.bool, device=device)
    step_mask = torch.zeros(bsz, k_max, t_max, dtype=torch.bool, device=device)
    z_in = torch.zeros(bsz, k_max, t_max, 1, d, device=device)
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
        latent = torch.randn(bsz, 1, d, device=device)
        denoising = generating.clone()
        prefix = model.pool(states, valid)
        for step in range(t_max):
            t_val = t_max - step
            if step > 0 and denoise_stop:
                t_now = torch.full((bsz,), t_val, dtype=torch.long, device=device)
                logit = model.denoise_logit(latent, t_now, h, prefix)
                halt = torch.bernoulli(torch.sigmoid(logit)).to(torch.long)
                halt_action[:, k, step] = torch.where(denoising, halt, torch.full_like(halt, -1))
                z_in[:, k, step] = latent
                t_index[:, k, step] = t_val
                denoising = denoising & halt.eq(0)
            if not bool(denoising.any()):
                break
            t_now = torch.full((bsz,), t_val, dtype=torch.long, device=device)
            mean, _ = model.transition_mean(latent, t_now, app_tokens, uv_tokens, h, prefix, k)
            sig = sigma_at(t_now, t_max, cfg.sigma)
            nxt = mean + sig[:, None, None] * torch.randn_like(latent)
            z_in[:, k, step] = latent
            z_out[:, k, step] = torch.where(denoising[:, None, None], nxt, latent)
            step_mask[:, k, step] = denoising
            t_index[:, k, step] = t_val
            latent = torch.where(denoising[:, None, None], nxt, latent)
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


def _log_prob_and_kl(model: CLIPBindPolicy, r: dict[str, torch.Tensor], scene: torch.Tensor, question: torch.Tensor):
    cfg = model.cfg
    app_tokens, uv_tokens, h = model.encode(scene, question)
    ref_app, ref_uv, ref_h = (
        model._reference.encode(scene, question) if model._reference is not None else (None, None, None)
    )
    bsz, k_max, t_max, _, _ = r["z_in"].shape
    log_rho = torch.zeros(bsz, k_max, device=scene.device)
    kl_total = torch.zeros((), device=scene.device)
    kl_count = torch.zeros((), device=scene.device)
    reason_stop = cfg.stop in ("reason", "both")
    denoise_stop = cfg.stop in ("denoise", "both")

    for k in range(k_max):
        before = torch.zeros_like(r["valid"])
        if k > 0:
            before[:, :k] = r["valid"][:, :k]
        prefix = model.pool(r["states"], before)
        for step in range(t_max):
            t_now = r["t_index"][:, k, step]
            if denoise_stop:
                dec = r["halt_action"][:, k, step]
                act = dec >= 0
                if bool(act.any()):
                    logit = model.denoise_logit(r["z_in"][:, k, step], t_now, h, prefix)
                    lp = bernoulli_log_prob(logit, dec.clamp_min(0))
                    log_rho[:, k] = log_rho[:, k] + torch.where(act, lp, torch.zeros_like(lp))
            take = r["step_mask"][:, k, step]
            if not bool(take.any()):
                continue
            mean, _ = model.transition_mean(r["z_in"][:, k, step], t_now, app_tokens, uv_tokens, h, prefix, k)
            sig = sigma_at(t_now, cfg.t_max, cfg.sigma)
            lp = gaussian_log_prob(r["z_out"][:, k, step], mean, sig)
            log_rho[:, k] = log_rho[:, k] + torch.where(take, lp, torch.zeros_like(lp))
            if model._reference is not None:
                ref_mean, _ = model._reference.transition_mean(
                    r["z_in"][:, k, step], t_now, ref_app, ref_uv, ref_h, prefix, k
                )
                step_kl = (0.5 * ((mean - ref_mean) ** 2) / (sig.view(-1, 1, 1) ** 2)).sum(dim=(-1, -2))
                kl_total = kl_total + torch.where(take, step_kl, torch.zeros_like(step_kl)).sum()
                kl_count = kl_count + take.to(step_kl.dtype).sum()
        if reason_stop and k > 0:
            dec = r["boundary"][:, k]
            act = dec >= 0
            if bool(act.any()):
                logit = model.reason_logit(r["states"], before, h)
                lp = bernoulli_log_prob(logit, dec.clamp_min(0))
                log_rho[:, k - 1] = log_rho[:, k - 1] + torch.where(act, lp, torch.zeros_like(lp))
    return log_rho * r["valid"].to(log_rho.dtype), kl_total / kl_count.clamp_min(1.0)


@torch.no_grad()
def build_patch_twins(
    scene: torch.Tensor,
    answer: torch.Tensor,
    patch_a: torch.Tensor,
    patch_b: torch.Tensor,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Construct exact patch-level counterfactual twins on the 7x7 CLIP feature grid.

    Each patch token has APP_DIM visual appearance dims + 2 spatial grid dims (u, v).
    Moving an object swaps its visual appearance with the target cell while
    keeping the 2D grid coordinates (u, v) anchored at each cell.
    """
    _ = seed
    bsz = scene.shape[0]
    rows = torch.arange(bsz, device=scene.device)
    col_a, row_a = patch_a % GRID, patch_a // GRID
    col_b, row_b = patch_b % GRID, patch_b // GRID

    def swap_appearance(base: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        out = base.clone()
        tmp = out[rows, src, :APP_DIM].clone()
        out[rows, src, :APP_DIM] = out[rows, dst, :APP_DIM]
        out[rows, dst, :APP_DIM] = tmp
        return out

    # flip_A: place A on the opposite side of B
    target_col_a = torch.where(col_a < col_b, (col_b + 1).clamp(max=GRID - 1), (col_b - 1).clamp(min=0))
    new_pa = row_a * GRID + target_col_a
    valid_fa = (target_col_a != col_b) & ((target_col_a < col_b) != (col_a < col_b)) & (new_pa != patch_b)
    s_fa = swap_appearance(scene, patch_a, new_pa)
    y_fa = (target_col_a < col_b).to(torch.long)

    # flip_B: place B on the opposite side of A
    target_col_b = torch.where(col_b < col_a, (col_a + 1).clamp(max=GRID - 1), (col_a - 1).clamp(min=0))
    new_pb = row_b * GRID + target_col_b
    valid_fb = (target_col_b != col_a) & ((col_a < target_col_b) != (col_a < col_b)) & (new_pb != patch_a)
    s_fb = swap_appearance(scene, patch_b, new_pb)
    y_fb = (col_a < target_col_b).to(torch.long)

    # stay_B: move B to a different row on the SAME column (same side of A)
    stay_row_b = (row_b + 2) % GRID
    stay_pb = stay_row_b * GRID + col_b
    valid_sb = (stay_pb != patch_b) & (stay_pb != patch_a)
    s_sb = swap_appearance(scene, patch_b, stay_pb)

    # move_other: swap two background patches neither A nor B
    d1 = (patch_a + 7) % N_PATCHES
    d1 = torch.where(d1 == patch_b, (d1 + 1) % N_PATCHES, d1)
    d2 = (patch_b + 13) % N_PATCHES
    d2 = torch.where((d2 == patch_a) | (d2 == d1), (d2 + 2) % N_PATCHES, d2)
    s_mo = swap_appearance(scene, d1, d2)

    return {
        "flip_A": {"scene": s_fa, "answer": y_fa, "valid": valid_fa & (y_fa != answer)},
        "flip_B": {"scene": s_fb, "answer": y_fb, "valid": valid_fb & (y_fb != answer)},
        "stay_B": {"scene": s_sb, "answer": answer.clone(), "valid": valid_sb},
        "move_other": {"scene": s_mo, "answer": answer.clone(), "valid": torch.ones_like(valid_sb)},
    }


@torch.no_grad()
def evaluate_clip_causal(model: CLIPBindPolicy, data: CLIPBindData, seed: int = 0) -> dict[str, float | list[float]]:
    cfg = model.cfg
    idx = torch.arange(len(data), device=data.answer.device)
    scene = data.scene_tokens(idx)
    question = data.question
    answer = data.answer
    bsz = scene.shape[0]
    k_max, t_max, d = cfg.k_max, cfg.t_max, cfg.slot_dim

    gen = torch.Generator(device=scene.device).manual_seed(seed + 31)
    z_init = torch.randn(k_max, bsz, 1, d, generator=gen, device=scene.device)
    step_noise = torch.randn(k_max, t_max, bsz, 1, d, generator=gen, device=scene.device)

    def fixed_run(sc: torch.Tensor, patch: tuple[int, int, torch.Tensor] | None = None):
        app_tokens, uv_tokens, h = model.encode(sc, question)
        states = torch.zeros(bsz, k_max, 1, d, device=sc.device)
        valid = torch.zeros(bsz, k_max, dtype=torch.bool, device=sc.device)
        traj = torch.zeros(bsz, k_max, t_max + 1, 1, d, device=sc.device)
        for k in range(k_max):
            prefix = model.pool(states, valid)
            latent = z_init[k].clone()
            if patch is not None and patch[0] == k and patch[1] == 0:
                latent = patch[2].clone()
            traj[:, k, 0] = latent
            for s in range(t_max):
                t_now = torch.full((bsz,), t_max - s, dtype=torch.long, device=sc.device)
                mean, _ = model.transition_mean(latent, t_now, app_tokens, uv_tokens, h, prefix, k)
                sig = sigma_at(t_now, t_max, cfg.sigma)
                latent = mean + sig[:, None, None] * step_noise[k, s]
                if patch is not None and patch[0] == k and patch[1] == s + 1:
                    latent = patch[2].clone()
                traj[:, k, s + 1] = latent
            states[:, k] = latent
            valid[:, k] = True
        return states, traj, h

    base_states, _, h = fixed_run(scene)
    all_valid = torch.ones(bsz, k_max, dtype=torch.bool, device=scene.device)
    base_pred = model.decode(base_states, all_valid, h).argmax(dim=-1)

    app_tokens, _, h_enc = model.encode(scene, question)
    out: dict[str, float | list[float]] = {}
    for k in range(k_max):
        picked = model.pointer_scores(app_tokens, h_enc, k).argmax(dim=-1)
        out[f"read_A_state{k}"] = float((picked == data.patch_a).float().mean())
        out[f"read_B_state{k}"] = float((picked == data.patch_b).float().mean())
        out[f"col_within1_A_state{k}"] = float(((picked % GRID - data.patch_a % GRID).abs() <= 1).float().mean())
        out[f"col_within1_B_state{k}"] = float(((picked % GRID - data.patch_b % GRID).abs() <= 1).float().mean())

    tw = build_patch_twins(scene, answer, data.patch_a, data.patch_b, seed=seed)
    for name in ("flip_A", "flip_B", "stay_B", "move_other"):
        t_sc = tw[name]["scene"]
        t_ans = tw[name]["answer"]
        t_val = tw[name]["valid"]
        t_states, t_traj, t_h = fixed_run(t_sc)
        t_pred = model.decode(t_states, all_valid, t_h).argmax(dim=-1)
        mask = t_val & (base_pred == answer) & (t_pred == t_ans)
        if int(mask.sum()) == 0:
            mask = t_val
        for k in range(k_max):
            swapped = base_states.clone()
            swapped[:, k] = t_states[:, k]
            pred = model.decode(swapped, all_valid, h).argmax(dim=-1)
            target = t_ans if name.startswith("flip") else base_pred
            key = f"iia_state{k}_{name}" if name.startswith("flip") else f"ctrl_{name}_state{k}"
            out[key] = float((pred == target)[mask].float().mean())
            if name in ("flip_A", "flip_B"):
                curve = []
                for i in range(t_max + 1):
                    p_states, _, _ = fixed_run(scene, patch=(k, i, t_traj[:, k, i]))
                    p_pred = model.decode(p_states, all_valid, h).argmax(dim=-1)
                    curve.append(float((p_pred == t_ans)[mask].float().mean()))
                out[f"clock_state{k}_{name}"] = curve
        if name == "flip_B":
            for k in range(k_max):
                delta = t_states[:, k] - base_states[:, k]
                r = torch.randn(delta.shape, generator=gen, device=scene.device)
                r = r / r.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
                r = r * delta.flatten(1).norm(dim=-1).clamp_min(1e-6)[:, None, None]
                noisy = base_states.clone()
                noisy[:, k] = base_states[:, k] + r
                n_pred = model.decode(noisy, all_valid, h).argmax(dim=-1)
                out[f"ctrl_noise_state{k}"] = float((n_pred == base_pred)[mask].float().mean())
    return out


def train_and_eval_clip_bind(cfg: CLIPBindCfg, train_data: CLIPBindData, val_data: CLIPBindData, device: torch.device):
    seed_everything(cfg.seed, deterministic=True)
    model = CLIPBindPolicy(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    # Warm-start pretrain (state 0 only, matching cdr/train.py)
    for _ in range(cfg.pretrain_steps):
        idx = torch.randint(0, len(train_data), (cfg.batch_size,), generator=gen, device=device)
        sc = train_data.scene_tokens(idx)
        q = train_data.question[idx]
        y = train_data.answer[idx]
        pa, pb = train_data.patch_a[idx], train_data.patch_b[idx]
        ca, cb = train_data.coord_a[idx], train_data.coord_b[idx]
        app_tokens, uv_tokens, h = model.encode(sc, q)
        latent = torch.randn(cfg.batch_size, 1, cfg.slot_dim, device=device)
        t = torch.full((cfg.batch_size,), cfg.t_max, dtype=torch.long, device=device)
        prefix = torch.zeros(cfg.batch_size, cfg.slot_dim, device=device)
        mean, _ = model.transition_mean(latent, t, app_tokens, uv_tokens, h, prefix, 0)
        tgt = model.ground_target(ca, cb, 0).detach()
        align = F.mse_loss(mean.mean(dim=1), tgt)
        states = mean.detach()[:, None, :, :]
        valid = torch.ones(cfg.batch_size, 1, dtype=torch.bool, device=device)
        ans = F.cross_entropy(model.decode(states, valid, h), y)
        st = F.cross_entropy(model.struct_head(mean.detach().mean(dim=1)), model.struct_target(pa, pb, 0))
        ptr = F.cross_entropy(model.pointer_scores(app_tokens, h, 0), pa)
        loss = align + ans + st + ptr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.freeze_reference()
    use_verifier = cfg.credit == "state_measured" and (cfg.lambda_ground > 0.0 or cfg.lambda_struct > 0.0)

    for _ in range(cfg.steps):
        idx = torch.randint(0, len(train_data), (cfg.batch_size,), generator=gen, device=device)
        idx_g = idx.repeat_interleave(cfg.group_size)
        sc = train_data.scene_tokens(idx_g)
        q = train_data.question[idx_g]
        y = train_data.answer[idx_g]
        pa, pb = train_data.patch_a[idx_g], train_data.patch_b[idx_g]
        ca, cb = train_data.coord_a[idx_g], train_data.coord_b[idx_g]
        bsz = sc.shape[0]

        r = rollout_clip(model, sc, q)
        with torch.no_grad():
            r_ans = torch.zeros(bsz, cfg.k_max, device=device)
            r_ground = torch.zeros_like(r_ans)
            r_struct = torch.zeros_like(r_ans)
            last = r["valid"].to(torch.long).sum(dim=-1).clamp_min(1) - 1
            for k in range(cfg.k_max):
                alive = r["valid"][:, k]
                if not bool(alive.any()):
                    continue
                pooled = r["states"][:, k].mean(dim=1)
                r_ground[:, k] = grounding_reward(pooled, model.ground_target(ca, cb, k))
                pred_s = model.struct_head(pooled).argmax(dim=-1)
                r_struct[:, k] = structural_reward(pred_s, model.struct_target(pa, pb, k))
                is_last = last.eq(k) & alive
                if bool(is_last.any()):
                    pref = r["valid"].clone()
                    pref[:, k + 1 :] = False
                    pred_y = model.decode(r["states"], pref, r["h"]).argmax(dim=-1)
                    scored = (pred_y == y).to(torch.float32)
                    r_ans[:, k] = torch.where(is_last, scored, torch.zeros_like(scored))
            measured = compose_reward(r_ans, r_ground, r_struct, cfg.lambda_ans, cfg.lambda_ground, cfg.lambda_struct)
            step_cost = r["valid"].to(measured.dtype) * (1.0 + r["inner_steps"])
            optimized = measured - cfg.lambda_comp * step_cost
            terminal = r_ans[torch.arange(bsz, device=device), last] - cfg.lambda_comp * step_cost.sum(dim=-1)

        if cfg.credit == "broadcast":
            adv = broadcast_advantage(terminal, r["valid"], cfg.group_size)
            v_target = None
        else:
            vals = model.values(r["states"], r["valid"], r["h"])
            if cfg.credit == "terminal_critic":
                adv, v_target = terminal_critic_advantage(terminal, r["valid"], vals, cfg.gamma)
            else:
                adv, v_target = state_measured_advantage(optimized, r["valid"], vals, cfg.gamma)

        with torch.no_grad():
            old_lp, _ = _log_prob_and_kl(model, r, sc, q)
        log_prob, kl = _log_prob_and_kl(model, r, sc, q)
        ratio = torch.exp((log_prob - old_lp).clamp(-20, 20))
        adv_d = adv.detach()
        if bool(r["valid"].any()) and int(r["valid"].sum()) > 1:
            act_a = adv_d[r["valid"]]
            adv_d = (adv_d - act_a.mean()) / act_a.std(unbiased=False).clamp_min(1e-5)
        surr = torch.minimum(ratio * adv_d, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_d)
        pg_loss = -(surr * r["valid"].to(surr.dtype)).sum() / r["valid"].to(surr.dtype).sum().clamp_min(1.0)
        pg_loss = pg_loss + cfg.kl_beta * kl

        app_tokens, uv_tokens, h = model.encode(sc, q)
        ans_loss = F.cross_entropy(model.decode(r["states"].detach(), r["valid"], h), y)
        val_loss = torch.zeros((), device=device)
        if v_target is not None:
            vp = model.values(r["states"].detach(), r["valid"], h.detach())
            m = r["valid"].to(vp.dtype)
            val_loss = ((vp - v_target.detach()) ** 2 * m).sum() / m.sum().clamp_min(1.0)

        ver_loss = torch.zeros((), device=device)
        if use_verifier:
            states_list = []
            for k in range(cfg.k_max):
                lat = r["z_in"][:, k, 0]
                pref = (
                    torch.stack(states_list, dim=1).mean(dim=(1, 2)).detach()
                    if states_list
                    else torch.zeros(bsz, cfg.slot_dim, device=device)
                )
                for s in range(cfg.t_max):
                    t_now = torch.full((bsz,), cfg.t_max - s, dtype=torch.long, device=device)
                    lat, _ = model.transition_mean(lat, t_now, app_tokens, uv_tokens, h, pref, k)
                states_list.append(lat)
                tgt = model.ground_target(ca, cb, k).detach()
                ver_loss = ver_loss + cfg.lambda_ground * F.mse_loss(lat.mean(dim=1), tgt)
                ver_loss = ver_loss + cfg.lambda_ground * F.cross_entropy(
                    model.pointer_scores(app_tokens, h, k), pa if k == 0 else pb
                )
                ver_loss = ver_loss + cfg.lambda_struct * F.cross_entropy(
                    model.struct_head(lat.detach().mean(dim=1)), model.struct_target(pa, pb, k)
                )
            full_s = torch.stack([s.detach() for s in states_list], dim=1)
            full_v = torch.ones(bsz, cfg.k_max, dtype=torch.bool, device=device)
            ver_loss = ver_loss + F.cross_entropy(model.decode(full_s, full_v, h), y)
            if cfg.stop in ("denoise", "both") and cfg.t_max > 1:
                for k in range(cfg.k_max):
                    pref = (
                        full_s[:, :k].mean(dim=(1, 2))
                        if k > 0
                        else torch.zeros(bsz, cfg.slot_dim, device=device)
                    )
                    tgt = model.ground_target(ca, cb, k).detach()
                    for step in range(1, cfg.t_max):
                        t_now = torch.full((bsz,), cfg.t_max - step, dtype=torch.long, device=device)
                        zin = r["z_in"][:, k, step].detach()
                        with torch.no_grad():
                            cos = F.cosine_similarity(zin.mean(dim=1), tgt, dim=-1)
                            halt_t = ((step == cfg.t_max - 1) & (cos > 0.72)).float()
                        ver_loss = ver_loss + 0.1 * F.binary_cross_entropy_with_logits(
                            model.denoise_logit(zin, t_now, h.detach(), pref), halt_t
                        )

        loss = pg_loss + ans_loss + val_loss + ver_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        val_idx = torch.arange(len(val_data), device=device)
        val_sc = val_data.scene_tokens(val_idx)
        r_val = rollout_clip(model, val_sc, val_data.question)
        pred = model.decode(r_val["states"], r_val["valid"], r_val["h"]).argmax(dim=-1)
        acc = float((pred == val_data.answer).float().mean())
        cost = float(r_val["cost"].mean())
        causal = evaluate_clip_causal(model, val_data, seed=cfg.seed)
    return acc, cost, causal


def main() -> None:
    parser = argparse.ArgumentParser(description="LUCID CLIP-patch two-hop spatial binding benchmark")
    parser.add_argument("--root", default="data/CLEVR_v1.0")
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-images", type=int, default=800)
    parser.add_argument("--val-images", type=int, default=200)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--pretrain-steps", type=int, default=250)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_path = build_clip_bind_cache(args.root, "train", args.train_images, device)
    va_path = build_clip_bind_cache(args.root, "val", args.val_images, device)
    train_data = CLIPBindData(tr_path, device)
    val_data = CLIPBindData(va_path, device)

    k_max = 1 if args.method == "k1" else 2
    credit = "state_measured"
    stop = "fixed"
    lg, ls = 0.5, 0.5
    if args.method == "k2_broadcast":
        credit = "broadcast"
    elif args.method == "k2_terminal":
        credit = "terminal_critic"
    elif args.method == "k2_answer":
        lg, ls = 0.0, 0.0
    elif args.method == "k2_both":
        stop = "both"

    cfg = CLIPBindCfg(
        method=args.method,
        seed=args.seed,
        k_max=k_max,
        steps=args.steps,
        pretrain_steps=args.pretrain_steps,
        credit=credit,
        stop=stop,
        lambda_ground=lg,
        lambda_struct=ls,
    )
    acc, cost, causal = train_and_eval_clip_bind(cfg, train_data, val_data, device)
    n_val = len(val_data)
    se = math.sqrt(acc * (1.0 - acc) / max(n_val, 1))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {
        "method": args.method,
        "mode": "clip_bind",
        "backbone": "clip_vit_b32_patches",
        "seed": args.seed,
        "steps": args.steps,
        "k_max": k_max,
        "accuracy": acc,
        "val_se": se,
        "mean_cost": cost,
        "n_val": n_val,
        "git_sha": current_git_sha(),
        "device": device_label(device),
        "causal": causal,
        "config": asdict(cfg),
    }
    (out / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"method": args.method, "seed": args.seed, "acc": acc, "cost": cost}))


if __name__ == "__main__":
    main()
