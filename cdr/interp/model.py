"""Small latent diffusion reasoner with K reasoning states and T inner denoising steps.

Inner step (t = T..1):  z_{t-1} = (1 - beta) z_t + beta * zhat(z_t, t, q, prefix, k, read) + sigma_t eps.
Each step reads the scene through one attention query; `read="hard"` forces one object per step.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdr.bind_data import FEAT_DIM, QUESTION_DIM


@dataclass
class Cfg:
    name: str = "M2"
    K: int = 2
    T: int = 6
    d: int = 32
    H: int = 128
    read: str = "hard"
    bypass: bool = False
    stepsup: bool = False
    beta: float = 0.5
    sigma: float = 0.3

    def dict(self):
        return asdict(self)


VARIANTS = {
    "M1_one_state": Cfg(name="M1_one_state", K=1),
    "M2_answer_only": Cfg(name="M2_answer_only", K=2),
    "M3_step_supervised": Cfg(name="M3_step_supervised", K=2, stepsup=True),
    "M4_bypass": Cfg(name="M4_bypass", K=2, bypass=True),
    "M5_soft_read": Cfg(name="M5_soft_read", K=2, read="soft"),
}


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Reasoner(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        H, d = cfg.H, cfg.d
        self.slot = mlp(FEAT_DIM, H, H)
        self.q = nn.Linear(QUESTION_DIM, H)
        self.t_emb = nn.Embedding(cfg.T + 1, H)
        self.k_emb = nn.Embedding(2, H)
        self.z_in = nn.Linear(d, H)
        self.p_in = nn.Linear(d, H)
        self.query = mlp(H, H, H)
        self.key = nn.Linear(H, H)
        self.val = nn.Linear(H, H)
        self.out = mlp(2 * H, H, d)
        extra = 2 * H if cfg.bypass else 0
        self.dec = mlp(2 * d + H + extra, H, 2)
        if cfg.bypass:
            self.byp = nn.Linear(QUESTION_DIM, 2 * H)
        self.aux_x = nn.Linear(d, 1)

    def sigma_t(self, t: int) -> float:
        return self.cfg.sigma * (t - 1) / max(self.cfg.T - 1, 1)

    def noise(self, B: int, device, gen: torch.Generator | None = None):
        K, T, d = self.cfg.K, self.cfg.T, self.cfg.d
        zT = torch.randn(K, B, d, generator=gen, device=device)
        eps = torch.randn(K, T, B, d, generator=gen, device=device)
        return zT, eps

    def encode(self, scene, question):
        tok = self.slot(scene)
        mask = scene[..., -1] > 0
        return tok, self.key(tok), self.val(tok), mask, self.q(question)

    def read(self, keys, vals, mask, query, tau, train):
        scores = (keys @ query.unsqueeze(-1)).squeeze(-1) / keys.shape[-1] ** 0.5
        scores = scores.masked_fill(~mask, -1e9)
        if self.cfg.read == "soft":
            w = scores.softmax(-1)
        elif train:
            g = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-9, 1 - 1e-9)))
            soft = ((scores + g) / tau).softmax(-1)
            hard = F.one_hot(soft.argmax(-1), soft.shape[-1]).float()
            w = hard - soft.detach() + soft
        else:
            w = F.one_hot(scores.argmax(-1), scores.shape[-1]).float()
        return (w.unsqueeze(-1) * vals).sum(1), w, scores

    def decode(self, states, question, enc=None, scene=None):
        B = states.shape[0]
        if states.shape[1] < 2:
            states = torch.cat([states, states.new_zeros(B, 2 - states.shape[1], states.shape[2])], 1)
        parts = [states.flatten(1), self.q(question)]
        if self.cfg.bypass:
            _, keys, vals, mask, _ = enc if enc is not None else self.encode(scene, question)
            qa, qb = self.byp(question).chunk(2, -1)
            for qq in (qa, qb):
                s = (keys @ qq.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, -1e9)
                parts.append((s.softmax(-1).unsqueeze(-1) * vals).sum(1))
        return self.dec(torch.cat(parts, -1))

    def forward(self, scene, question, noise=None, patch=None, tau=1.0, train=False, gen=None):
        """patch: dict {(k, i): tensor} replaces z after i denoising steps of state k (i=0 is z_T, i=T is z_0)."""
        cfg = self.cfg
        B = scene.shape[0]
        zT, eps = noise if noise is not None else self.noise(B, scene.device, gen)
        enc = self.encode(scene, question)
        _, keys, vals, mask, qh = enc
        states, trajs, reads, scores_all = [], [], [], []
        for k in range(cfg.K):
            prefix = torch.stack(states, 1).mean(1) if states else zT.new_zeros(B, cfg.d)
            base = qh + self.p_in(prefix) + self.k_emb.weight[k]
            z = zT[k]
            if patch and (k, 0) in patch:
                z = patch[(k, 0)]
            traj, rk, sk = [z], [], []
            for i, t in enumerate(range(cfg.T, 0, -1), start=1):
                h = F.gelu(base + self.z_in(z) + self.t_emb.weight[t])
                qv = self.query(h)
                r, w, s = self.read(keys, vals, mask, qv, tau, train)
                zhat = self.out(torch.cat([r, h], -1))
                z = (1 - cfg.beta) * z + cfg.beta * zhat + self.sigma_t(t) * eps[k, i - 1]
                if patch and (k, i) in patch:
                    z = patch[(k, i)]
                traj.append(z)
                rk.append(w)
                sk.append(s)
            states.append(z)
            trajs.append(torch.stack(traj, 1))
            reads.append(torch.stack(rk, 1))
            scores_all.append(torch.stack(sk, 1))
        S = torch.stack(states, 1)
        return {
            "logits": self.decode(S, question, enc),
            "states": S,
            "traj": torch.stack(trajs, 1),
            "reads": torch.stack(reads, 1),
            "scores": torch.stack(scores_all, 1),
        }
