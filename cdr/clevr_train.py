"""Feasibility runs on CLEVR yes/no questions.

One process, one method, one GPU. The shell launcher spreads methods across
the eight A6000s. Answer accuracy is the comparison. Scene-graph rewards are
an extra measurement, so answer-only credit is a separate method.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cdr.clevr_data import SIDE_DIM, ClevrYesNo, collate_clevr
from cdr.config import Config
from cdr.model import CDRModel, local_color_mask
from cdr.rollout import sample_trajectory
from cdr.tasks import Batch
from cdr.train import current_git_sha, device_label, pretrain_step, rl_step, save_checkpoint, seed_everything


class FrozenProbe(nn.Module):
    """Head on frozen CLIP tokens. thoughts=2 is the Coconut-style control: supervised continuous states, no diffusion and no policy gradient."""

    def __init__(self, feat: int, question_dim: int, hidden: int, thoughts: int = 0, bins: int | None = None):
        super().__init__()
        self.thoughts = thoughts
        self.bins = bins
        self.image = nn.Linear(feat, hidden)
        self.question = nn.Linear(question_dim, hidden)
        self.step = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 2)

    def forward(self, batch: Batch) -> torch.Tensor:
        feat = batch.scene
        if self.bins is not None:
            feat = torch.tanh(feat)
            feat = (feat * self.bins).floor().clamp(max=self.bins - 1) / self.bins
        state = self.image(feat.mean(dim=1)) + self.question(batch.question)
        question = self.question(batch.question)
        for _ in range(self.thoughts):
            state = state + self.step(torch.cat([state, question], dim=-1))
        return self.head(state)


class DirectClassifier(nn.Module):
    def __init__(self, hidden: int, question_dim: int, bins: int | None = None):
        super().__init__()
        self.bins = bins
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden // 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden // 2, hidden, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 16 + 48 + question_dim, hidden), nn.Tanh(), nn.Linear(hidden, 2)
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        image = batch.scene
        if self.bins is not None:
            image = (image * self.bins).floor().clamp(max=self.bins - 1) / self.bins
        flat = self.stem(image).flatten(1)
        color = F.adaptive_avg_pool2d(local_color_mask(image), 4).flatten(1)
        return self.head(torch.cat([flat, color, batch.question], dim=-1))


class LatentAR(nn.Module):
    """Supervised continuous thoughts, without a diffusion schedule."""

    def __init__(self, hidden: int, question_dim: int, steps: int):
        super().__init__()
        self.steps = steps
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden // 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden // 2, hidden, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.question = nn.Linear(question_dim, hidden)
        self.pool = nn.Linear(hidden * 16 + 48, hidden)
        self.step = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 2)

    def forward(self, batch: Batch) -> torch.Tensor:
        color = F.adaptive_avg_pool2d(local_color_mask(batch.scene), 4).flatten(1)
        state = self.pool(torch.cat([self.stem(batch.scene).flatten(1), color], dim=-1)) + self.question(
            batch.question
        )
        for _ in range(self.steps):
            state = state + self.step(torch.cat([state, self.question(batch.question)], dim=-1))
        return self.head(state)


class BindProbe(nn.Module):
    """Reads every object slot at once. This is the ceiling, not the policy."""

    def __init__(self, n_objects: int, feat: int, question_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_objects * feat + question_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2),
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        flat = torch.cat([batch.scene.flatten(1), batch.question], dim=-1)
        return self.net(flat)


def clevr_config(args: argparse.Namespace, method: str) -> Config:
    credit = "state_measured"
    stop = "fixed"
    lambda_ground = 0.2
    lambda_struct = 0.5
    steps = args.steps
    pretrain = args.pretrain_steps
    if method == "broadcast":
        credit = "broadcast"
    elif method == "terminal_critic":
        credit = "terminal_critic"
    elif method == "inner_step":
        credit = "inner_step"
    elif method == "answer_only":
        lambda_ground = 0.0
        lambda_struct = 0.0
    elif method == "reason_stop":
        stop = "reason"
    elif method == "denoise_stop":
        stop = "denoise"
    elif method == "both_stops":
        stop = "both"
    elif method == "fixed_sft":
        steps = 0
    if getattr(args, "lambda_ground", None) is not None:
        lambda_ground = float(args.lambda_ground)
    if getattr(args, "lambda_struct", None) is not None:
        lambda_struct = float(args.lambda_struct)
    if getattr(args, "stop_override", None):
        stop = str(args.stop_override)
    if args.mode == "bind":
        from cdr.bind_data import FEAT_DIM, QUESTION_DIM, SIDE_DIM

        return Config(
            task="clevr",
            seed=args.seed,
            steps=steps,
            pretrain_steps=pretrain,
            batch_size=args.batch_size,
            group_size=getattr(args, "group_size", None) or 4,
            n_slots=1,
            slot_dim=getattr(args, "slot_dim", None) or 32,
            hidden=getattr(args, "hidden", None) or 128,
            feat_dim=FEAT_DIM,
            question_dim=QUESTION_DIM,
            n_classes=2,
            k_max=args.k_max,
            t_max=getattr(args, "t_max", None) or 3,
            sigma=0.3,
            credit=credit,
            stop=stop,
            lambda_ground=lambda_ground,
            lambda_struct=lambda_struct,
            lambda_comp=getattr(args, "lambda_comp", None) if getattr(args, "lambda_comp", None) is not None else 0.01,
            struct_classes=6,
            side_dim=SIDE_DIM,
            use_images=False,
            one_object=True,
            log_every=max(args.steps // 5, 1),
            out_dir=args.out_dir,
        )
    return Config(
        task="clevr",
        seed=args.seed,
        steps=steps,
        pretrain_steps=pretrain,
        batch_size=args.batch_size,
        group_size=2,
        n_slots=49 if args.backbone == "clip" else 16,
        slot_dim=64 if args.backbone == "clip" else 32,
        hidden=256 if args.backbone == "clip" else 64,
        feat_dim=768 if args.backbone == "clip" else 64,
        question_dim=512 if args.backbone == "clip" else 64,
        n_classes=2,
        k_max=args.k_max,
        t_max=3,
        sigma=0.3,
        credit=credit,
        stop=stop,
        lambda_ground=lambda_ground,
        lambda_struct=lambda_struct,
        lambda_comp=0.01,
        struct_classes=6,
        side_dim=SIDE_DIM,
        use_images=args.backbone != "clip",
        grid=4,
        log_every=max(args.steps // 5, 1),
        out_dir=args.out_dir,
    )


class FastTensorLoader:
    """Slice tensor-backed datasets directly without per-item Python collation."""

    def __init__(self, dataset, batch_size: int, shuffle: bool, seed: int = 0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.gen = torch.Generator().manual_seed(seed)

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i : i + self.batch_size]
            yield Batch(
                scene=self.dataset.scene[idx],
                question=self.dataset.question[idx],
                answer=self.dataset.answer[idx].long(),
                relation=self.dataset.relation[idx].long(),
                unrelated=self.dataset.unrelated[idx].long(),
                factor_id=torch.zeros(len(idx), dtype=torch.long),
                side=self.dataset.side[idx],
            )


def loaders(args: argparse.Namespace, batch_size: int):
    if args.mode == "bind":
        from cdr.bind_data import BindSet, cache_path as bind_cache

        train = BindSet(bind_cache(args.root, "train", args.train_limit))
        val = BindSet(bind_cache(args.root, "val", args.val_limit))
    elif args.backbone == "clip":
        from cdr.clip_cache import CachedClevr, cache_path

        train = CachedClevr(cache_path(args.root, "train", args.mode, args.train_limit))
        val = CachedClevr(cache_path(args.root, "val", args.val_limit))
    else:
        train = ClevrYesNo(args.root, "train", limit=args.train_limit, mode=args.mode)
        val = ClevrYesNo(args.root, "val", limit=args.val_limit, mode=args.mode)
    if hasattr(train, "scene") and isinstance(train.scene, torch.Tensor):
        train_loader = FastTensorLoader(train, batch_size=batch_size, shuffle=True, seed=args.seed)
        val_loader = FastTensorLoader(val, batch_size=batch_size, shuffle=False, seed=args.seed)
    else:
        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate_clevr)
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate_clevr)
    yes = sum(int(row["answer"] == "yes") for row in train.rows)
    majority = max(yes, len(train) - yes) / max(len(train), 1)
    return train_loader, val_loader, majority


def train_classifier(model: nn.Module, loader: DataLoader, steps: int, lr: float, device: torch.device) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    step = 0
    while step < steps:
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.answer)
            loss.backward()
            opt.step()
            step += 1
            if step % 25 == 0 or step >= steps:
                print(f"classifier step {step}/{steps} loss {float(loss):.3f}", flush=True)
            if step >= steps:
                break


@torch.no_grad()
def eval_classifier(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch).argmax(dim=-1)
        correct += int((pred == batch.answer).sum())
        total += batch.answer.numel()
    return correct / max(total, 1)


@torch.no_grad()
def eval_policy(model: CDRModel, loader: DataLoader, cfg: Config, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    cost = 0.0
    for batch in loader:
        batch = batch.to(device)
        rollout = sample_trajectory(model, batch, cfg)
        pred = model.decode(rollout.states, rollout.valid, rollout.h).argmax(dim=-1)
        correct += int((pred == batch.answer).sum())
        total += batch.answer.numel()
        cost += float(rollout.cost.sum())
    return correct / max(total, 1), cost / max(total, 1)


def train_policy(cfg: Config, loader: DataLoader, device: torch.device) -> CDRModel:
    torch.manual_seed(cfg.seed)
    model = CDRModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    step = 0
    while step < cfg.pretrain_steps:
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = pretrain_step(model, batch, cfg)
            loss.backward()
            opt.step()
            step += 1
            if step % 20 == 0 or step >= cfg.pretrain_steps:
                print(f"pretrain step {step}/{cfg.pretrain_steps} loss {float(loss):.3f}", flush=True)
            if step >= cfg.pretrain_steps:
                break
    if cfg.steps > 0:
        model.freeze_reference()
        step = 0
        while step < cfg.steps:
            for batch in loader:
                batch = batch.to(device)
                opt.zero_grad(set_to_none=True)
                stats = rl_step(model, batch, cfg)
                stats["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
                if step % 20 == 0 or step >= cfg.steps:
                    print(
                        f"rl step {step}/{cfg.steps} acc {float(stats['accuracy']):.3f} "
                        f"loss {float(stats['loss']):.3f}",
                        flush=True,
                    )
                if step >= cfg.steps:
                    break
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-limit", type=int, default=4000)
    parser.add_argument("--val-limit", type=int, default=500)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("spatial", "exist", "compose", "bind"), default="spatial")
    parser.add_argument("--backbone", choices=("pixels", "clip"), default="pixels")
    parser.add_argument("--k-max", type=int, default=2)
    parser.add_argument("--t-max", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--slot-dim", type=int, default=None)
    parser.add_argument("--lambda-ground", type=float, default=None)
    parser.add_argument("--lambda-struct", type=float, default=None)
    parser.add_argument("--lambda-comp", type=float, default=None)
    parser.add_argument("--stop-override", default=None)
    parser.add_argument("--thoughts", type=int, default=2)
    args = parser.parse_args()
    seed_everything(args.seed, deterministic=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, majority = loaders(args, args.batch_size)
    probe_lr = 1e-3 if args.backbone == "clip" or args.mode == "bind" else 3e-4
    causal_metrics = None
    if args.mode == "bind" and args.method == "direct":
        from cdr.bind_data import FEAT_DIM, N_OBJECTS, QUESTION_DIM

        model = BindProbe(N_OBJECTS, FEAT_DIM, QUESTION_DIM, 128).to(device)
        train_classifier(model, train_loader, args.steps + args.pretrain_steps, probe_lr, device)
        accuracy, cost = eval_classifier(model, val_loader, device), 1.0
    elif args.method == "direct":
        if args.backbone == "clip":
            model = FrozenProbe(768, 512, 256).to(device)
        else:
            model = DirectClassifier(64, 64).to(device)
        train_classifier(model, train_loader, args.steps + args.pretrain_steps, probe_lr, device)
        accuracy, cost = eval_classifier(model, val_loader, device), 1.0
    elif args.method == "discrete":
        if args.backbone == "clip":
            model = FrozenProbe(768, 512, 256, bins=4).to(device)
        else:
            model = DirectClassifier(64, 64, bins=4).to(device)
        train_classifier(model, train_loader, args.steps + args.pretrain_steps, probe_lr, device)
        accuracy, cost = eval_classifier(model, val_loader, device), 1.0
    elif args.method == "latent_ar":
        if args.backbone == "clip":
            model = FrozenProbe(768, 512, 256, thoughts=args.thoughts).to(device)
        else:
            model = LatentAR(64, 64, steps=args.thoughts).to(device)
        train_classifier(model, train_loader, args.steps + args.pretrain_steps, probe_lr, device)
        accuracy, cost = eval_classifier(model, val_loader, device), float(args.thoughts)
    else:
        cfg = clevr_config(args, args.method)
        model = train_policy(cfg, train_loader, device)
        accuracy, cost = eval_policy(model, val_loader, cfg, device)
        save_checkpoint(out / "checkpoint.pt", model, None, cfg, step=cfg.steps, phase="rl")
        if args.mode == "bind":
            from cdr.causal import twin_causal_report

            val_ds = val_loader.dataset
            full_val = Batch(
                scene=val_ds.scene.to(device),
                question=val_ds.question.to(device),
                answer=val_ds.answer.long().to(device),
                relation=val_ds.relation.long().to(device),
                unrelated=val_ds.unrelated.long().to(device),
                factor_id=torch.zeros(len(val_ds), dtype=torch.long, device=device),
                side=val_ds.side.to(device),
            )
            causal_metrics = twin_causal_report(model, full_val, cfg, seed=args.seed)
            if cfg.stop == "fixed" and cfg.k_max > 1:
                router = {}
                for thr in (0.75, 0.80, 0.85, 0.90):
                    with torch.no_grad():
                        r = sample_trajectory(model, full_val, cfg)
                        rv = torch.zeros_like(r.valid)
                        chosen = torch.zeros_like(full_val.answer)
                        chosen_cost = torch.zeros(full_val.answer.shape[0], device=device)
                        committed = torch.zeros(full_val.answer.shape[0], dtype=torch.bool, device=device)
                        for k in range(cfg.k_max):
                            rv[:, k] = True
                            probs = torch.softmax(model.decode(r.states, rv, r.h), dim=-1)
                            pred = probs.argmax(dim=-1)
                            sure = probs.max(dim=-1).values >= thr
                            take = ~committed
                            chosen = torch.where(take, pred, chosen)
                            p_cost = (1.0 + r.inner_steps[:, : k + 1]).sum(dim=-1)
                            chosen_cost = torch.where(take & sure, p_cost, chosen_cost)
                            committed = committed | sure
                        chosen_cost = torch.where(committed, chosen_cost, r.cost)
                        router[f"{thr:.2f}"] = {
                            "accuracy": float((chosen == full_val.answer).float().mean()),
                            "mean_cost": float(chosen_cost.mean()),
                        }
                causal_metrics["router_curve"] = router
    n_val = len(val_loader.dataset)
    se = math.sqrt(accuracy * (1.0 - accuracy) / max(n_val, 1))
    sha = current_git_sha()
    row = {
        "method": args.method,
        "mode": args.mode,
        "backbone": args.backbone,
        "seed": args.seed,
        "steps": args.steps,
        "k_max": args.k_max,
        "thoughts": args.thoughts,
        "accuracy": accuracy,
        "mean_cost": cost,
        "majority": majority,
        "n_val": n_val,
        "val_se": se,
        "git_sha": sha,
        "device": device_label(device),
    }
    if causal_metrics is not None:
        row["causal"] = causal_metrics
    (out / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
