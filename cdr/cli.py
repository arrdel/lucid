"""Entry points for training, matched evaluation, and causal tests."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from cdr.causal import run_causal
from cdr.config import Config
from cdr.evaluate import (
    evaluate_discrete,
    evaluate_policy,
    evaluate_router,
    probe_trace,
    train_discrete,
)
from cdr.model import CDRModel
from cdr.tasks import sample_batch
from cdr.train import current_git_sha, device_label, load_checkpoint, seed_everything, train


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _load(checkpoint: Path, device: torch.device) -> tuple[CDRModel, Config]:
    model, _, cfg, _, _ = load_checkpoint(checkpoint, device, resume_rng=False)
    model.eval()
    return model, cfg


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    for key in ("steps", "pretrain_steps", "batch_size", "eval_batches", "seed"):
        value = getattr(args, key, None)
        if value is not None:
            setattr(cfg, key, value)
    if getattr(args, "out_dir", None):
        cfg.out_dir = args.out_dir
    if getattr(args, "credit", None):
        cfg.credit = args.credit
    if getattr(args, "stop", None):
        cfg.stop = args.stop
    return cfg


def _majority_rate(cfg: Config) -> float:
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 100)
    labels = [
        sample_batch(cfg.task, cfg.batch_size, cfg.n_slots, gen).answer
        for _ in range(max(cfg.eval_batches, 1))
    ]
    all_y = torch.cat(labels)
    counts = torch.bincount(all_y, minlength=max(cfg.n_classes, 1)).float()
    return float((counts.max() / counts.sum().clamp_min(1.0)).item())


def cmd_train(args: argparse.Namespace) -> None:
    cfg = _apply_overrides(Config.from_json(args.config), args)
    device = _device(args.device)
    path = train(cfg, device)
    model, loaded = _load(path / "checkpoint.pt", device)
    ev = evaluate_policy(model, loaded, device, name=loaded.credit + "/" + loaded.stop)
    n_val = max(loaded.eval_batches * loaded.batch_size, 1)
    se = math.sqrt(ev.accuracy * (1.0 - ev.accuracy) / n_val)
    row = {
        "method": loaded.credit if loaded.stop == "fixed" else f"{loaded.credit}_{loaded.stop}",
        "mode": loaded.task,
        "backbone": "slots",
        "seed": loaded.seed,
        "steps": loaded.steps,
        "pretrain_steps": loaded.pretrain_steps,
        "k_max": loaded.k_max,
        "accuracy": ev.accuracy,
        "mean_cost": ev.mean_cost,
        "majority": _majority_rate(loaded),
        "n_val": n_val,
        "val_se": se,
        "git_sha": current_git_sha(),
        "device": device_label(device),
    }
    (path / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    print(path / "checkpoint.pt")


def cmd_eval(args: argparse.Namespace) -> None:
    device = _device(args.device)
    model, cfg = _load(Path(args.checkpoint), device)
    cfg.eval_batches = args.eval_batches or cfg.eval_batches
    result = evaluate_policy(model, cfg, device, name=cfg.credit + "/" + cfg.stop)
    print(json.dumps(result.as_dict(), indent=2))


def cmd_causal(args: argparse.Namespace) -> None:
    device = _device(args.device)
    model, cfg = _load(Path(args.checkpoint), device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 7)
    batch = sample_batch(cfg.task, args.batch_size, cfg.n_slots, generator).to(device)
    report = run_causal(model, batch, cfg)
    print(json.dumps(report.as_dict(), indent=2))


def cmd_compare(args: argparse.Namespace) -> None:
    device = _device(args.device)
    base = _apply_overrides(Config.from_json(args.config), args)
    rows = []
    discrete = train_discrete(base, device)
    rows.append(evaluate_discrete(discrete, base, device).as_dict())
    trained: dict[str, tuple[CDRModel, Config]] = {}
    for credit in ("broadcast", "terminal_critic", "state_measured"):
        cfg = Config(**asdict(base))
        cfg.credit = credit
        cfg.stop = "fixed"
        cfg.out_dir = str(Path(base.out_dir) / credit)
        train(cfg, device)
        model, loaded = _load(Path(cfg.out_dir) / "checkpoint.pt", device)
        trained[credit] = (model, loaded)
        rows.append(evaluate_policy(model, loaded, device, name=credit).as_dict())
    model, loaded = trained["state_measured"]
    rows.append(evaluate_router(model, loaded, device).as_dict())
    both = Config(**asdict(base))
    both.credit = "state_measured"
    both.stop = "both"
    both.out_dir = str(Path(base.out_dir) / "state_measured_both_stops")
    train(both, device)
    model, loaded = _load(Path(both.out_dir) / "checkpoint.pt", device)
    rows.append(evaluate_policy(model, loaded, device, name="state_measured/both").as_dict())
    generator = torch.Generator(device="cpu")
    generator.manual_seed(base.seed)
    probe_batch = sample_batch(base.task, min(8, base.batch_size), base.n_slots, generator).to(device)
    fixed_model, fixed_cfg = trained["state_measured"]
    traces = probe_trace(fixed_model, probe_batch, fixed_cfg)
    out = Path(base.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"results": rows, "probe_trace": traces, "git_sha": current_git_sha()}
    (out / "compare.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def cmd_smoke(args: argparse.Namespace) -> None:
    cfg = Config(
        task="spatial",
        seed=0,
        steps=1,
        pretrain_steps=1,
        batch_size=4,
        group_size=2,
        hidden=32,
        slot_dim=8,
        k_max=2,
        t_max=2,
        eval_batches=1,
        log_every=1,
        out_dir=args.out_dir,
        credit="state_measured",
        stop="fixed",
    )
    device = torch.device("cpu")
    seed_everything(cfg.seed, deterministic=True)
    out_path = train(cfg, device)
    model, loaded = _load(out_path / "checkpoint.pt", device)
    seed_everything(cfg.seed + 100, deterministic=True)
    result = evaluate_policy(model, loaded, device, name="smoke")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    batch = sample_batch(cfg.task, 4, cfg.n_slots, generator)
    report = run_causal(model, batch, loaded)
    n_val = max(cfg.eval_batches * cfg.batch_size, 1)
    se = math.sqrt(result.accuracy * (1.0 - result.accuracy) / n_val)
    payload = {
        "method": "state_measured",
        "mode": cfg.task,
        "backbone": "slots",
        "seed": cfg.seed,
        "steps": cfg.steps,
        "pretrain_steps": cfg.pretrain_steps,
        "k_max": cfg.k_max,
        "accuracy": result.accuracy,
        "mean_cost": result.mean_cost,
        "majority": _majority_rate(cfg),
        "n_val": n_val,
        "val_se": se,
        "git_sha": current_git_sha(),
        "device": device_label(device),
        "eval": result.as_dict(),
        "causal": report.as_dict(),
    }
    (out_path / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="LUCID / Continuous Diffusion Reasoning experiments")
    parser.add_argument("--device", default="auto")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("--config", required=True)
    train_p.add_argument("--steps", type=int)
    train_p.add_argument("--pretrain-steps", type=int, dest="pretrain_steps")
    train_p.add_argument("--batch-size", type=int, dest="batch_size")
    train_p.add_argument("--eval-batches", type=int, dest="eval_batches")
    train_p.add_argument("--seed", type=int)
    train_p.add_argument("--out-dir", dest="out_dir")
    train_p.add_argument("--credit")
    train_p.add_argument("--stop")
    train_p.set_defaults(func=cmd_train)

    eval_p = sub.add_parser("eval")
    eval_p.add_argument("--checkpoint", required=True)
    eval_p.add_argument("--eval-batches", type=int, dest="eval_batches")
    eval_p.set_defaults(func=cmd_eval)

    causal_p = sub.add_parser("causal")
    causal_p.add_argument("--checkpoint", required=True)
    causal_p.add_argument("--batch-size", type=int, default=32)
    causal_p.set_defaults(func=cmd_causal)

    compare_p = sub.add_parser("compare")
    compare_p.add_argument("--config", required=True)
    compare_p.add_argument("--steps", type=int)
    compare_p.add_argument("--pretrain-steps", type=int, dest="pretrain_steps")
    compare_p.add_argument("--batch-size", type=int, dest="batch_size")
    compare_p.add_argument("--eval-batches", type=int, dest="eval_batches")
    compare_p.add_argument("--seed", type=int)
    compare_p.add_argument("--out-dir", dest="out_dir")
    compare_p.set_defaults(func=cmd_compare)

    smoke_p = sub.add_parser("smoke")
    smoke_p.add_argument("--out-dir", default="runs/smoke")
    smoke_p.set_defaults(func=cmd_smoke)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
