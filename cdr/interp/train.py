"""Train one interpretability variant (supervised end to end through sampled denoising; no RL)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from cdr.interp.data import X, load, slots
from cdr.interp.model import VARIANTS, Reasoner

OUT = Path(__file__).resolve().parents[2] / "runs" / "interp"


def evaluate(model, data, device, bs=2000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(data["answer"]), bs):
            s, q, y = (data[k][i : i + bs].to(device) for k in ("scene", "question", "answer"))
            gen = torch.Generator(device=device).manual_seed(1000 + i)
            correct += (model(s, q, gen=gen)["logits"].argmax(-1) == y).sum().item()
    model.train()
    return correct / len(data["answer"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    cfg = VARIANTS[args.variant]
    model = Reasoner(cfg).to(device)
    train, val = load("train", 60000), load("val", 4000)
    tr = {k: v.to(device) for k, v in train.items()}
    a_slot, b_slot = slots(tr["scene"], tr["question"])
    rows = torch.arange(len(a_slot), device=device)
    xa, xb = tr["scene"][rows, a_slot, X], tr["scene"][rows, b_slot, X]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 300) * 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )
    run = OUT / f"{args.variant}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for step in range(args.steps):
        idx = torch.randint(0, len(rows), (args.bs,), device=device)
        tau = max(0.3, 1.0 - step / (0.6 * args.steps))
        out = model(tr["scene"][idx], tr["question"][idx], tau=tau, train=True)
        loss = F.cross_entropy(out["logits"], tr["answer"][idx])
        if cfg.stepsup:
            targets = [a_slot[idx], b_slot[idx]]
            xs = [xa[idx], xb[idx]]
            for k in range(cfg.K):
                sc = out["scores"][:, k]
                loss = loss + F.cross_entropy(sc.flatten(0, 1), targets[k].repeat_interleave(cfg.T))
                loss = loss + 4 * F.mse_loss(model.aux_x(out["states"][:, k]).squeeze(-1), xs[k])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 1000 == 0 or step == args.steps - 1:
            acc = evaluate(model, val, device)
            log.append({"step": step + 1, "loss": float(loss), "val_acc": acc, "sec": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
    torch.save({"cfg": cfg.dict(), "state": model.state_dict()}, run / "model.pt")
    (run / "train_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
