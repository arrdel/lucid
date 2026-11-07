"""LUCID Compositional / Shortcut-Breaking OOD Generalization Benchmark (CoGenT-Style).

Implements the systematic generalization test required in todo.md (Section 3 & Section 6 Fig. E)
and Causal_Latent_Diffusion_Reasoning1.pdf (Section 2.1):
  - Condition A (IID Train & IID Val): Biased spatial layout where the single-object shortcut
    ("is x_A on the left side of the image?") succeeds ~85% of the time.
  - Condition B (OOD Systematic Generalization Val): Both objects A and B are placed on the
    opposite side of the scene from the training prior (e.g. both in the right half [0.55, 0.95]
    when A < B, or both in the left half [0.05, 0.45] when A > B).
    A genuine two-object relational reasoner (state 0 -> x_A, state 1 -> x_B, compare x_A < x_B)
    generalizes to Condition B, whereas shortcut / outcome-broadcast models collapse below chance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cdr.bind_data import FEAT_DIM, QUESTION_DIM, SIDE_DIM, build_bind_cache
from cdr.causal import twin_causal_report
from cdr.clevr_data import COLORS
from cdr.config import Config
from cdr.interp.data import X, shortcut_ceiling, slots
from cdr.model import CDRModel
from cdr.rollout import sample_trajectory
from cdr.tasks import Batch
from cdr.train import current_git_sha, device_label, pretrain_step, rl_step, seed_everything


def apply_cogent_layout(
    raw: dict[str, torch.Tensor],
    bias_prob: float = 0.85,
    ood: bool = False,
    split_seed: int = 0,
) -> Batch:
    """Apply Condition A (biased IID) or Condition B (OOD shortcut-inverted) spatial coordinates."""
    g = torch.Generator().manual_seed(split_seed)
    scene = raw["scene"].clone()
    question = raw["question"].clone()
    a_idx, b_idx = slots(scene, question)
    n = scene.shape[0]
    rows = torch.arange(n)

    # True binary relational label y* = 1[x_A < x_B]
    y = raw["answer"].long().clone()
    u_align = torch.rand(n, generator=g) < (1.0 - bias_prob if ood else bias_prob)

    r1 = torch.rand(n, generator=g)
    r2 = torch.rand(n, generator=g)

    xa_align_1 = 0.16 + 0.18 * r1
    xb_align_1 = 0.55 + 0.35 * r2

    xa_align_0 = 0.66 + 0.18 * r1
    xb_align_0 = 0.10 + 0.35 * r2

    xa_ood_1 = 0.66 + 0.18 * r1
    xb_ood_1 = xa_ood_1 + 0.06 + (0.96 - (xa_ood_1 + 0.06)) * r2

    xa_ood_0 = 0.16 + 0.18 * r1
    xb_ood_0 = 0.04 + (xa_ood_0 - 0.10) * r2

    xa = torch.where(
        u_align,
        torch.where(y == 1, xa_align_1, xa_align_0),
        torch.where(y == 1, xa_ood_1, xa_ood_0),
    )
    xb = torch.where(
        u_align,
        torch.where(y == 1, xb_align_1, xb_align_0),
        torch.where(y == 1, xb_ood_1, xb_ood_0),
    )

    scene[rows, a_idx, X] = xa
    scene[rows, b_idx, X] = xb
    ans = (xa < xb).long()
    relation = raw["relation"].long().clone() if "relation" in raw else torch.full((n,), 3, dtype=torch.long)
    unrelated = raw["unrelated"].long().clone() if "unrelated" in raw else torch.zeros(n, dtype=torch.long)
    side = raw["side"].clone() if "side" in raw else torch.zeros(n, SIDE_DIM)
    return Batch(
        scene=scene,
        question=question,
        answer=ans,
        relation=relation,
        unrelated=unrelated,
        factor_id=torch.zeros(n, dtype=torch.long),
        side=side,
    )


def build_cogent_splits(
    root: str | Path,
    n_train: int = 8000,
    n_val: int = 1000,
    bias_prob: float = 0.85,
    seed: int = 0,
) -> dict[str, Batch]:
    """Construct Condition A (biased IID train & val) and Condition B (OOD shortcut-inverted val)."""
    tr_path = build_bind_cache(root, "train", n_train, seed=seed)
    va_path = build_bind_cache(root, "val", n_val, seed=seed)
    tr_raw = torch.load(tr_path, weights_only=False)
    va_raw = torch.load(va_path, weights_only=False)

    return {
        "train_iid": apply_cogent_layout(tr_raw, bias_prob=bias_prob, ood=False, split_seed=seed + 10),
        "val_iid": apply_cogent_layout(va_raw, bias_prob=bias_prob, ood=False, split_seed=seed + 20),
        "val_ood": apply_cogent_layout(va_raw, bias_prob=bias_prob, ood=True, split_seed=seed + 30),
    }


def make_cogent_config(method: str, seed: int, steps: int, pretrain_steps: int, out_dir: str) -> Config:
    k_max = 1 if method == "k1" else 2
    credit = "state_measured"
    stop = "fixed"
    lg, ls = 0.2, 0.5
    if method == "k2_broadcast":
        credit = "broadcast"
    elif method == "k2_terminal":
        credit = "terminal_critic"
    elif method == "k2_answer":
        lg, ls = 0.0, 0.0
    elif method == "k2_both":
        stop = "both"

    return Config(
        task="clevr",
        seed=seed,
        steps=steps,
        pretrain_steps=pretrain_steps,
        batch_size=64,
        group_size=4,
        n_slots=1,
        slot_dim=32,
        hidden=128,
        feat_dim=FEAT_DIM,
        question_dim=QUESTION_DIM,
        n_classes=2,
        k_max=k_max,
        t_max=3,
        sigma=0.3,
        credit=credit,
        stop=stop,
        lambda_ground=lg,
        lambda_struct=ls,
        lambda_comp=0.01,
        struct_classes=6,
        side_dim=SIDE_DIM,
        use_images=False,
        one_object=True,
        out_dir=out_dir,
    )


@torch.no_grad()
def eval_batch(model: CDRModel, batch: Batch, cfg: Config) -> tuple[float, float]:
    model.eval()
    rollout = sample_trajectory(model, batch, cfg)
    pred = model.decode(rollout.states, rollout.valid, rollout.h).argmax(dim=-1)
    acc = float((pred == batch.answer).float().mean())
    cost = float(rollout.cost.mean())
    return acc, cost


def run_cogent_experiment(
    root: str | Path,
    method: str,
    seed: int = 0,
    steps: int = 1000,
    pretrain_steps: int = 400,
    n_train: int = 8000,
    n_val: int = 1000,
    out_dir: str | Path = "runs/cogent_gen",
    device: torch.device | None = None,
) -> dict[str, object]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = build_cogent_splits(root, n_train=n_train, n_val=n_val, seed=seed)
    tr = splits["train_iid"].to(device)
    val_iid = splits["val_iid"].to(device)
    val_ood = splits["val_ood"].to(device)

    cfg = make_cogent_config(method, seed, steps, pretrain_steps, str(out_dir))
    seed_everything(seed, deterministic=True)
    model = CDRModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator(device=device).manual_seed(seed)

    def sample_minibatch() -> Batch:
        idx = torch.randint(0, tr.scene.shape[0], (cfg.batch_size,), generator=gen, device=device)
        return Batch(
            scene=tr.scene[idx],
            question=tr.question[idx],
            answer=tr.answer[idx],
            relation=tr.relation[idx],
            unrelated=tr.unrelated[idx],
            factor_id=tr.factor_id[idx],
            side=tr.side[idx],
        )

    for _ in range(cfg.pretrain_steps):
        opt.zero_grad(set_to_none=True)
        loss = pretrain_step(model, sample_minibatch(), cfg)
        loss.backward()
        opt.step()

    model.freeze_reference()
    for _ in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        stats = rl_step(model, sample_minibatch(), cfg)
        stats["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    acc_iid, cost_iid = eval_batch(model, val_iid, cfg)
    acc_ood, cost_ood = eval_batch(model, val_ood, cfg)
    causal_ood = twin_causal_report(model, val_ood, cfg, seed=seed)
    sc = evaluate_single_object_shortcut(splits["val_iid"], splits["val_ood"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    n_iid_actual = int(val_iid.answer.shape[0])
    n_ood_actual = int(val_ood.answer.shape[0])
    se_iid = math.sqrt(acc_iid * (1.0 - acc_iid) / max(n_iid_actual, 1))
    se_ood = math.sqrt(acc_ood * (1.0 - acc_ood) / max(n_ood_actual, 1))
    row = {
        "method": method,
        "mode": "cogent",
        "backbone": "slots",
        "seed": seed,
        "steps": steps,
        "pretrain_steps": pretrain_steps,
        "k_max": cfg.k_max,
        "accuracy": acc_ood,
        "val_se": se_ood,
        "mean_cost": cost_ood,
        "majority": sc["majority_ood"],
        "n_val": n_ood_actual,
        "git_sha": current_git_sha(),
        "device": device_label(device),
        "acc_iid": acc_iid,
        "se_iid": se_iid,
        "acc_ood": acc_ood,
        "se_ood": se_ood,
        "gen_gap": acc_ood - acc_iid,
        "cost_iid": cost_iid,
        "cost_ood": cost_ood,
        "majority_iid": sc["majority_iid"],
        "majority_ood": sc["majority_ood"],
        "iid_shortcut_ceiling": sc["iid_shortcut_acc"],
        "ood_shortcut_ceiling": sc["ood_shortcut_acc"],
        "iid_fixed_sign_ood_shortcut": sc["iid_fixed_sign_ood_shortcut"],
        "best_sign_ood_shortcut": sc["best_sign_ood_shortcut"],
        "causal_ood": causal_ood,
    }
    (out_path / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def evaluate_single_object_shortcut(val_iid: Batch, val_ood: Batch) -> dict[str, float]:
    """Fit best 1-object threshold rule on IID (Condition A) and evaluate it on OOD (Condition B).

    Distinguishes two OOD quantities (Issue #2):
    - `iid_fixed_sign_ood_shortcut` (`ood_shortcut_acc`): accuracy on OOD of the threshold and sign
      selected on IID (~0.15 when the correlation is inverted).
    - `best_sign_ood_shortcut`: oracle 1-object threshold on OOD scanning both signs (~0.85).
    """
    a_iid, _ = slots(val_iid.scene, val_iid.question)
    a_ood, _ = slots(val_ood.scene, val_ood.question)
    xa_iid = val_iid.scene[torch.arange(a_iid.shape[0]), a_iid, X]
    xa_ood = val_ood.scene[torch.arange(a_ood.shape[0]), a_ood, X]
    y_iid = val_iid.answer.float()
    y_ood = val_ood.answer.float()
    best_iid = 0.0
    fixed_sign_ood = 0.0
    best_sign_ood = 0.0
    for thr in torch.linspace(0.0, 1.0, 201):
        for sign in (1.0, -1.0):
            pred_iid = ((xa_iid - thr) * sign < 0).float()
            acc_iid = float((pred_iid == y_iid).float().mean())
            pred_ood = ((xa_ood - thr) * sign < 0).float()
            acc_ood = float((pred_ood == y_ood).float().mean())
            best_sign_ood = max(best_sign_ood, acc_ood)
            if acc_iid > best_iid:
                best_iid = acc_iid
                fixed_sign_ood = acc_ood
    maj_iid = float(max(y_iid.mean(), 1.0 - y_iid.mean()))
    maj_ood = float(max(y_ood.mean(), 1.0 - y_ood.mean()))
    return {
        "iid_shortcut_acc": best_iid,
        "ood_shortcut_acc": fixed_sign_ood,
        "iid_fixed_sign_ood_shortcut": fixed_sign_ood,
        "best_sign_ood_shortcut": best_sign_ood,
        "majority_iid": maj_iid,
        "majority_ood": maj_ood,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LUCID CoGenT-style OOD generalization benchmark")
    parser.add_argument("--root", default="data/CLEVR_v1.0")
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--pretrain-steps", type=int, default=400)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    row = run_cogent_experiment(
        root=args.root,
        method=args.method,
        seed=args.seed,
        steps=args.steps,
        pretrain_steps=args.pretrain_steps,
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
    )
    print(
        json.dumps(
            {
                "method": row["method"],
                "seed": row["seed"],
                "acc_iid": row["acc_iid"],
                "acc_ood": row["acc_ood"],
                "cost_ood": row["cost_ood"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
