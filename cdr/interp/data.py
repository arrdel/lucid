"""Binding data and counterfactual twins.

A twin edits only slot x-coordinates, so the intermediate variable c = (x_A, x_B)
is known and the twin answer y*(x') is computed exactly.
"""

from __future__ import annotations

from pathlib import Path

import torch

from cdr.bind_data import build_bind_cache
from cdr.clevr_data import COLORS

ROOT = Path(__file__).resolve().parents[2] / "data" / "CLEVR_v1.0"
X = len(COLORS) + 3
PRESENT = -1
MARGIN = 0.05


def load(split: str, limit: int) -> dict[str, torch.Tensor]:
    path = build_bind_cache(ROOT, split, limit, seed=0)
    blob = torch.load(path, weights_only=False)
    return {"scene": blob["scene"], "question": blob["question"], "answer": blob["answer"].long()}


def slots(scene: torch.Tensor, question: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    colors = scene[..., : len(COLORS)]
    a = (colors * question[:, None, : len(COLORS)]).sum(-1).argmax(-1)
    b = (colors * question[:, None, len(COLORS) :]).sum(-1).argmax(-1)
    return a, b


def label(scene: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    rows = torch.arange(scene.shape[0])
    return (scene[rows, a, X] < scene[rows, b, X]).long()


def _other_side(anchor: torch.Tensor, current: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    left = current < anchor
    u = torch.rand(anchor.shape, generator=g)
    hi = (anchor + MARGIN + u * (0.97 - anchor - MARGIN)).clamp(max=0.97)
    lo = (0.03 + u * (anchor - MARGIN - 0.03)).clamp(min=0.03)
    return torch.where(left, hi, lo)


def _same_side(anchor: torch.Tensor, current: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    left = current < anchor
    u = torch.rand(anchor.shape, generator=g)
    lo = 0.03 + u * (anchor - MARGIN - 0.03).clamp(min=0)
    hi = anchor + MARGIN + u * (0.97 - anchor - MARGIN).clamp(min=0)
    return torch.where(left, lo, hi)


def twins(data: dict[str, torch.Tensor], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Return twin sets keyed by edit type, each with a validity mask."""
    g = torch.Generator().manual_seed(seed)
    scene, question = data["scene"], data["question"]
    a, b = slots(scene, question)
    rows = torch.arange(scene.shape[0])
    xa, xb = scene[rows, a, X], scene[rows, b, X]
    out = {}

    def make(slot, value, valid):
        s = scene.clone()
        s[rows, slot, X] = value
        y = label(s, a, b)
        return {"scene": s, "question": question, "answer": y, "valid": valid}

    va = _other_side(xb, xa, g)
    out["flip_A"] = make(a, va, (va - xb).abs() >= MARGIN * 0.99)
    vb = _other_side(xa, xb, g)
    out["flip_B"] = make(b, vb, (vb - xa).abs() >= MARGIN * 0.99)
    vs = _same_side(xa, xb, g)
    room = torch.where(xb < xa, xa - MARGIN - 0.03, 0.97 - xa - MARGIN)
    out["stay_B"] = make(b, vs, (room > 0.1) & ((vs - xb).abs() > 0.05))

    present = scene[..., PRESENT] > 0
    present[rows, a] = False
    present[rows, b] = False
    has = present.any(-1)
    weights = present.float() + (~has)[:, None].float()
    d = torch.multinomial(weights, 1, generator=g).squeeze(-1)
    vd = torch.rand(scene.shape[0], generator=g) * 0.94 + 0.03
    out["move_other"] = make(d, vd, has)
    for name in ("flip_A", "flip_B"):
        out[name]["valid"] &= out[name]["answer"] != data["answer"]
    out["stay_B"]["valid"] &= out["stay_B"]["answer"] == data["answer"]
    return out


def shortcut_ceiling(
    data: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Best single-threshold accuracy using only x_A or only x_B.

    If `reference` is provided (e.g. IID Condition A), also evaluates the
    threshold and sign selected on `reference` when applied to `data` (e.g. OOD
    Condition B), returned under `x_A_only_ref_sign` and `x_B_only_ref_sign`.
    """
    a, b = slots(data["scene"], data["question"])
    rows = torch.arange(a.shape[0])
    y = data["answer"].float()
    res: dict[str, float] = {}
    ref_ab = slots(reference["scene"], reference["question"]) if reference is not None else None
    ref_rows = torch.arange(ref_ab[0].shape[0]) if ref_ab is not None else None
    ref_y = reference["answer"].float() if reference is not None else None

    for idx_slot, (name, x) in enumerate(
        (("x_A_only", data["scene"][rows, a, X]), ("x_B_only", data["scene"][rows, b, X]))
    ):
        best = 0.0
        best_ref = -1.0
        ref_eval = 0.0
        x_ref = (
            reference["scene"][ref_rows, ref_ab[idx_slot], X]
            if (reference is not None and ref_ab is not None and ref_rows is not None)
            else None
        )
        for thr in torch.linspace(0, 1, 201):
            for sign in (1, -1):
                pred = ((x - thr) * sign < 0).float()
                acc = float((pred == y).float().mean())
                best = max(best, acc)
                if x_ref is not None and ref_y is not None:
                    pred_ref = ((x_ref - thr) * sign < 0).float()
                    acc_ref = float((pred_ref == ref_y).float().mean())
                    if acc_ref > best_ref:
                        best_ref = acc_ref
                        ref_eval = acc
        res[name] = best
        if x_ref is not None:
            res[f"{name}_ref_sign"] = ref_eval
    res["majority"] = float(max(y.mean(), 1 - y.mean()))
    return res
