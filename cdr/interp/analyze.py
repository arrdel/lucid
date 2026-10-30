"""Evaluate trained variants: accuracy, reads, twin interventions, two-clock swaps, probes, snapshots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cdr.clevr_data import COLORS
from cdr.interp.data import X, load, shortcut_ceiling, slots, twins
from cdr.interp.model import Cfg, Reasoner

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "interp"
FIG = ROOT / "figures" / "interp_exp"
NAMES = ["M1_one_state", "M2_answer_only", "M3_step_supervised", "M4_bypass", "M5_soft_read"]
SHORT = {
    "M1_one_state": "M1 one thought",
    "M2_answer_only": "M2 two thoughts,\nanswer-only",
    "M3_step_supervised": "M3 two thoughts,\nper-step credit",
    "M4_bypass": "M4 two thoughts\n+ decoder bypass",
    "M5_soft_read": "M5 two thoughts,\nsoft read",
}
NOISE_SEEDS = (11, 12, 13)
TWINS = ("flip_A", "flip_B", "stay_B", "move_other")
BLUE, ORANGE, GREEN, GRAY, INK = "#3b6fb6", "#e07b28", "#3a9a5b", "#9aa0a6", "#222222"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def load_model(path, device):
    blob = torch.load(path, weights_only=False, map_location=device)
    m = Reasoner(Cfg(**blob["cfg"])).to(device)
    m.load_state_dict(blob["state"])
    return m.eval()


def dev(d, device):
    return {k: v.to(device) for k, v in d.items()}


@torch.no_grad()
def run(m, d, seed, patch=None):
    g = torch.Generator(device=d["scene"].device).manual_seed(seed)
    noise = m.noise(d["scene"].shape[0], d["scene"].device, g)
    return m(d["scene"], d["question"], noise=noise, patch=patch), noise


@torch.no_grad()
def analyze_model(m, val, tw, probe_train):
    K, T = m.cfg.K, m.cfg.T
    a, b = slots(val["scene"], val["question"])
    rows = torch.arange(len(a), device=a.device)
    res = {"acc": [], "reads": {}, "swap": {}, "clock": {}, "noise_ctrl": {}}
    swap = {(n, k): [] for n in TWINS for k in list(range(K)) + ["all"]}
    clock = {(n, k, i): [] for n in ("flip_A", "flip_B", "stay_B") for k in range(K) for i in range(T + 1)}
    noise_ctrl = {k: [] for k in range(K)}
    for seed in NOISE_SEEDS:
        base, noise = run(m, val, seed)
        pb = base["logits"].argmax(-1)
        res["acc"].append(float((pb == val["answer"]).float().mean()))
        twin_out = {n: run(m, tw[n], seed)[0] for n in TWINS}
        for n in TWINS:
            t, to = tw[n], twin_out[n]
            pt = to["logits"].argmax(-1)
            ok = t["valid"] & (pb == val["answer"]) & (pt == t["answer"])
            for k in list(range(K)) + ["all"]:
                S = base["states"].clone()
                if k == "all":
                    S = to["states"].clone()
                else:
                    S[:, k] = to["states"][:, k]
                pp = m.decode(S, val["question"], m.encode(val["scene"], val["question"]))
                pp = pp.argmax(-1)
                hit = (pp == t["answer"]) if n.startswith("flip") else (pp == pb)
                swap[(n, k)].append(float(hit[ok].float().mean()))
            if n == "move_other":
                continue
            for k in range(K):
                for i in range(T + 1):
                    out = m(val["scene"], val["question"], noise=noise, patch={(k, i): to["traj"][:, k, i]})
                    pp = out["logits"].argmax(-1)
                    hit = (pp == t["answer"]) if n.startswith("flip") else (pp == pb)
                    clock[(n, k, i)].append(float(hit[ok].float().mean()))
        t, to = tw["flip_B"], twin_out["flip_B"]
        ok = t["valid"] & (pb == val["answer"])
        for k in range(K):
            delta = to["states"][:, k] - base["states"][:, k]
            r = torch.randn(delta.shape, generator=torch.Generator(device=delta.device).manual_seed(seed),
                            device=delta.device)
            r = r / r.norm(dim=-1, keepdim=True) * delta.norm(dim=-1, keepdim=True)
            S = base["states"].clone()
            S[:, k] = S[:, k] + r
            pp = m.decode(S, val["question"], m.encode(val["scene"], val["question"])).argmax(-1)
            noise_ctrl[k].append(float((pp == pb)[ok].float().mean()))
        if seed == NOISE_SEEDS[0]:
            last = base["reads"][:, :, -1].argmax(-1)
            allr = base["reads"].argmax(-1)
            for k in range(K):
                res["reads"][f"state{k + 1}"] = {
                    "A": float((allr[:, k] == a[:, None]).any(-1).float().mean()),
                    "B": float((allr[:, k] == b[:, None]).any(-1).float().mean()),
                    "last_A": float((last[:, k] == a).float().mean()),
                    "per_step_A": [float((allr[:, k, i] == a).float().mean()) for i in range(T)],
                    "per_step_B": [float((allr[:, k, i] == b).float().mean()) for i in range(T)],
                }
            keep = {"traj": base["traj"].cpu(), "reads": base["reads"].cpu(), "logits": base["logits"].cpu()}
    res["swap"] = {f"{n}|{k}": float(np.mean(v)) for (n, k), v in swap.items()}
    res["clock"] = {f"{n}|{k}|{i}": float(np.mean(v)) for (n, k, i), v in clock.items()}
    res["noise_ctrl"] = {str(k): float(np.mean(v)) for k, v in noise_ctrl.items()}
    res["acc_mean"] = float(np.mean(res["acc"]))
    res["probes"] = probes(m, probe_train, val)
    return res, keep


def ridge(Xtr, ytr, Xte, lam=1e-2):
    Xtr = torch.cat([Xtr, torch.ones_like(Xtr[:, :1])], 1)
    Xte = torch.cat([Xte, torch.ones_like(Xte[:, :1])], 1)
    w = torch.linalg.solve(Xtr.T @ Xtr + lam * torch.eye(Xtr.shape[1], device=Xtr.device), Xtr.T @ ytr)
    return Xte @ w


@torch.no_grad()
def probes(m, tr, val):
    K, T = m.cfg.K, m.cfg.T
    outs = {}
    feats = {}
    for name, d in (("tr", tr), ("val", val)):
        o, _ = run(m, d, 7)
        a, b = slots(d["scene"], d["question"])
        rows = torch.arange(len(a), device=a.device)
        feats[name] = (o["traj"], d["scene"][rows, a, X], d["scene"][rows, b, X], d["answer"].float())
    for k in range(K):
        for i in range(T + 1):
            Xtr, Xte = feats["tr"][0][:, k, i], feats["val"][0][:, k, i]
            for j, tgt in ((1, "x_A"), (2, "x_B")):
                pred = ridge(Xtr, feats["tr"][j], Xte)
                y = feats["val"][j]
                outs[f"{tgt}|{k}|{i}"] = float(1 - ((pred - y) ** 2).mean() / y.var())
            pred = ridge(Xtr, feats["tr"][3], Xte)
            outs[f"y|{k}|{i}"] = float(((pred > 0.5).float() == feats["val"][3]).float().mean())
    return outs


def mean_se(xs):
    xs = np.array(xs, dtype=float)
    return float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0


# ---------------------------------------------------------------- figures


def fig_accuracy(R, ceil):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for j, n in enumerate(NAMES):
        accs = [r["acc_mean"] for r in R[n]]
        mu, se = mean_se(accs)
        ax.bar(j, mu, yerr=se, color=BLUE if n != "M1_one_state" else GRAY, width=0.6, capsize=4)
        ax.scatter([j] * len(accs), accs, color=INK, s=10, zorder=3)
        ax.text(j, mu + 0.02, f"{mu:.3f}", ha="center", fontsize=9)
    ax.axhline(max(ceil["x_A_only"], ceil["x_B_only"]), color=ORANGE, ls="--", lw=1.2)
    ax.text(4.45, max(ceil["x_A_only"], ceil["x_B_only"]) + 0.01, "read only one object (best possible)",
            color=ORANGE, ha="right", fontsize=9)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.set_xticks(range(len(NAMES)), [SHORT[n] for n in NAMES], fontsize=8.5)
    ax.set_ylim(0.45, 1.07)
    ax.set_ylabel("val accuracy (3 seeds)")
    ax.set_title("Is A left of B?  Accuracy alone cannot tell the models apart", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "01_accuracy.png", dpi=170)
    plt.close(fig)


def fig_reads(R):
    fig, axes = plt.subplots(1, len(NAMES), figsize=(13, 2.9), sharey=True)
    for ax, n in zip(axes, NAMES):
        K = 1 if n == "M1_one_state" else 2
        for k in range(K):
            A = [r["reads"][f"state{k + 1}"]["A"] for r in R[n]]
            B = [r["reads"][f"state{k + 1}"]["B"] for r in R[n]]
            ax.bar(k * 3, np.mean(A), color=BLUE, width=0.9)
            ax.bar(k * 3 + 1, np.mean(B), color=ORANGE, width=0.9)
            ax.text(k * 3 + 0.5, -0.17, f"thought {k + 1}", ha="center", fontsize=9, transform=ax.transData)
        ax.set_xticks([])
        ax.set_ylim(0, 1.05)
        ax.set_title(SHORT[n].replace("\n", " "), fontsize=9)
    axes[0].set_ylabel("fraction of examples")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=BLUE, label="reads object A"), Patch(color=ORANGE, label="reads object B")],
                   fontsize=8, loc="upper left", frameon=False)
    for ax in axes:
        ax.axhline(0.2, color=GRAY, ls=":", lw=1)
    fig.suptitle("What does each thought look at?  (fraction of examples where any of the 6 inner steps reads A / B; dotted = chance for 5 objects)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "02_reads.png", dpi=170)
    plt.close(fig)


def fig_swaps(R):
    cols = ["flip_A", "flip_B", "stay_B", "move_other", "noise"]
    labels = ["IIA\nA moved", "IIA\nB moved", "Stay\nB same side", "Off\nother obj", "Noise\nsame norm"]
    fig, axes = plt.subplots(1, len(NAMES), figsize=(17, 3.4))
    for ax, n in zip(axes, NAMES):
        K = 1 if n == "M1_one_state" else 2
        M = np.zeros((K, len(cols)))
        for k in range(K):
            for j, c in enumerate(cols):
                if c == "noise":
                    M[k, j] = np.mean([r["noise_ctrl"][str(k)] for r in R[n]])
                else:
                    M[k, j] = np.mean([r["swap"][f"{c}|{k}"] for r in R[n]])
        ax.imshow(M, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        for k in range(K):
            for j in range(len(cols)):
                ax.text(j, k, f"{M[k, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if M[k, j] > 0.6 else INK)
        ax.set_yticks(range(K), [f"swap thought {k + 1}" for k in range(K)], fontsize=8.5)
        ax.set_xticks(range(len(cols)), labels, fontsize=7, rotation=0)
        ax.set_title(SHORT[n].replace("\n", " "), fontsize=9)
        ax.axvline(1.5, color="white", lw=3)
    fig.suptitle("Interchange interventions at committed thoughts.  IIA columns: answer follows the twin "
                 "(high = thought is used).  Control columns: answer stays (high = no damage)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "03_swaps.png", dpi=170)
    plt.close(fig)


def fig_clock(R):
    fig, axes = plt.subplots(2, len(NAMES), figsize=(15, 5.4), sharey=True)
    for c, n in enumerate(NAMES):
        K = 1 if n == "M1_one_state" else 2
        T = 6
        for k in range(2):
            ax = axes[k, c]
            if k >= K:
                ax.axis("off")
                continue
            for tw, col, lab in (("flip_A", BLUE, "IIA, A moved"), ("flip_B", ORANGE, "IIA, B moved"),
                                 ("stay_B", GRAY, "Stay control")):
                ys = np.array([[r["clock"][f"{tw}|{k}|{i}"] for i in range(T + 1)] for r in R[n]])
                mu, se = ys.mean(0), ys.std(0, ddof=1) / np.sqrt(len(ys))
                xs = np.arange(T + 1)
                ax.plot(xs, mu, color=col, marker="o", ms=3, label=lab)
                ax.fill_between(xs, mu - se, mu + se, color=col, alpha=0.2)
            ax.set_xticks(range(T + 1), [f"{T - i}" for i in range(T + 1)], fontsize=8)
            ax.set_ylim(-0.03, 1.03)
            if c == 0:
                ax.set_ylabel(f"thought {k + 1}\nrate")
            if k == 0:
                ax.set_title(SHORT[n].replace("\n", " "), fontsize=9)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.supxlabel("noise level t at which the twin's latent is swapped in  (6 = pure noise, 0 = committed thought)",
                  fontsize=9.5)
    fig.suptitle("Second clock: swap the twin's partially denoised latent at step t, then let the model "
                 "keep denoising on the ORIGINAL input.  Where IIA rises = when the thought commits.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "04_clock.png", dpi=170)
    plt.close(fig)


def fig_probe_vs_iia(R):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    for n, mk in zip(NAMES, "osDv^"):
        K = 1 if n == "M1_one_state" else 2
        for k in range(K):
            for tgt, tw, col in (("x_A", "flip_A", BLUE), ("x_B", "flip_B", ORANGE)):
                p = np.mean([r["probes"][f"{tgt}|{k}|6"] for r in R[n]])
                i = np.mean([r["swap"][f"{tw}|{k}"] for r in R[n]])
                ax.scatter(max(p, -0.05), i, marker=mk, color=col, s=55, edgecolor=INK, lw=0.5)
                ax.annotate(f"{n[:2]}·t{k + 1}", (max(p, -0.05), i), fontsize=7, xytext=(4, 3),
                            textcoords="offset points")
    ax.axvline(0.5, color=GRAY, ls=":")
    ax.axhline(0.5, color=GRAY, ls=":")
    ax.set_xlabel("probe R²: can a linear probe READ the variable from the thought?")
    ax.set_ylabel("IIA: does the answer FOLLOW the thought?")
    ax.text(0.98, 0.03, "readable but\nnot used", transform=ax.transAxes, ha="right", fontsize=9, color=ORANGE)
    ax.text(0.98, 0.93, "carrier", transform=ax.transAxes, ha="right", fontsize=9, color=GREEN)
    ax.set_title("Readable ≠ used  (blue = x_A, orange = x_B)", loc="left", fontsize=10.5)
    ax.set_xlim(-0.08, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax = axes[1]
    T = 6
    for n, col in zip(NAMES, [GRAY, "#7a5195", GREEN, ORANGE, BLUE]):
        K = 1 if n == "M1_one_state" else 2
        ys = np.array([[r["probes"][f"y|{K - 1}|{i}"] for i in range(T + 1)] for r in R[n]]).mean(0)
        ax.plot(range(T + 1), ys, marker="o", ms=3, color=col, label=SHORT[n].replace("\n", " "))
    ax.set_xticks(range(T + 1), [f"{T - i}" for i in range(T + 1)])
    ax.set_xlabel("noise level t of the last thought")
    ax.set_ylabel("linear probe accuracy for the answer")
    ax.set_title("When does the answer become readable inside the last thought?", loc="left", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "05_probe_vs_iia.png", dpi=170)
    plt.close(fig)


def draw_scene(ax, scene, question, title, hi=None):
    present = scene[:, -1] > 0
    ca = int(question[: len(COLORS)].argmax())
    cb = int(question[len(COLORS):].argmax())
    for i in range(scene.shape[0]):
        if not present[i]:
            continue
        c = int(scene[i, : len(COLORS)].argmax())
        x, y = float(scene[i, X]), float(scene[i, X + 1])
        big = c in (ca, cb)
        ax.scatter(x, -y, s=160 if big else 60, color=COLORS[c] if COLORS[c] != "gray" else "#888",
                   edgecolor=INK if big else "none", lw=1.5, zorder=3)
        if big:
            ax.text(x, -y + 0.09, "A" if c == ca else "B", ha="center", fontsize=9, weight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


@torch.no_grad()
def fig_snapshot(m, name, val, tw, idx, device):
    K, T = m.cfg.K, m.cfg.T
    one = {k: v[idx : idx + 1] for k, v in val.items()}
    twn = {k: v[idx : idx + 1] for k, v in tw["flip_B"].items()}
    base, noise = run(m, one, 21)
    twin, _ = run(m, twn, 21)
    a, b = slots(one["scene"], one["question"])
    present = (one["scene"][0, :, -1] > 0).cpu().numpy()
    obj_colors = [COLORS[int(one["scene"][0, i, : len(COLORS)].argmax())] for i in range(len(present))]
    fig = plt.figure(figsize=(15, 2.2 + 2.4 * K))
    gs = fig.add_gridspec(2 * K + 1, T + 2, height_ratios=[1.3] + [1, 0.7] * K)
    ax = fig.add_subplot(gs[0, 0])
    draw_scene(ax, one["scene"][0].cpu(), one["question"][0].cpu(),
               f"original: A left of B? truth={'yes' if int(one['answer']) else 'no'}")
    ax = fig.add_subplot(gs[0, 1])
    draw_scene(ax, twn["scene"][0].cpu(), twn["question"][0].cpu(),
               f"twin (B moved): truth={'yes' if int(twn['answer']) else 'no'}")
    pb = base["logits"].softmax(-1)[0, 1].item()
    pt = twin["logits"].softmax(-1)[0, 1].item()
    lines = [f"P(yes) original = {pb:.2f}", f"P(yes) twin = {pt:.2f}"]
    for k in range(K):
        S = base["states"].clone()
        S[:, k] = twin["states"][:, k]
        pp = m.decode(S, one["question"], m.encode(one["scene"], one["question"])).softmax(-1)[0, 1].item()
        lines.append(f"swap thought {k + 1} from twin → P(yes) = {pp:.2f}")
    ax = fig.add_subplot(gs[0, 2:])
    ax.axis("off")
    ax.text(0, 0.9, "\n".join(lines), va="top", fontsize=10.5, family="Liberation Sans")
    for k in range(K):
        for i in range(T + 1):
            ax = fig.add_subplot(gs[1 + 2 * k, i])
            z = base["traj"][0, k, i].cpu().numpy().reshape(4, -1)
            ax.imshow(z, cmap="RdBu_r", vmin=-2.5, vmax=2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            S = base["states"].clone()
            S[:, k] = base["traj"][:, k, i]
            pp = m.decode(S, one["question"], m.encode(one["scene"], one["question"])).softmax(-1)[0, 1].item()
            ax.set_title(f"t={T - i}  P(yes)={pp:.2f}", fontsize=7.5)
            if i == 0:
                ax.set_ylabel(f"thought {k + 1}", fontsize=9)
            if i < T:
                ax = fig.add_subplot(gs[2 + 2 * k, i + 1]) if False else fig.add_subplot(gs[2 + 2 * k, i])
                w = base["reads"][0, k, i].cpu().numpy()
                cols = [("#888" if c == "gray" else c) for c in obj_colors]
                xs = np.where(present)[0]
                ax.bar(range(len(xs)), w[xs], color=[cols[j] for j in xs],
                       edgecolor=[INK if j in (int(a), int(b)) else "none" for j in xs], lw=1.2)
                ax.set_ylim(0, 1)
                ax.set_xticks(range(len(xs)), ["A" if j == int(a) else "B" if j == int(b) else "" for j in xs],
                              fontsize=7)
                ax.set_yticks([])
                ax.set_title(f"read during step {T - i}→{T - i - 1}", fontsize=7)
        ax = fig.add_subplot(gs[1 + 2 * k, T + 1])
        ax.axis("off")
        ax.text(0, 0.5, f"thought {k + 1}\ncommitted\n(z₀)", fontsize=9, va="center")
    fig.suptitle(f"{SHORT[name].replace(chr(10), ' ')} — how the thoughts form (heatmap = 32-d latent "
                 f"as 4×8; bars = attention over objects; P(yes) = answer if we stopped here)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / f"06_snapshot_{name}.png", dpi=150)
    plt.close(fig)


def fig_pca(keeps, val):
    a, b = slots(val["scene"], val["question"])
    rows = torch.arange(len(a), device=a.device)
    xa = val["scene"][rows, a, X].cpu().numpy()
    xb = val["scene"][rows, b, X].cpu().numpy()
    fig, axes = plt.subplots(2, len(NAMES), figsize=(15, 6))
    sel = np.arange(250)
    for c, n in enumerate(NAMES):
        tr = keeps[n]["traj"].numpy()
        for k in range(2):
            ax = axes[k, c]
            if k >= tr.shape[1]:
                ax.axis("off")
                continue
            P = tr[sel, k]
            flat = P.reshape(-1, P.shape[-1])
            mu = flat.mean(0)
            _, _, V = np.linalg.svd(flat - mu, full_matrices=False)
            Y = (P - mu) @ V[:2].T
            col = xa if k == 0 else xb
            for j in range(len(sel)):
                ax.plot(Y[j, :, 0], Y[j, :, 1], color=plt.cm.viridis(col[sel[j]]), lw=0.4, alpha=0.5)
            sc = ax.scatter(Y[:, -1, 0], Y[:, -1, 1], c=col[sel], cmap="viridis", s=8, vmin=0, vmax=1, zorder=3)
            ax.scatter(Y[:, 0, 0], Y[:, 0, 1], color=GRAY, s=3, alpha=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_title(SHORT[n].replace("\n", " "), fontsize=9)
            if c == 0:
                ax.set_ylabel(f"thought {k + 1}\ncolor = x of {'A' if k == 0 else 'B'}")
    fig.colorbar(sc, ax=axes, shrink=0.6, label="object x-position (0 = left, 1 = right)")
    fig.suptitle("Thought formation in latent space: each line = one example, gray dots = pure noise (t=6), "
                 "colored dots = committed thought (t=0), PCA of the trajectory", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(FIG / "07_pca_trajectories.png", dpi=160)
    plt.close(fig)


def main():
    device = "cuda"
    FIG.mkdir(parents=True, exist_ok=True)
    val = dev(load("val", 4000), device)
    tr_all = load("train", 60000)
    probe_tr = dev({k: v[:8000] for k, v in tr_all.items()}, device)
    tw = {n: dev(v, device) for n, v in twins({k: v.cpu() for k, v in val.items()}, seed=0).items()}
    ceil = shortcut_ceiling({k: v.cpu() for k, v in val.items()})
    R, keeps, models = {}, {}, {}
    for n in NAMES:
        R[n] = []
        for s in (0, 1, 2):
            p = RUNS / f"{n}_s{s}" / "model.pt"
            if not p.exists():
                continue
            m = load_model(p, device)
            r, keep = analyze_model(m, val, tw, probe_tr)
            r["seed"] = s
            R[n].append(r)
            if s == 0:
                keeps[n], models[n] = keep, m
            print(n, s, f"acc={r['acc_mean']:.3f}", flush=True)
    (RUNS / "results.json").write_text(json.dumps({"ceiling": ceil, "results": R}, indent=1))
    fig_accuracy(R, ceil)
    fig_reads(R)
    fig_swaps(R)
    fig_clock(R)
    fig_probe_vs_iia(R)
    fig_pca(keeps, val)
    with torch.no_grad():
        ok = tw["flip_B"]["valid"].clone()
        for n, m in models.items():
            o, _ = run(m, val, 21)
            ok &= o["logits"].argmax(-1) == val["answer"]
    idx = int(torch.nonzero(ok)[3])
    for n, m in models.items():
        fig_snapshot(m, n, val, tw, idx, device)
    print("done", idx)


if __name__ == "__main__":
    main()
