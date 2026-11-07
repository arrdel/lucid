"""Summarize and plot LUCID 3-Hop Relational Chain and CoGenT OOD Generalization suites."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_COGENT = ROOT / "runs" / "cogent_gen"
RUNS_3HOP = ROOT / "runs" / "lucid_3hop"
FIG_DIR = ROOT / "figures" / "interp_exp"

BLUE, ORANGE, GREEN, PURPLE, RED, GRAY, INK = (
    "#2B5C9A",
    "#D96B27",
    "#2E8540",
    "#6B4C9A",
    "#C0392B",
    "#9AA0A6",
    "#222222",
)
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _mean_se(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr)))


def _paired_seed_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    n = min(len(vals_a), len(vals_b))
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = np.asarray(vals_a[:n], dtype=float) - np.asarray(vals_b[:n], dtype=float)
    if n == 1:
        d = float(diffs[0])
        return {"delta": d, "ci95_low": d, "ci95_high": d}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(diffs.mean()), "ci95_low": float(lo), "ci95_high": float(hi)}


def summarize_cogent() -> dict[str, dict]:
    methods = ["k1", "k2_answer", "k2_terminal", "k2_broadcast", "k2_both", "k2"]
    summary: dict[str, dict] = {}
    for m in methods:
        rows = []
        for s in range(5):
            p = RUNS_COGENT / f"s{s}_{m}" / "result.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
        if not rows:
            continue
        iid_mu, iid_se = _mean_se([r["acc_iid"] for r in rows])
        ood_mu, ood_se = _mean_se([r["acc_ood"] for r in rows])
        gap_mu, gap_se = _mean_se([r["gen_gap"] for r in rows])
        cost_mu, cost_se = _mean_se([r["cost_ood"] for r in rows])
        iia0_a = _mean_se([r["causal_ood"]["iia_state0_flip_A"] for r in rows])[0]
        iia0_b = _mean_se([r["causal_ood"]["iia_state0_flip_B"] for r in rows])[0]
        iia1_a = (
            _mean_se([r["causal_ood"].get("iia_state1_flip_A", 0.0) for r in rows])[0]
            if rows[0]["k_max"] > 1
            else 0.0
        )
        iia1_b = (
            _mean_se([r["causal_ood"].get("iia_state1_flip_B", 0.0) for r in rows])[0]
            if rows[0]["k_max"] > 1
            else 0.0
        )
        iid_sc_mu, iid_sc_se = _mean_se([r["iid_shortcut_ceiling"] for r in rows])
        ood_sc_mu, ood_sc_se = _mean_se([r["ood_shortcut_ceiling"] for r in rows])
        best_sc_mu, _ = _mean_se([r.get("best_sign_ood_shortcut", r["iid_shortcut_ceiling"]) for r in rows])
        maj_iid_mu, _ = _mean_se([r.get("majority_iid", 0.509) for r in rows])
        maj_ood_mu, _ = _mean_se([r.get("majority_ood", 0.509) for r in rows])
        summary[m] = {
            "method": m,
            "k_max": rows[0]["k_max"],
            "n_seeds": len(rows),
            "compute_matching": {
                "pretrain_steps": rows[0].get("pretrain_steps", 400),
                "rl_steps": rows[0].get("steps", 1000),
                "cost_formula": "sum_{k=1}^K (1 + T_k) forward transitions",
            },
            "acc_iid_mean": iid_mu,
            "acc_iid_se": iid_se,
            "accs_iid": [r["acc_iid"] for r in rows],
            "acc_ood_mean": ood_mu,
            "acc_ood_se": ood_se,
            "accs_ood": [r["acc_ood"] for r in rows],
            "gen_gap_mean": gap_mu,
            "gen_gap_se": gap_se,
            "cost_mean": cost_mu,
            "cost_se": cost_se,
            "costs_ood": [r["cost_ood"] for r in rows],
            "majority_iid_mean": maj_iid_mu,
            "majority_ood_mean": maj_ood_mu,
            "iid_shortcut_ceiling": iid_sc_mu,
            "iid_shortcut_ceiling_se": iid_sc_se,
            "ood_shortcut_ceiling": ood_sc_mu,
            "ood_shortcut_ceiling_se": ood_sc_se,
            "iid_fixed_sign_ood_shortcut": ood_sc_mu,
            "best_sign_ood_shortcut": best_sc_mu,
            "iia0_flip_A": iia0_a,
            "iia0_flip_B": iia0_b,
            "iia1_flip_A": iia1_a,
            "iia1_flip_B": iia1_b,
            "seeds": rows,
        }
    if "k2" in summary:
        for m in summary:
            if m != "k2":
                summary[m]["paired_ood_vs_k2"] = _paired_seed_ci(
                    summary["k2"]["accs_ood"], summary[m]["accs_ood"]
                )
    (RUNS_COGENT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarize_3hop() -> dict[str, dict]:
    methods = [
        "k1_state_measured",
        "k2_state_measured",
        "k3_answer_only",
        "k3_terminal",
        "k3_broadcast",
        "k3_both_stops",
        "k3_state_measured",
    ]
    summary: dict[str, dict] = {}
    for m in methods:
        rows = []
        for s in range(5):
            p = RUNS_3HOP / f"s{s}_{m}" / "result.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
        if not rows:
            continue
        acc_mu, acc_se = _mean_se([r["accuracy"] for r in rows])
        cost_mu, cost_se = _mean_se([r["mean_cost"] for r in rows])
        k_max = rows[0]["config"]["k_max"]
        c_keys = [
            f"iia_state{k}_{tw}"
            for k in range(k_max)
            for tw in ("flip_anchor", "flip_neighbor", "flip_shape")
        ]
        c_means = {
            ck: _mean_se([r["causal"][ck] for r in rows if ck in r["causal"]])[0]
            for ck in c_keys
        }
        reads = {}
        for k in range(k_max):
            reads[f"read_A_state{k}"] = _mean_se([r["causal"][f"read_A_state{k}"] for r in rows])[0]
            reads[f"read_B_state{k}"] = _mean_se([r["causal"][f"read_B_state{k}"] for r in rows])[0]
        probe_trace = {}
        for pk, vals in rows[0]["causal"]["probe_trace"].items():
            if vals:
                probe_trace[pk] = [
                    _mean_se([r["causal"]["probe_trace"][pk][i] for r in rows])[0]
                    for i in range(len(vals))
                ]
        summary[m] = {
            "method": m,
            "k_max": k_max,
            "n_seeds": len(rows),
            "compute_matching": {
                "pretrain_steps": rows[0]["config"].get("pretrain_steps", 400),
                "rl_steps": rows[0]["config"].get("steps", 1000),
                "cost_formula": "sum_{k=1}^K (1 + T_k) forward transitions",
            },
            "accuracy_mean": acc_mu,
            "accuracy_se": acc_se,
            "accuracies": [r["accuracy"] for r in rows],
            "cost_mean": cost_mu,
            "cost_se": cost_se,
            "costs": [r["mean_cost"] for r in rows],
            "reads": reads,
            "causal_iia": c_means,
            "probe_trace": probe_trace,
            "sample_interpretation": rows[0]["causal"]["sample_interpretation"],
            "seeds": rows,
        }
    if "k3_state_measured" in summary:
        for m in summary:
            if m != "k3_state_measured":
                summary[m]["paired_vs_k3_state_measured"] = _paired_seed_ci(
                    summary["k3_state_measured"]["accuracies"], summary[m]["accuracies"]
                )
    (RUNS_3HOP / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot_lucid_figure(cogent: dict[str, dict], hop3: dict[str, dict]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))

    # Panel A: CoGenT IID vs OOD Generalization
    ax = axes[0]
    c_order = ["k1", "k2_answer", "k2_terminal", "k2_broadcast", "k2_both", "k2"]
    c_labels = {
        "k1": "K=1\nLUCID",
        "k2_answer": "K=2\nAnswer-Only",
        "k2_terminal": "K=2\nTerm. Critic",
        "k2_broadcast": "K=2\nLaDi-RL\n(broadcast)",
        "k2_both": "K=2\nLUCID\n(both stops)",
        "k2": "K=2\nLUCID\n(state TD)",
    }
    present_c = [m for m in c_order if m in cogent]
    x = np.arange(len(present_c))
    w = 0.36
    iid_vals = [cogent[m]["acc_iid_mean"] for m in present_c]
    iid_ses = [cogent[m]["acc_iid_se"] for m in present_c]
    ood_vals = [cogent[m]["acc_ood_mean"] for m in present_c]
    ood_ses = [cogent[m]["acc_ood_se"] for m in present_c]

    ax.bar(x - w / 2, iid_vals, width=w, yerr=iid_ses, color=BLUE, alpha=0.85, capsize=3, label="IID Val (Cond. A)")
    ax.bar(x + w / 2, ood_vals, width=w, yerr=ood_ses, color=GREEN, alpha=0.9, capsize=3, label="OOD Val (Cond. B)")
    for i, m in enumerate(present_c):
        pts_iid = cogent[m].get("accs_iid", [r["acc_iid"] for r in cogent[m]["seeds"]])
        pts_ood = cogent[m].get("accs_ood", [r["acc_ood"] for r in cogent[m]["seeds"]])
        ax.scatter([i - w / 2] * len(pts_iid), pts_iid, color=INK, s=11, zorder=4)
        ax.scatter([i + w / 2] * len(pts_ood), pts_ood, color=INK, s=11, zorder=4)
    for i, (vi, vo) in enumerate(zip(iid_vals, ood_vals)):
        ax.text(i - w / 2, vi + 0.025, f"{vi:.2f}", ha="center", fontsize=7.5, color=BLUE)
        ax.text(i + w / 2, vo + 0.025, f"{vo:.2f}", ha="center", fontsize=7.5, color=GREEN, weight="bold")
    if present_c:
        sc_iid = float(np.mean([cogent[m]["iid_shortcut_ceiling"] for m in present_c]))
        sc_ood = float(np.mean([cogent[m]["ood_shortcut_ceiling"] for m in present_c]))
        ax.axhline(sc_iid, color=ORANGE, ls="--", lw=1.1, label=f"1-obj IID shortcut ({sc_iid:.2f})")
        ax.axhline(sc_ood, color=RED, ls=":", lw=1.1, label=f"1-obj OOD transfer ({sc_ood:.2f})")
    ax.set_xticks(
        x,
        [f"{c_labels[m]}\n(n={cogent[m]['n_seeds']})" for m in present_c],
        fontsize=7.8,
    )
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Validation Accuracy (mean ± SE)")
    ax.set_title("(a) CoGenT Systematic Generalization (IID vs. OOD)", loc="left", fontsize=10.5, weight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)

    # Panel B: 3-Hop Relational Chain (K=1 vs K=2 vs K=3 & Credit Rules)
    ax = axes[1]
    h_order = [
        "k1_state_measured",
        "k2_state_measured",
        "k3_answer_only",
        "k3_terminal",
        "k3_broadcast",
        "k3_both_stops",
        "k3_state_measured",
    ]
    h_labels = {
        "k1_state_measured": "K=1\nLUCID",
        "k2_state_measured": "K=2\nLUCID",
        "k3_answer_only": "K=3\nAns-Only",
        "k3_terminal": "K=3\nTerm.",
        "k3_broadcast": "K=3\nLaDi-RL",
        "k3_both_stops": "K=3\nLUCID\n(stops)",
        "k3_state_measured": "K=3\nLUCID\n(state TD)",
    }
    present_h = [m for m in h_order if m in hop3]
    xh = np.arange(len(present_h))
    h_vals = [hop3[m]["accuracy_mean"] for m in present_h]
    h_ses = [hop3[m]["accuracy_se"] for m in present_h]
    h_cols = [
        GREEN if m in ("k3_state_measured", "k3_both_stops") else (BLUE if "state_measured" in m else GRAY)
        for m in present_h
    ]
    ax.bar(xh, h_vals, yerr=h_ses, color=h_cols, width=0.58, capsize=3)
    for i, (m, v) in enumerate(zip(present_h, h_vals)):
        pts_h = hop3[m].get("accuracies", [r["accuracy"] for r in hop3[m]["seeds"]])
        ax.scatter([i] * len(pts_h), pts_h, color=INK, s=11, zorder=4)
        c_str = f"{v:.3f}\n(C={hop3[m]['cost_mean']:.1f})"
        ax.text(i, v + 0.025, c_str, ha="center", fontsize=7.5)
    ax.axhline(1.0 / 3.0, color=ORANGE, ls=":", lw=1.1, label="3-shape chance (0.333)")
    ax.set_xticks(
        xh,
        [f"{h_labels[m]}\n(n={hop3[m]['n_seeds']})" for m in present_h],
        fontsize=7.8,
    )
    ax.set_ylim(0.20, 1.05)
    ax.set_ylabel("3-Hop Shape Accuracy (mean ± SE)")
    ax.set_title("(b) 3-Hop Relational Chain (K=3 Headroom & Credit)", loc="left", fontsize=10.5, weight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    # Panel C: Inner-Clock Semantic Probe Emergence (D_1, D_2, D_3 across t=T..0)
    ax = axes[2]
    if "k3_state_measured" in hop3:
        pt = hop3["k3_state_measured"]["probe_trace"]
        steps_x = np.arange(len(pt["probe_color_a"]))
        t_labels = [f"t={len(steps_x) - 1 - i}" for i in steps_x]
        ax.plot(steps_x, pt["probe_color_a"], marker="o", lw=2, color=BLUE, label="State 1 z^(1): Anchor Color A")
        if "probe_rel" in pt:
            ax.plot(steps_x, pt["probe_rel"], marker="s", lw=2, color=ORANGE, label="State 2 z^(2): Spatial Relation")
        if "probe_shape_b" in pt:
            ax.plot(steps_x, pt["probe_shape_b"], marker="^", lw=2, color=GREEN, label="State 3 z^(3): Target Shape B")
        if "k3_broadcast" in hop3 and "probe_shape_b" in hop3["k3_broadcast"]["probe_trace"]:
            ax.plot(
                steps_x,
                hop3["k3_broadcast"]["probe_trace"]["probe_shape_b"],
                marker="^",
                lw=1.6,
                ls="--",
                color=GRAY,
                label="LaDi-RL (broadcast): Shape B",
            )
        ax.set_xticks(steps_x, t_labels)
        ax.set_ylim(0.05, 1.06)
        ax.set_xlabel("Inner Denoising Step t (t=4 noise -> t=0 committed)")
        ax.set_ylabel("Probe Decode Accuracy")
        ax.set_title("(c) Human-Readable Probe Emergence Across Denoising", loc="left", fontsize=10.5, weight="bold")
        ax.legend(fontsize=7.8, frameon=False, loc="lower right")

    fig.tight_layout()
    out_fig = FIG_DIR / "10_lucid_3hop_and_cogent.png"
    fig.savefig(out_fig, dpi=170)
    plt.close(fig)
    return out_fig


def main() -> None:
    cogent = summarize_cogent()
    hop3 = summarize_3hop()
    fig_path = plot_lucid_figure(cogent, hop3)
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
