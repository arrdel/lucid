# Causal Latent Diffusion Reasoning — LUCID

**LUCID** (*Latent Understanding through Causal Interventions in Diffusion*) is a framework for studying the causal role, credit assignment, and adaptive computation of continuous latent diffusion reasoners across two explicit time scales:
1. **Outer reasoning clock ($k = 1, \dots, K$):** committed latent thoughts $z^{(1)}, \dots, z^{(K)}$.
2. **Inner denoising clock ($t = T, \dots, 0$):** iterative reverse-diffusion refinement steps $z^{(k)}_T \to \dots \to z^{(k)}_0$ within each thought.

LUCID combines **verifier-guided state-level temporal-difference credit assignment** ($A_k$), **dual learned stopping heads** (`reason`-stop across $k$ and `denoise`-stop across $t$), and **two-clock counterfactual twin interventions** ($\mathrm{IIA}_k$ and $\mathrm{IIA}_{k,t}$).

---

## Repository Structure

```text
├── lucid/                   # Primary LUCID Python package namespace (`import lucid`)
├── cdr/                     # Core model, rollout, credit, optimization, and causal modules
│   ├── model.py             # LUCIDModel / CDRModel (Gaussian denoising policy + stop heads)
│   ├── rollout.py           # Two-clock trajectory sampler, transition log-densities, KL
│   ├── credit.py            # State-measured TD, broadcast (LaDi-RL), terminal critic, inner-step TD
│   ├── optimize.py          # Per-state measurements, advantages, clipped PPO + reference KL
│   ├── causal.py            # Counterfactual twin swaps (IIA_k), controls, and clock curves (IIA_{k,t})
│   ├── train.py             # Supervised warm-start + RL policy optimization
│   ├── clevr_train.py       # CLEVR / two-hop binding trainer and evaluator
│   └── interp/              # Controlled M1–M5 diagnostic suite & trajectory visualizations
├── configs/                 # Experiment JSON configurations
├── scripts/                 # Multi-GPU launch scripts and publication figure generators
├── figures/                 # Architecture diagrams, slides, and experimental plots
├── runs/                    # JSON experiment summaries and metrics
└── tests/                   # Unit test suite (rollout, credit, rewards, binding, causal twins)
```

---

## Setup

Use the `cdr-gpu` conda environment (`torch 2.5.1+cu121`) on the 8× RTX A6000 / 4× RTX 4090 nodes:

```bash
export PATH="${CONDA_PREFIX:-$HOME/miniconda3/envs/cdr-gpu}/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pip install -e ".[plot]"
```

Both `lucid` and `cdr` package imports and CLI entry points are supported:

```bash
python -m lucid smoke
python -m lucid train --config configs/spatial_toy.json
python -m lucid compare --config configs/spatial_toy.json
```

---

## Key Experimental Results

### 1. Diagnostic M1–M5 Suite (`cdr/interp/`, `runs/interp/results.json`)

On two-object CLEVR spatial binding (*"Is the A-colored object left of the B-colored object?"*, 3 seeds each, $n_{\text{val}} = 4000$, single-object shortcut ceiling $= 0.791$):

| Variant | Val Acc ± SE | Thought 1 $\mathrm{IIA}$ (`flip_A` / `flip_B`) | Thought 2 $\mathrm{IIA}$ (`flip_A` / `flip_B`) | Controls (`Stay` / `Off` / `Noise`) |
|---|---|---|---|---|
| **M1** (`one_state`, $K=1$) | $0.704 \pm 0.053$ | $1.00 / 1.00$ | — | $1.00 / 1.00 / 0.93$ |
| **M2** (`answer_only`, $K=2$) | $0.685 \pm 0.042$ | $0.74 / 0.75$ | $0.43 / 0.43$ | $1.00 / 0.99 / 0.97$ |
| **M3** (`step_supervised`, $K=2$) | **$0.999 \pm 0.000$** | **$0.82 / 0.00$** | **$0.18 / 1.00$** | **$1.00 / 1.00 / 0.98$** |
| **M4** (`bypass`, $K=2$) | **$0.999 \pm 0.000$** | **$0.00 / 0.33$** | **$0.00 / 0.00$** | $1.00 / 1.00 / 0.99$ |
| **M5** (`soft_read`, $K=2$) | $0.820 \pm 0.113$ | $0.58 / 0.53$ | $0.64 / 0.67$ | $0.99 / 0.99 / 0.98$ |

### 2. Multi-Seed RL Credit & Stopping Sweep (`runs/bind_seeds/summary.json`, 33 Runs)

Across 3 seeds ($n_{\text{val}} = 1000$, 400 warm-start + 1200 PPO steps):

| Method | $K$ | Val Acc ± SE | Mean Cost ± SE | `read_A` ($s_0$) / `read_B` ($s_1$) | $\mathrm{IIA}_{s_0}$ (`flip_A` / `flip_B`) | $\mathrm{IIA}_{s_1}$ (`flip_A` / `flip_B`) |
|---|---:|---|---|---|---:|---:|
| `direct` (`BindProbe`) | 1 | $0.512 \pm 0.008$ | $1.00 \pm 0.00$ | — | — | — |
| `k2_sft` (Warm-start only) | 2 | $0.587 \pm 0.020$ | $8.00 \pm 0.00$ | $1.00 / 0.06$ | $1.00 / 0.15$ | $0.00 / 0.82$ |
| `k1` (`state_measured`) | 1 | $0.747 \pm 0.005$ | $4.00 \pm 0.00$ | $1.00$ / — | $1.00 / 0.25$ | — |
| `k2_answer` (`answer_only` TD) | 2 | $0.738 \pm 0.008$ | $8.00 \pm 0.00$ | $1.00 / 0.00$ | $0.72 / 0.25$ | $0.73 / 0.25$ |
| `k2_terminal` (`terminal_critic`) | 2 | $0.743 \pm 0.000$ | $8.00 \pm 0.00$ | $1.00 / 0.00$ | $0.74 / 0.24$ | $0.74 / 0.24$ |
| `k2_broadcast` (LaDi-RL `broadcast`) | 2 | $0.751 \pm 0.002$ | $8.00 \pm 0.00$ | $1.00 / 0.00$ | $0.77 / 0.25$ | $0.71 / 0.25$ |
| **`k2_inner` (`inner_step` TD)** | 2 | **$0.901 \pm 0.007$** | $8.00 \pm 0.00$ | **$1.00 / 1.00$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_both` (LUCID `both_stops`)** | 2 | **$0.915 \pm 0.009$** | **$7.08 \pm 0.16$** | **$1.00 / 1.00$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_reason` (LUCID `reason_stop`)** | 2 | **$0.925 \pm 0.005$** | **$7.47 \pm 0.00$** | **$1.00 / 1.00$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2` (LUCID `state_measured`)** | 2 | **$0.946 \pm 0.005$** | $8.00 \pm 0.00$ | **$1.00 / 1.00$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_denoise` (LUCID `denoise_stop`)** | 2 | **$0.948 \pm 0.007$** | **$7.71 \pm 0.09$** | **$1.00 / 1.00$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
