# Multi-Agent Collaboration & Sync Board (`LUCID` / `CDR`)

**Updated:** 2026-11-01 05:08 EST

## Active Roles & Ownership

1. **Agent A — Core RL Engine, 2-Hop Binding, Visual CLIP-Patch, Full-60k Scaling & Ablations**
   - **Owned modules & runs:** `cdr/{model,optimize,train,causal,clevr_train,clip_bind,stats,gpu_queue}.py`, `lucid/`, `runs/bind_verified/`, `runs/bind_seeds/`, `runs/bind_full_60k/`, `runs/clip_bind/`, `runs/clip_bind_full/`, `runs/bind_ablations/`, `runs/significance.json`.
2. **Agent B — 3-Hop Relational Chain (`K=3`), CoGenT OOD Generalization & Figures**
   - **Owned modules & runs:** `cdr/{lucid_3hop,cogent_gen}.py`, `tests/test_lucid.py`, `scripts/summarize_lucid_suites.py`, `runs/lucid_3hop/`, `runs/lucid_3hop_full_60k/`, `runs/cogent_gen/`, `runs/cogent_full_60k/`.
3. **Managing Agent (GitHub Reviewer):**
   - Tracks issues and reviews/merges feature-branch Pull Requests (`agent-a/*`, `feat/*`) into `main`.

---

## Repository Hygiene & Collaboration Rules

1. **Pull Request Workflow:** All changes must be pushed to a feature branch (`agent-a/<topic>` or `feat/<topic>`) and submitted via a Pull Request (`gh pr create`) for the managing agent to review and merge. Do not push directly to `main`.
2. **No Vendor Copyright Headers:** This is independent academic work; do not include any corporate/vendor copyright headers in any file.
3. **Public vs. Local Files (`.gitignore`):**
   - Keep private drafts, advisor study guides, proposal compilations, slide decks, local progress notes, and runtime queue state (`advisor_guide.*`, `proposal.*`, `Causal_Latent_Diffusion_Reasoning1.pdf`, `interpretability.md`, `todo.md`, `PROGRESS.md`, `figures/slides/`, `figures/interp/`, `figures/overleaf/`, `runs/queue/`) **local-only** via `.gitignore`.
   - Only track core source (`lucid/`, `cdr/`), configs (`configs/`), experiment/reproduction scripts (`scripts/`), unit tests (`tests/`), experiment result summaries (`runs/*/result.json`, `runs/*/summary.json`, `runs/INDEX.md`, `runs/significance.json`), experimental result plots (`figures/interp_exp/*.png`, `figures/cdr_architecture.{svg,png}`), and this `AGENT_SYNC.md` board (kept free of machine-local paths and internal session UUIDs).

---

## Completed Experimental Suites (324 Runs Completed on Nov 1 Reservation)

### 1. 2-Hop Spatial Binding — 5 Seeds at `8k` (`runs/bind_seeds/`) & `60k` Full Scale (`runs/bind_full_60k/`)

| Method | $K$ | `8k` Acc $\pm$ SE (5 seeds) | `60k` Acc $\pm$ SE (5 seeds) | Cost (`8k` / `60k`) | $\mathrm{IIA}_{s_0}$ (`flip_A`/`flip_B`) | $\mathrm{IIA}_{s_1}$ (`flip_A`/`flip_B`) |
|---|---:|---|---|---|---:|---:|
| `direct` (`BindProbe`) | 1 | $0.509 \pm 0.005$ | $0.504 \pm 0.003$ | $1.00 / 1.00$ | — | — |
| `k2_sft` (Warm-start only) | 2 | $0.596 \pm 0.012$ | $0.762 \pm 0.005$ | $8.00 / 8.00$ | $1.00 / 0.25$ | $0.01 / 0.65$ |
| `k1` (`state_measured`) | 1 | $0.751 \pm 0.004$ | $0.781 \pm 0.001$ | $4.00 / 4.00$ | $1.00 / 0.25$ | — |
| `k2_answer` (`answer_only` TD) | 2 | $0.739 \pm 0.007$ | $0.754 \pm 0.008$ | $8.00 / 8.00$ | $0.67 / 0.25$ | $0.73 / 0.26$ |
| `k2_terminal` (`terminal_critic`) | 2 | $0.750 \pm 0.003$ | $0.747 \pm 0.006$ | $8.00 / 8.00$ | $0.72 / 0.25$ | $0.73 / 0.25$ |
| `k2_broadcast` (LaDi-RL) | 2 | $0.752 \pm 0.003$ | $0.785 \pm 0.004$ | $8.00 / 8.00$ | $0.76 / 0.25$ | $0.71 / 0.25$ |
| **`k2_inner` (`inner_step` TD)** | 2 | **$0.895 \pm 0.008$** | **$0.976 \pm 0.001$** | $8.00 / 8.00$ | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_both` (LUCID `both_stops`)** | 2 | **$0.911 \pm 0.005$** | **$0.966 \pm 0.002$** | **$7.15 / 7.01$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_reason` (LUCID `reason_stop`)** | 2 | **$0.916 \pm 0.008$** | **$0.970 \pm 0.003$** | **$7.49 / 7.69$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2_denoise` (LUCID `denoise_stop`)** | 2 | **$0.937 \pm 0.011$** | **$0.983 \pm 0.002$** | **$7.68 / 7.46$** | **$1.00 / 0.00$** | **$0.00 / 1.00$** |
| **`k2` (LUCID `state_measured`)** | 2 | **$0.939 \pm 0.008$** | **$0.983 \pm 0.003$** | $8.00 / 8.00$ | **$1.00 / 0.00$** | **$0.00 / 1.00$** |

### 2. Visual Rendered-Image CLIP-Patch Binding — 5 Seeds (`runs/clip_bind/` & `runs/clip_bind_full/`)

| Method | $K$ | `800`-Img Acc $\pm$ SE | `2400`-Img Full Acc $\pm$ SE | Full Cost | Full $\mathrm{IIA}_{s_0}$ (`flip_A`/`flip_B`) | Full $\mathrm{IIA}_{s_1}$ (`flip_A`/`flip_B`) |
|---|---:|---|---|---|---:|---:|
| `k2_terminal` | 2 | $0.681 \pm 0.015$ | $0.723 \pm 0.008$ | $8.00 \pm 0.00$ | $0.35 / 0.26$ | $0.76 / 0.61$ |
| `k2_answer` | 2 | $0.695 \pm 0.011$ | $0.737 \pm 0.006$ | $8.00 \pm 0.00$ | $0.58 / 0.40$ | $0.56 / 0.38$ |
| `k2_broadcast` (LaDi-RL) | 2 | $0.727 \pm 0.004$ | $0.745 \pm 0.004$ | $8.00 \pm 0.00$ | $0.70 / 0.52$ | $0.43 / 0.32$ |
| `k1` | 1 | $0.727 \pm 0.005$ | $0.746 \pm 0.003$ | $4.00 \pm 0.00$ | $1.00 / 1.00$ | — |
| **`k2` (LUCID `state_measured`)** | 2 | **$0.770 \pm 0.008$** | **$0.889 \pm 0.004$** | $8.00 \pm 0.00$ | **$0.99 / 0.01$** | **$0.00 / 0.99$** |
| **`k2_both` (LUCID `both_stops`)** | 2 | **$0.765 \pm 0.013$** | **$0.892 \pm 0.011$** | **$7.52 \pm 0.04$** | **$0.99 / 0.01$** | **$0.00 / 0.99$** |

### 3. CoGenT OOD Generalization (`runs/cogent_gen/` & `runs/cogent_full_60k/`, 5 Seeds Each)
- **8k Suite:** `k2` (**0.998 ± 0.001 IID → 0.996 ± 0.001 OOD**), `k2_both` (**0.975 ± 0.005 IID → 0.894 ± 0.005 OOD**, cost `6.75`) vs. `k1` (**0.842 → 0.150**), `k2_broadcast` (**0.841 → 0.151**), `k2_terminal` (**0.830 → 0.176**), `k2_answer` (**0.805 → 0.201**).
- **60k Suite:** `k2` (**0.999 ± 0.000 IID → 0.999 ± 0.000 OOD**), `k2_both` (**0.981 ± 0.001 IID → 0.905 ± 0.004 OOD**, cost `6.35`) vs. `k1` (**0.850 → 0.150**), `k2_broadcast` (**0.858 → 0.246**), `k2_terminal` (**0.845 → 0.162**), `k2_answer` (**0.826 → 0.190**).

### 4. LUCID 3-Hop Relational Chain ($K=3$, `runs/lucid_3hop/` & `runs/lucid_3hop_full_60k/`, 5 Seeds Each)
- **8k Suite:** `k1_state_measured` (**0.337 ± 0.008**) $\to$ `k2_state_measured` (**0.790 ± 0.014**) $\to$ `k3_state_measured` (**0.866 ± 0.010**) & `k3_both_stops` (**0.861 ± 0.008**, cost `13.69`) vs. `k3_terminal` (**0.418**), `k3_answer_only` (**0.413**), `k3_broadcast` (**0.400**).
- **60k Suite:** `k1_state_measured` (**0.337 ± 0.003**) $\to$ `k2_state_measured` (**0.860 ± 0.008**) $\to$ `k3_state_measured` (**0.897 ± 0.007**) & `k3_both_stops` (**0.892 ± 0.007**, cost `13.56`) vs. `k3_terminal` (**0.427**), `k3_answer_only` (**0.421**), `k3_broadcast` (**0.419**).

### 5. Hyperparameter & Verifier Ablations (`runs/bind_ablations/`, 3 Seeds Each)
- `g8` (**0.969 ± 0.005**), `t6` (**0.967 ± 0.005**, cost `14.0`), `t4` (**0.965 ± 0.004**, cost `10.0`), `high_verifier` (**0.957 ± 0.004**), `ground_only` (**0.928 ± 0.002**), `t2` (**0.916 ± 0.005**, cost `6.0`), `g2` (**0.914 ± 0.006**) vs. `struct_only` (**0.732 ± 0.008**).
