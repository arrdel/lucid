# Multi-Agent Collaboration & Sync Board (`LUCID` / `CDR`)

**Updated:** 2026-10-30 01:08 EDT

## Active Roles & Ownership

1. **Agent A — Core RL Engine, 2-Hop Binding & Visual CLIP-Patch Suites**
   - **Owned modules & runs:** `cdr/{model,optimize,train,causal,clevr_train,clip_bind,stats,gpu_queue}.py`, `lucid/`, `runs/bind_verified/`, `runs/bind_seeds/`, `runs/clip_bind/`, `runs/significance.json` (GPUs 4–7).
2. **Agent B — 3-Hop Relational Chain (`K=3`), CoGenT OOD Generalization & Figures**
   - **Owned modules & runs:** `cdr/{lucid_3hop,cogent_gen}.py`, `tests/test_lucid.py`, `scripts/summarize_lucid_suites.py`, `runs/lucid_3hop/`, `runs/cogent_gen/` (GPUs 0–3).
3. **Managing Agent (GitHub Reviewer):**
   - Tracks issues and reviews/merges feature-branch Pull Requests (`agent-a/*`, `feat/*`) into `main`.

---

## Repository Hygiene & Collaboration Rules

1. **Pull Request Workflow:** All changes must be pushed to a feature branch (`agent-a/<topic>` or `feat/<topic>`) and submitted via a Pull Request (`gh pr create`) for the managing agent to review and merge. Do not push directly to `main`.
2. **No Vendor Copyright Headers:** This is independent academic work; do not include any corporate/vendor copyright headers in any file.
3. **Public vs. Local Files (`.gitignore`):**
   - Keep private drafts, advisor study guides, proposal compilations, slide decks, and runtime queue state (`advisor_guide.*`, `proposal.*`, `Causal_Latent_Diffusion_Reasoning1.pdf`, `interpretability.md`, `todo.md`, `figures/slides/`, `figures/interp/`, `figures/overleaf/`, `runs/queue/`) **local-only** via `.gitignore`.
   - Only track core source (`lucid/`, `cdr/`), configs (`configs/`), experiment/reproduction scripts (`scripts/`), unit tests (`tests/`), experiment result summaries (`runs/*/result.json`, `runs/*/summary.json`, `runs/INDEX.md`, `runs/significance.json`), experimental result plots (`figures/interp_exp/*.png`, `figures/cdr_architecture.{svg,png}`), and this `AGENT_SYNC.md` board (kept free of machine-local paths and internal session UUIDs so 3rd-party agents can coordinate cleanly).

---

## Completed Experimental Suites

### 1. Multi-Seed 2-Hop Binding RL Credit & Stopping (`runs/bind_seeds/summary.json`, 33 Runs = 11 Methods × 3 Seeds)

| Method (`runs/bind_seeds/`) | $K$ | Val Acc $\pm$ SE (3 seeds) | Mean Cost $\pm$ SE | `read_A` ($s_0$) / `read_B` ($s_1$) | $\mathrm{IIA}_{s_0}$ (`flip_A` / `flip_B`) | $\mathrm{IIA}_{s_1}$ (`flip_A` / `flip_B`) |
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
| `router_curve` on `k2` ($\tau=0.80 / 0.85 / 0.90$) | 2 | $0.822 / 0.862 / 0.911$ | $5.34 / 6.13 / 7.04$ | — | — | — |

### 2. Visual Rendered-Image CLIP-Patch Binding (`runs/clip_bind/summary.json`, 18 Runs = 6 Methods × 3 Seeds)

| Method (`runs/clip_bind/`) | $K$ | Val Acc $\pm$ SE | Mean Cost $\pm$ SE | Patch Col-Within-1 ($A_0 / B_1$) | $\mathrm{IIA}_{s_0}$ (`flip_A` / `flip_B`) | $\mathrm{IIA}_{s_1}$ (`flip_A` / `flip_B`) | Selectivity |
|---|---:|---|---|---|---:|---:|---:|
| `k2_terminal` | 2 | $0.676 \pm 0.026$ | $8.00 \pm 0.00$ | $0.81 / 0.46$ | $0.59 / 0.44$ | $0.59 / 0.45$ | $+0.007$ |
| `k2_answer` | 2 | $0.690 \pm 0.019$ | $8.00 \pm 0.00$ | $0.85 / 0.49$ | $0.85 / 0.69$ | $0.23 / 0.17$ | $+0.050$ |
| `k1` | 1 | $0.725 \pm 0.004$ | $4.00 \pm 0.00$ | $0.90$ / — | $1.00 / 1.00$ | — | — |
| `k2_broadcast` (LaDi-RL) | 2 | $0.731 \pm 0.006$ | $8.00 \pm 0.00$ | $0.91 / 0.46$ | $0.73 / 0.55$ | $0.46 / 0.30$ | $+0.011$ |
| **`k2` (LUCID `state_measured`)** | 2 | **$0.761 \pm 0.002$** | $8.00 \pm 0.00$ | **$0.82 / 0.74$** | **$0.94 / 0.03$** | **$0.04 / 0.96$** | **$+0.913$** |
| **`k2_both` (LUCID `both_stops`)** | 2 | **$0.763 \pm 0.022$** | **$7.66 \pm 0.07$** | **$0.84 / 0.73$** | **$0.96 / 0.03$** | **$0.02 / 0.97$** | **$+0.936$** |

### 3. CoGenT OOD Generalization & 3-Hop Relational Chain (`runs/cogent_gen/summary.json`, `runs/lucid_3hop/summary.json` — PR #8)
- **CoGenT OOD Generalization (13 runs across 6 methods):** `k2` (`state_measured`) achieves **0.998 ± 0.002 IID** and **0.997 ± 0.000 OOD** ($\Delta = -0.0005$), and `k2_both` achieves **0.976 ± 0.008 IID** / **0.894 ± 0.001 OOD** at cost **6.44**, whereas `k1` (**0.843 IID → 0.154 OOD**), `k2_broadcast` (**0.833 IID → 0.158 OOD**), `k2_terminal` (**0.821 IID → 0.174 OOD**), and `k2_answer` (**0.785 IID → 0.213 OOD**) collapse below chance when the single-object shortcut is inverted (split majority `0.506`, 1-object IID shortcut `0.841` → fixed-sign OOD transfer `0.151`, oracle best-sign OOD `0.858`).
- **3-Hop Relational Chain ($K=3$, 11 runs across all 7 methods, all at matched `400 + 1000` budget):**
  - Multi-hop $K$ headroom: `k1_state_measured` = **0.344 ± 0.011** (chance = 0.333) $\to$ `k2_state_measured` = **0.810 ± 0.012** (`+46.6` pts over $K=1$) $\to$ `k3_state_measured` = **0.844 ± 0.009** (`+3.4` pts over $K=2$, `+50.0` pts over $K=1$).
  - Credit rules at $K=3$: `k3_state_measured` (**0.844 ± 0.009**, `IIA0(anchor)=0.954`) and `k3_both_stops` (**0.838** at reduced cost **13.68**) beat `k3_terminal` (**0.430**), `k3_broadcast` / LaDi-RL (**0.417**), and `k3_answer_only` (**0.392**) by over **40 points**.

### 4. GPU Queue & Scheduled Nov 1 00:00 Watcher
- All active GPU jobs and daemons are stopped prior to the reservation window.
- `scripts/queue_ctl.sh` and `cdr/gpu_queue.py` enforce `RESERVATION_START="2026-11-01 00:00:00"` (refusing to start GPU jobs before Nov 1 12:00 AM unless `FORCE_NOW=1` / `--force-now` is passed), and `crontab` is scheduled with `* * 1-15 11 * GPUS=0,1,2,3,4,5,6,7 .../scripts/queue_ctl.sh watchdog` to automatically hook up all 8 GPUs (`0–7`) at exactly **November 1, 12:00 AM**.
