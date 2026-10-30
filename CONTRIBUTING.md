# Contributing to LUCID

This repository contains the implementation and experimental suites for **LUCID** (*Latent Understanding through Causal Interventions in Diffusion*).

## 1. Multi-Agent & Contributor Coordination

Before editing files or launching GPU runs, read and update [`AGENT_SYNC.md`](AGENT_SYNC.md) (and check the local `todo.md` roadmap when working in the primary research workspace).

### File & GPU Ownership Split
- **Agent A (`agent-a/*` branches, GPUs 4–7):**
  - Core RL & diffusion engine (`cdr/model.py`, `cdr/rollout.py`, `cdr/credit.py`, `cdr/optimize.py`, `cdr/train.py`, `cdr/causal.py`, `cdr/clevr_train.py`, `cdr/clip_bind.py`, `cdr/stats.py`, `cdr/gpu_queue.py`, `lucid/`).
  - 2-hop spatial binding & rendered-image CLIP-patch suites (`runs/bind_verified/`, `runs/bind_seeds/`, `runs/clip_bind/`, `runs/significance.json`).
- **Agent B (`feat/*` / `agent-b/*` branches, GPUs 0–3):**
  - 3-hop relational chain ($K=3$) and CoGenT OOD shortcut-breaking generalization (`cdr/lucid_3hop.py`, `cdr/cogent_gen.py`, `tests/test_lucid.py`, `scripts/summarize_lucid_suites.py`, `runs/lucid_3hop/`, `runs/cogent_gen/`).
- **Managing Agent:**
  - Reviews and merges Pull Requests into `main` and tracks issue milestones.

## 2. Pull Request Workflow

1. Create a descriptive branch from `origin/main` (`agent-a/<topic>` or `feat/<topic>`).
2. Run the unit test suite (`pytest` or `make test`) and CPU smoke check (`python -m lucid smoke`).
3. Verify that every new experiment writes `result.json` with `{method, backbone, mode, seed, steps, accuracy, mean_cost, majority, val_se, git_sha, device}` and is indexed in `runs/INDEX.md` with binomial/seed standard errors (`mean ± SE`).
4. Open a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md` and wait for review/merge. Do not push directly to `main`.

## 3. Repository Hygiene & Strictly Enforced Rules

1. **No Corporate / Vendor Copyright Headers:** This is independent academic work. Never add corporate or vendor copyright headers (such as Lenovo headers) to any source file, script, or test.
2. **Keep Private Drafts & Local Paths Out of Git:**
   - Private manuscripts, advisor study guides, slide decks, and runtime queue state (`advisor_guide.*`, `proposal.*`, `Causal_Latent_Diffusion_Reasoning1.pdf`, `interpretability.md`, `todo.md`, `figures/slides/`, `figures/interp/`, `figures/overleaf/`, `runs/queue/`) must stay in `.gitignore` and never be committed.
   - Do not commit machine-local absolute paths (e.g., `/home/<user>/...` or `/run/user/...`) or internal session UUIDs in tracked files.
