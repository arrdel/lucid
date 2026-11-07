# LUCID: Latent Understanding through Causal Interventions in Diffusion
# One command per figure and experiment suite (Issue #6).

export PY ?= $(shell command -v python3 || command -v python)
export OMP_NUM_THREADS ?= 2
export MKL_NUM_THREADS ?= 2
export OPENBLAS_NUM_THREADS ?= 2

.PHONY: test smoke fig-architecture fig-interp fig-bind-headroom fig-bind-seeds fig-clip-bind fig-3hop-cogent fig-k-headroom clevr-feasibility stats

test:
	$(PY) -c 'import importlib, pathlib; [getattr(importlib.import_module(f"tests.{p.stem}"), n)() for p in sorted(pathlib.Path("tests").glob("test_*.py")) for n in dir(importlib.import_module(f"tests.{p.stem}")) if n.startswith("test_")]; print("ALL_TESTS_PASSED")'

smoke:
	$(PY) -m lucid smoke --out-dir runs/smoke

# Architecture diagram (figures/cdr_architecture.{svg,png})
fig-architecture:
	$(PY) scripts/figures/architecture.py
	bash scripts/figures/render.sh cdr_architecture

# Diagnostic M1-M5 suite & figures 01-07 (figures/interp_exp/01_accuracy.png .. 07_pca_trajectories.png)
fig-interp:
	mkdir -p runs/interp/logs .cache/tmp
	bash scripts/run_interp.sh
	$(PY) -m lucid.interp.analyze

# Two-hop binding headroom (1 seed, runs/bind_headroom/)
fig-bind-headroom:
	bash scripts/run_bind_headroom.sh

# Multi-seed two-hop binding RL credit & stopping frontier (runs/bind_seeds/)
fig-bind-seeds:
	OUT=$${OUT:-runs/bind_seeds_rerun} bash scripts/run_bind_seeds.sh
	$(PY) -c "from cdr.gpu_queue import refresh_summaries; refresh_summaries()"

# Rendered-image frozen CLIP-patch two-hop binding (runs/clip_bind/)
fig-clip-bind:
	set -e; \
	for s in 0 1 2; do \
		for m in k1 k2 k2_both k2_broadcast k2_terminal k2_answer; do \
			$(PY) -m lucid.clip_bind --seed $$s --method $$m --out-dir $${OUT:-runs/clip_bind_rerun}/s$${s}_$${m}; \
		done; \
	done
	$(PY) -c "from cdr.gpu_queue import refresh_summaries; refresh_summaries()"

# 3-Hop relational chain (K=3) & CoGenT OOD generalization (figures/interp_exp/10_lucid_3hop_and_cogent.png)
fig-3hop-cogent:
	bash scripts/run_lucid_suites.sh

# Compositional CLEVR K=1,2,3 headroom on frozen CLIP
fig-k-headroom:
	bash scripts/run_k_headroom.sh

# CLEVR spatial / color-existence feasibility
clevr-feasibility:
	bash scripts/run_clevr_feasibility.sh

# Paired bootstrap significance & causal selectivity (runs/significance.json)
stats:
	$(PY) -m lucid.stats
