# CDR / LUCID — Project Roadmap to ICML

> **Multi-Agent Sync Note:** Two Cursor agents are collaborating in this workspace (`8329ad6c-8d7d-4c87-8187-73e02205d464` and `ea70b626-fbb2-432b-8af8-041b8084e84f`). Before editing files or launching GPU runs, read and update [`AGENT_SYNC.md`](/home/achinda1/projects/cdr/AGENT_SYNC.md) (mirrored in `/run/user/1031/cursor_agent_stores/t21451805-u370187522/files/AGENT_SYNC.md`). Note also that the project is now titled **Causal Latent Diffusion Reasoning — LUCID: Latent Understanding through Causal Interventions in Diffusion** per `Causal_Latent_Diffusion_Reasoning1.pdf`.

**Goal.** Show that, for a latent diffusion reasoning policy on multimodal inputs, (1) rewards measured at intermediate reasoning states assign credit better than one outcome advantage copied onto every step, and (2) learned stopping of reasoning states and of inner denoising improves accuracy per unit of inference compute. Diffusion latents, SDE policy gradients, and thought blocks are inherited machinery, not the claim.

**Target.** ICML 2027 (abstract/full-paper deadline ~late Jan 2027). Work backward from a camera-ready set of figures, not from "more runs."

**Non-goals.** Reproducing Qwen3-8B LaDi-RL or an 8B Uni-LaDiR from scratch. Those are text or weight-gated systems that do not test the multimodal credit claim and would consume the whole timeline.

---

## 0. Status snapshot (keep this current)

- [x] Proposal narrowed to credit + stopping; compiles (`proposal.tex`, 13 pp).
- [x] Toy library: credit rules, two stop heads, SDE policy, causal probes, tests green (8 passed).
- [x] GPU env `cdr-gpu` (torch 2.5.1+cu121) verified on 8× A6000.
- [x] Official baselines cloned: `third_party/{coconut,LaDiR,LaDi-RL}`. Coconut ProsQA smoke runs (pipeline check only). Uni-LaDiR and the routing paper have no training repo.
- [x] CLEVR v1.0 downloaded and slimmed. Pixel-CNN feasibility: all methods on majority line (encoder too weak to identify the comparison).
- [x] Frozen CLIP ViT-B/32 front-end shared by every method. Color-existence, 3 seeds: `both_stops` 0.613 at cost 4 (stable); credit-rule gap not yet identified (broadcast swings across seeds); supervised probes as strong as policies because the task saturates at one latent state.
- [x] **Blocker resolved (`runs/bind_verified`):** Fixed bilinear rank bottleneck in `CDRModel._pointer_scores`, per-state centered coordinate grounding in `state_ground_target`, and twin evaluation in `cdr/causal.py`. On two-hop binding, **K=2 `state_measured` reaches 0.954 ± 0.007** (cost 8.0, `IIA0=1.00/0.00`, `IIA1=0.00/1.00`), **`both_stops` reaches 0.922 ± 0.008 at cost 6.82** (`denoise`-stop fires), while **K=1 is 0.754 ± 0.014**, **`broadcast` is 0.755 ± 0.014**, **`terminal_critic` is 0.743 ± 0.014**, and **`answer_only` is 0.730 ± 0.014**.

---

## 1. Infrastructure and reproducibility

- [ ] Pin the environment: export `cdr-gpu` to `environment.yml` and freeze `pip freeze > requirements.lock`. Record driver (530.30.02 / CUDA 12.1) and why system torch cannot see the GPUs.
- [ ] Add a `Makefile` / `scripts/` entry per experiment so every figure has one command behind it.
- [ ] Seed control everywhere: set `torch`, `numpy`, `random`, and CUDA deterministic flags; log the seed in every `result.json`.
- [ ] Central results schema: one `result.json` per run with `{method, backbone, mode, seed, steps, accuracy, mean_cost, majority, val_se, git_sha}`. Add `git_sha` and `val_se` (binomial standard error) now.
- [ ] Experiment ledger: `runs/INDEX.md` (or a small sqlite) mapping run dir → config → headline number, so nothing is silently overwritten.
- [ ] Revoke the wandb key that was hardcoded upstream in `third_party/LaDi-RL`; set up our own `WANDB_API_KEY` and a project for logging.
- [ ] Decide logging: wandb or a local `metrics.jsonl` + plotting script. Keep it offline-friendly (`WANDB_MODE=offline`) given the cache/disk constraints.
- [ ] Checkpoint hygiene: save optimizer + reference model + rng state for RL resumption; verify `freeze_reference` on reload.

## 2. Pick the headline task(s) — must have multi-state headroom

The claim is only testable when more than one reasoning state helps and a 1-state probe does **not** already saturate. Prioritize tasks where text CoT / single-glance struggles.

- [x] **Compositional CLEVR yes/no** headroom check, frozen CLIP, Athena A100s, 1,200 steps (`runs/k_headroom` on athena). Majority 0.528. Direct 0.546, thoughts 1/2/3 = 0.524/0.516/0.542, state-measured K=1/2/3 = 0.526/0.540/0.528 (cost 4/8/12), broadcast K=2 = 0.532. Validation SE is 0.022, so accuracy does not rise with K. Saturated; move on.
- [ ] **Multi-hop spatial**: questions needing a relation chain (e.g. "the thing left of the red cube — is it metal?"). Candidate sources: CLEVR (filter by program depth), GQA (real images, compositional), or CLEVR-CoGenT for systematic generalization.
- [ ] **Temporal / causal**: CLEVRER or a Something-Something subset where a single frame embedding is insufficient and staged reasoning should help.
- [ ] **Robot / continuous state** (stretch): a small manipulation or spatial-planning set exercising the \(x_s\) modality from the formulation. Only if time allows.
- [ ] Decision gate: lock 1 primary + 1 secondary task by end of month 1. Criteria: (a) ≥ 5–8 pts headroom of a strong frozen-backbone probe over majority, (b) measurable gain from K=2 vs K=1, (c) an executable scene-graph for \(R_\text{ground}\) / \(R_\text{struct}\).
- [x] **Scene-graph binding probe** (`runs/bind_verified`). Two-hop “is color A left of color B?”, one object read per state. After fixing the nonlinear pointer query and state-indexed grounding target: K=1 state-measured **0.754 ± 0.014** (single-coordinate shortcut); K=2 state-measured **0.954 ± 0.007** (`+20.0` pts, `>13` SE over K=1 and broadcast); K=2 `both_stops` **0.922 ± 0.008** at cost **6.82**; while K=2 `broadcast` (**0.755**), `terminal_critic` (**0.743**), and `answer_only` (**0.730**) remain stuck at the single-object shortcut with unlocalized IIA. Gate passed.

## 3. Datasets and encoders

- [ ] Finalize the frozen multimodal encoder. CLIP ViT-B/32 is the current default; evaluate a stronger VLM (SigLIP, CLIP ViT-L, or a frozen BLIP-2 query transformer) and keep it frozen so the backbone is never the contribution.
- [ ] Cache patch tokens + text features for every chosen task/split (extend `cdr/clip_cache.py`). Store on `/home` under `.cache`, mind disk.
- [ ] Build executable scene-graph targets per task (grounding embedding + structural predicate). For GQA, derive from scene graphs; for CLEVR, from scenes JSON (already have `scene_vector`).
- [ ] Hold out a clean val and a generalization split (e.g. CoGenT condition B) so one figure can show systematic generalization, not just iid accuracy.
- [ ] Verify label balance and record majority per split; many yes/no sets skew.

## 4. Method hardening (the actual contribution)

- [ ] Stabilize the RL step: current policy loss swings (log shows 3–6). Add advantage normalization, value-loss clipping, and a KL target tune; verify the clipped-ratio recomputation path gets encoder gradients.
- [ ] Confirm the three credit estimators are exactly matched except for the advantage: same rollouts, same horizon, same group size, same init. Add an assertion/test.
- [ ] `inner_step` credit (per-denoising TD) as the ablation the proposal promises, with the causal inner-step test.
- [ ] Two stop heads, ablated separately: `reason` (stop adding states) and `denoise` (halt inner SDE), plus `both`. Current `both_stops` only exercises reason-stop (cost 4 = 1 state × full T). Make a run where denoise-stop actually fires and reduces T.
- [ ] Training-free router control (stop adding states at decode confidence ≥ 0.8) for the accuracy–compute curve.
- [ ] Reward scaling / `lambda_*` sweep so grounding and structural rewards are neither ignored nor dominating the outcome term.
- [ ] Decoder-marginalized `R_ans` (the proposal's optional variant) if single-sample reward is too noisy.

## 5. Baselines and controls (clarify novelty)

- [ ] **In-repo controls on the shared backbone** (the honest, matched comparison):
  - [ ] `broadcast` = LaDi-RL credit (one outcome advantage on every state).
  - [ ] `terminal_critic` = value function bootstrapping only the terminal reward.
  - [ ] `latent_ar` = Coconut-style supervised continuous thoughts, no diffusion.
  - [ ] `answer_only` = our TD rule with scene-graph rewards off (isolates privileged supervision).
  - [ ] `fixed_sft`, `direct`, `discrete` = warm-start, probe, quantized-probe references.
- [ ] **Official-code sanity** (not head-to-head): Coconut ProsQA number reproduced and cited as a pipeline check. Note explicitly that Uni-LaDiR / routing have no public training code and LaDiR/LaDi-RL are weight- and data-gated.
- [ ] Optional import-level check of LaDiR's scheduler to show we understand the ODE→SDE conversion, without downloading weights.
- [ ] Novelty statement audit: re-read the alphaXiv critique points and make sure each reviewer-visible claim is (a) not "diffusion latents," (b) not "RL over diffusion trajectories," but credit-at-states + learned compute, multimodal, with causal evidence.

## 6. Headline experiments (the figures)

- [ ] **Fig. A — Credit Pareto / bars:** accuracy of `state_measured` vs `broadcast` vs `terminal_critic` vs `answer_only` at matched budget, ≥ 5 seeds, with error bars. The result is `state_measured` > broadcast AND > answer_only beyond val SE.
- [ ] **Fig. B — Accuracy–compute curve:** accuracy vs mean inference cost for fixed horizons, `reason`-stop, `denoise`-stop, `both`, and the training-free router. The result is a better frontier than any fixed budget.
- [ ] **Fig. C — Causal interventions (headline):** answer-change rate when a reasoning state is swapped with a *different-relation* partner vs a matched-relation partner vs matched-norm noise vs deletion; plus the inner-step replace-and-continue test. This is the evidence that states carry task-relevant content, distinct from whole-chain shuffles already shown for Uni-LaDiR.
- [ ] **Fig. D — Trajectory probes:** per-state grounding / structural agreement / prefix accuracy along k (the `probe_trace` already in `evaluate.py`), to visualize what each reasoning state adds.
- [ ] **Fig. E — Generalization:** iid vs compositional-generalization split, showing the credit rule helps more where staged reasoning matters.
- [ ] Ablations: K_max, T, group size, reward weights, backbone choice (one table).
- [ ] Negative controls reported honestly (tasks/regimes where the gain disappears, e.g. single-state-saturated color existence).

## 7. Analysis and honesty checks

- [ ] Report binomial standard error on every accuracy; never claim a gain inside 1 SE.
- [ ] ≥ 5 seeds for any headline claim; show per-seed points, not just means.
- [ ] Compute-matched comparisons: equal wall-clock or equal FLOPs, stated.
- [ ] Significance test (paired bootstrap over val examples) for the credit gap.
- [ ] Ablate the backbone: if a frozen stronger VLM erases the gap, say so — the claim is about credit, and it must survive a good encoder.

## 8. Scaling (only after the small-scale claim holds)

- [ ] Scale the chosen task to full train size and longer schedules on all 8 GPUs (DDP), once §6 Fig. A is positive at small scale.
- [ ] Optional: a second backbone size to show the effect is not CLIP-B/32-specific.
- [ ] Optional: one text-domain point (GSM-style) reusing Coconut data to show the credit rule is not vision-only — but only if the multimodal result is already solid.

## 9. Writing and submission

- [ ] Update `proposal.tex` → paper: fold in the frozen-backbone design, the matched-control table, and the four testable claims mapped to Figs A–E.
- [ ] Abstract and intro reframed around the paradigm hook (latent credit assignment + dynamic latent horizon), not an ablation list.
- [ ] Related-work table kept (Coconut / Uni-LaDiR / LaDi-RL / routing): "already does" vs "does not provide."
- [ ] Reproducibility appendix: env, seeds, commands, dataset prep, compute.
- [ ] Limitations section: weight-gated baselines not retrained; tasks where the gain vanishes; single-backbone caveats.
- [ ] Ethics / broader impact as required by ICML.
- [ ] Internal review pass (Bugbot / co-authors) and a dry-run reviewer rebuttal on the likely "this is just LaDi-RL + rewards" objection.
- [ ] Anonymize the repo and release code + cached features.

## 10. Risk register

- [ ] **Task saturates at 1 state** → credit has nothing to assign. Mitigation: §2 gate on K=2>K=1 headroom before committing.
- [ ] **Credit gap within noise** → more seeds, stronger reward shaping, or conclude honestly that broadcast suffices and pivot the headline to learned compute (Fig. B/C), which is already stable.
- [ ] **Frozen backbone too weak / too strong** → sweep one size each way.
- [ ] **RL instability** → the loss-swing items in §4; fall back to a simpler REINFORCE-with-baseline if PPO ratio is the problem.
- [ ] **Reviewer: "no 8B baseline"** → pre-empt with the matched in-repo controls and the explicit no-public-code / weight-gated statement.
- [ ] **Compute/disk** → cache on `/home`, keep `/tmp` empty, 2 CPU threads per process (8 unscoped BLAS pools idle the GPUs).

---

## Milestones (work backward from the deadline)

- [ ] **M1 (end of month 1):** task decision gate passed (§2); infra + schema + seeds (§1); RL stabilized (§4). Deliverable: K=1/2/3 headroom plot on the primary task.
- [ ] **M2 (month 2):** Fig. A credit comparison at small scale, ≥ 5 seeds. Go/no-go on the credit claim.
- [ ] **M3 (month 3):** Fig. B accuracy–compute frontier + Fig. C causal interventions. These two are the paper even if the credit gap is marginal.
- [ ] **M4 (month 4):** generalization (Fig. E), ablations, scaling (§8), second backbone.
- [ ] **M5 (final weeks):** paper write-up, reproducibility appendix, internal review, anonymized release, submit.
