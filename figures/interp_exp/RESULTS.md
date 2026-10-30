# Do latent thoughts cause the answer? First experiment

Task: CLEVR scene graphs, "is the A-colored object left of the B-colored object?". The intermediate variable is c = (x_A, x_B), known exactly, so twins are exact.

Models (`cdr/interp/model.py`): K latent thoughts, each formed by T=6 denoising steps
z_{t-1} = (1-β) z_t + β·ẑ(z_t, t, q, prefix, k, read) + σ_t ε, with one attention read of the scene per step.
All variants are trained end-to-end by backprop through sampled denoising (supervised, not RL). 3 seeds each, 8000 steps, GPUs 4–7.

| Variant | What changes |
|---|---|
| M1 one thought | K=1, hard (one-object) read per step |
| M2 answer-only | K=2, hard read, loss on final answer only |
| M3 per-step credit | M2 + per-thought supervision (thought 1 → A, thought 2 → B) — positive control |
| M4 decoder bypass | M2 + decoder can also attend to the scene directly |
| M5 soft read | K=2, soft attention, answer-only |

Evaluation (`cdr/interp/analyze.py`), val n=4000, common random numbers (same noise for base and twin), 3 noise seeds:
- IIA_k: replace committed thought k with the twin's; rate the answer becomes y*(twin). Twins: move A across B, move B across A.
- Controls (rate the answer stays): move B on the same side, move an unrelated object, add a random vector of the same norm.
- Two-clock IIA_{k,t}: swap the twin's partially denoised latent at noise level t, keep denoising on the original input.
- Linear probes (ridge) for x_A, x_B, y at every (k, t).

## Results (mean over 3 seeds)

| Variant | Acc ± SE | IIA thought 1 (A / B) | IIA thought 2 (A / B) | swap both (A / B) |
|---|---|---|---|---|
| M1 | 0.704 ± 0.053 | 1.00 / 1.00 (trivial: it is the only thought) | – | – |
| M2 | 0.685 ± 0.042 | 0.74 / 0.75 | 0.43 / 0.43 | 1.00 / 1.00 |
| M3 | 0.999 ± 0.000 | **0.82 / 0.00** | **0.18 / 1.00** | 1.00 / 1.00 |
| M4 | 0.999 ± 0.000 | **0.00 / 0.33** | **0.00 / 0.00** | 0.00 / 0.33 |
| M5 | 0.820 ± 0.113 | 0.58 / 0.53 | 0.64 / 0.67 | 1.00 / 1.00 |

Reading only one object's x gives at most 0.79 (empirical threshold rule). All controls stay at 0.93–1.00 for every model, so the swaps do not just break the model.

Findings:
1. **Same accuracy, opposite mechanism.** M3 and M4 both score 0.999. In M3, thought 1 carries A and thought 2 carries B (clean, localized). In M4, swapping both thoughts changes nothing: the thoughts are placeholders and the decoder solves the task through the bypass. Accuracy cannot see this; the twin swap does.
2. **Training signal decides causal use (H4 evidence).** Answer-only training with hard reads (M2) stalls at the one-object ceiling; per-step credit (M3) yields localized carriers.
3. **Readable ≠ used, in both directions.** M4's thought 1 is partly readable for x_B (R² 0.35) yet mostly unused. M2's thoughts are used (IIA 0.74) yet linearly unreadable (R² ≈ 0). Probes alone would mislead both ways.
4. **Commitment is late.** In M3, a twin swap before t=1 is overwritten by re-reading the input (IIA ≈ 0 for t ≥ 2, 0.24 at t=1, 1.0 at t=0). Thoughts commit only at the final denoising step. That is the measurable t*.
5. **Hard attention leaks.** M1 and M2 rarely read A or B (~20%, chance), yet beat chance: which object gets selected depends on every key, so selection itself carries the comparison. A "one object per step" bottleneck is not one.
6. **Seed sensitivity.** M5 seeds reach 0.99 / 0.61 / 0.86 and spread credit across both thoughts.

Caveats: a toy model on scene graphs, not pixels; twins move x only (y/depth unchanged, mildly off-distribution); IIA is conditioned on base and twin both answered correctly; M1's IIA is trivially 1.

Figures: `01_accuracy.png`, `02_reads.png`, `03_swaps.png`, `04_clock.png`, `05_probe_vs_iia.png`, `06_snapshot_*.png`, `07_pca_trajectories.png`.
Reproduce: `bash scripts/run_interp.sh` then `python -m cdr.interp.analyze` (uses `CUDA_VISIBLE_DEVICES=4`).
