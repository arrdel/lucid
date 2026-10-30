# CDR deck: speaker notes

Deck: `figures/slides/cdr_deck.pdf` (17 pages, 16:9). Rebuild with `scripts/figures/render_slides.sh`.
Roughly one minute per slide; slides 10–14 deserve the most time.

## 1. Title

Continuous Diffusion Reasoning. One sentence: we teach a model that thinks in continuous vectors to credit each thought by what it measured, and to stop when more thinking is not worth its cost. The strip shows one thought being denoised from noise, then a stop decision, then the answer.

## 2. The problem: one bit of feedback for a whole chain

A multimodal reasoner looks at an image, takes several internal steps, and is told only whether the final answer was right. That single score is copied onto every step, so the model cannot tell which step helped. Two failures follow: credit is blurred (a lucky wrong step is reinforced, a correct step followed by a mistake is punished), and compute is fixed (easy and hard questions pay the same). The step roles on the slide are illustrative.

## 3. Why it matters

Spatial relations, events over time, and embodied control all need several look-ups, and early errors compound. Continuous latent thoughts can carry geometry that words describe poorly and avoid writing every thought out. That only pays off with a per-thought training signal and a learned stopping rule.

## 4. Background: from words to continuous thoughts

Text chain-of-thought writes words. Coconut feeds the hidden state back as the next thought, text only, trained by a curriculum. Uni-LaDiR generates thought blocks by diffusion for multimodal inputs and picks the number of blocks with a stop token, without reinforcement learning. CDR builds on the third.

## 5. Four ways to reason

Read the grid by its two axes. Columns are how the model generates: autoregressive models add one piece at a time, left to right; diffusion models refine many positions in parallel over several steps. Rows are what a thought is made of: words or vectors. Every panel answers the same question.
(A) Chain-of-thought: each call emits one token given everything to its left; the attention mask is lower-triangular.
(C) Masked diffusion language models such as LLaDA: the answer span starts fully masked, every masked position is predicted at once, the most confident tokens are kept (highlighted), and the rest are re-masked; attention is bidirectional.
(B) Coconut: the last hidden state is fed back as the next input embedding, so the thought never becomes a word; probes can sometimes read partial facts from it, but nothing is sampled.
(D) Latent diffusion (LaDiR, Uni-LaDiR, LaDi-RL): each thought block is denoised from Gaussian noise over steps t, and blocks follow one another over k. This is the quadrant CDR works in.

## 6. Reading the grid

Five questions across the four panels. The two that matter for us are the last rows. Reinforcement learning needs a probability for what the model did: tokens have an exact softmax, Coconut's deterministic vectors have none, masked diffusion gives only approximations, and Gaussian denoising steps give an exact density (when the sampler is stochastic, as in LaDi-RL). And (D) is the only panel with two clocks, which raises the question CDR answers: credit the denoising steps t, as LaDi-RL does with one outcome, or the committed blocks k, using what was measured at each.

## 7. Background: diffusion as a policy

If each denoising step adds Gaussian noise, its probability is exact, so policy gradients apply. LaDi-RL samples a group of trajectories per question, standardises their rewards into one advantage Â, and multiplies every denoising step by that Â. We inherit all of this machinery: stochastic steps, groups, clipped PPO, KL to a frozen copy.

## 8. Background: adaptive compute today

Three options exist. A fixed budget wastes compute on easy questions. Uni-LaDiR's stop token varies how many thoughts, but every thought still runs every denoising step, and the count is learned by supervision. Training-free routing picks a decoding mode for a frozen model and never updates it. Nobody learns both stop decisions from the task reward with the cost inside the reward.

## 9. The gap

Read the table by columns. Multimodal input, diffusion latents, and RL each exist somewhere. No method credits individual reasoning states from measurements, and none learns both stops. Those two orange columns are the claim. Be explicit: we are not claiming diffusion latents or RL over diffusion as new.

## 10. Key insight: two clocks

Index k counts reasoning states; index t counts denoising steps inside one state. A denoising step refines one sample, while a committed state is a thought we can measure. LaDi-RL puts the same Â on every cell; CDR puts a distinct advantage on each committed state. Whether per-step credit helps is an ablation, not an assumption.

## 11. CDR at a glance

Walk left to right. (b) The frozen encoder makes scene tokens and a question vector; each state is denoised from noise by the shared step network (c), with a denoise-stop inside and a reason-stop between states; the decoder answers. (d) In training, each state is measured, a value head turns measurements into per-state advantages, and PPO updates the policy. (e) Both stop heads share the same advantage, and the cost sits inside the reward.

## 12. Novelty 1: per-state credit

Example: state 2 lost track of the blue object but the answer was still right. Broadcast gives every state the same positive advantage, so state 2 is reinforced. State-measured credit uses A_k = r_k + γV(s_{k+1}) − V(s_k): state 2's low measurement makes its advantage negative. A critic on the final reward alone would just reshuffle it; measured r_k adds information. Values on the slide are illustrative.

## 13. Novelty 2: measurements that never read the answer

R_ground compares the state to a fixed projection of scene features. R_struct checks a probe on the state against a scene fact such as object count. Only R_ans reads the label, and only at the last state. Cost is 1 + T_k. The answer-only control turns the scene terms off; the claim needs state-measured to beat both broadcast and answer-only, otherwise the gain came from extra labels.

## 14. Novelty 3: learned compute

Two Bernoulli actions: add another state, and keep denoising this state. Their log-probabilities are part of the per-state log-density, so the same advantage trains them. The grids show the cost accounting. The plot is the hypothesis we are testing (a better accuracy–compute frontier than any fixed budget), clearly labelled as not data.

## 15. Challenges

Most came from our own feasibility runs. Tasks saturate at one state, leaving nothing to credit, so we gate on K=2 beating K=1 by 2 SE. Shortcuts exist: on binding, one x-coordinate predicts the answer about 75% of the time. Credit gaps of one to two points sit inside seed noise, so we use 5 seeds, binomial error bars, and a paired bootstrap. Verifier gaming, drift, gated 8B baselines, and RL instability each have a stated guard.

## 16. Evidence so far

Left: colour existence on frozen CLIP, mean of three seeds. Learned stopping reaches 0.613 at cost 4, against 0.606 at cost 8 for the fixed two-state policy, so compute halves at matched accuracy on every seed. Broadcast is 0.582 and the direct probe 0.590; majority is 0.558. The credit gap is inside noise because one state suffices. Right: binding. One state gets 0.745 through the one-coordinate shortcut; two states sit at 0.478, below majority 0.509. The gate is not passed yet.

## 17. Expected results and path to ICML 2027

Three pre-registered claims. H1 credit: state-measured beats broadcast and answer-only at matched compute, beyond 2 SE over 5 seeds. H2 compute: learned stopping dominates fixed budgets and the router. H3 causality: swapping one state for a different-relation partner changes the answer more than noise or a matched swap. Milestones run October to late January. Close on the take-home: learned stopping already holds; credit is tested next on a task that truly needs a second thought.
