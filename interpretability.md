# Is the thought doing the work? Causal tests for latent reasoning

This note explains the problem from the ground up, starting with a children's version and ending with the formal statement, the literature, the novelty, and the first experiment. Every section has a slide. The full deck is [`figures/interp/interpretability_deck.pdf`](figures/interp/interpretability_deck.pdf) (19 slides, 16:9). It is rebuilt with `scripts/figures/render_slides.sh interp_slides.py figures/interp interpretability_deck`.

**In one paragraph.** A latent reasoner thinks in vectors instead of words, and it is usually judged by whether its final answers are right. A right answer does not show that the vectors computed the fact the question depends on; the model may have used a shortcut. The test is to build a *twin* input that differs from the original in exactly that fact, take one thought from the twin's run, put it into the original run, and check whether the answer moves to the answer the twin deserves. If it does, and if several control swaps do not move it, that thought carries the fact and the answer uses it. For latent *diffusion* reasoners there is a second place to swap, partway through denoising, which tells us *when* the fact gets decided. And because CDR is about the training signal, the same test can ask whether per-state credit produces thoughts that are causally used, where a single outcome reward may not.

---

## Part 1. The five-year-old version

![Two students, the same right answer](figures/interp/slide_02.png)

Two students are asked whether the red ball is left of the blue box. Both say yes. Student A worked it out: red at 1.2, blue at 3.0, 1.2 is smaller. Student B used a rule of thumb: red is far to the left, and things far to the left are usually left of other things. The teacher only sees "yes" twice.

This is not a toy worry. In our binding task (“is color A left of color B?”), the rule “look only at A's position” is right about 75% of the time, and our one-state model scored 0.745 by doing exactly that.

![The what-if game](figures/interp/slide_03.png)

The teacher's fix is the what-if game. Move the blue box to the far left and change nothing else. The correct answer is now no. Student A follows the change and says no. Student B still says yes, because red is still far left. Two rules keep the game fair: a change that matters must flip the answer to the answer the new picture deserves, and a change that does not matter must not flip it.

![Swap one of its thoughts](figures/interp/slide_04.png)

With a model we can go one step further than asking again: we can reach inside and replace one of its thoughts. Run the original picture and the twin. Take thought 2 from the twin's run (“blue is at 0.1”) and put it into the original's run in place of “blue is at 0.7”. If the answer turns into no, thought 2 carried where blue is, and the answer used it. If the answer stays yes, thought 2 was decoration, or the answer came from somewhere else. That is an *intervention*: change one thing, hold the rest fixed, measure the effect. It is the basic move of experimental science.

---

## Part 2. Why models make this harder than students

![Their thoughts are not words](figures/interp/slide_05.png)

A written chain of thought can be read, though not always trusted: models can write one reason and act on another (Turpin et al., 2023), and editing the written steps often leaves the answer unchanged (Lanham et al., 2023). Latent reasoners such as Coconut, LaDiR, Uni-LaDiR and CDR remove even that imperfect window, because their thoughts are vectors. We cannot read them, so we have to test them.

---

## Part 3. The concepts, one at a time

### Concept 1: the intermediate variable c, and the shortcut

![The intermediate variable and the shortcut](figures/interp/slide_06.png)

Write the task as a small causal graph: the input \(x\) determines an intermediate variable \(c\), and the correct answer is a function of it, \(y^* = g(c)\). For “is A left of B?”, \(c = (x_A, x_B)\) and \(g\) is the comparison. The model has its own graph: \(x \rightarrow z^{(1)} \rightarrow z^{(2)} \rightarrow \hat y\). The question is whether the model's graph has the task's shape, meaning the states carry \(c\) and \(\hat y\) depends on \(c\) through them, or whether there is a shortcut edge from part of \(x\) straight to \(\hat y\).

Two things to keep straight:

- \(c\) must be *known* for every example. That is why scene graphs and synthetic tasks are the right starting point: the ground truth is in the data, not inferred.
- A shortcut is not cheating; it is a cheaper function that agrees with \(g\) on most of the training data. Accuracy rewards it.

### Concept 2: readable is not the same as used

![Readable is not used](figures/interp/slide_07.png)

A *probe* is a small classifier trained to read \(c\) out of a state. It answers “is the information there?”. An *intervention* answers “does the answer depend on it?”. The two come apart in both directions:

| | The answer depends on it | The answer ignores it |
|---|---|---|
| **A probe can read c** | the hope | a *carrier*: the answer was settled before the chain began |
| **A probe cannot read c** | *distributed*: a linear probe misses it | *inert* or a *placeholder* slot |

This is an old lesson from probing research (Ravichander et al., 2021; Elazar et al., 2021). For latent reasoning specifically, Qiu et al. (2026) find that the chains with the richest readable content are often the ones the model does not rely on. Probes are useful for deciding where to look; they cannot be the evidence.

### Concept 3: a ladder of interventions

![Ladder of interventions](figures/interp/slide_08.png)

Interventions differ in how sharp a question they answer.

1. **Delete the chain.** Is it needed at all? It cannot say what it holds, and removing it also removes compute.
2. **Replace a state with noise or the dataset mean.** Does the content matter, or only the extra positions? Noise can push the state into regions the model never saw, so a change in the answer may only mean “the model broke”.
3. **Swap in a state from a random other problem.** Does this content matter for this answer? It cannot say *which* fact mattered.
4. **Swap in a state from a twin that differs only in c.** Does this state carry \(c\), and does the answer move where \(c\) says it should?

Rung 4 is the *interchange intervention* of the causal-abstraction literature (Geiger et al., 2023). Most latent-reasoning studies use rungs 1–3. Qiu et al. (2026) add a text version of rung 4: they splice a twin problem's content into the chain and count how often the answer follows.

### Concept 4: the twin-swap test, step by step

![Twin-swap test](figures/interp/slide_09.png)

1. Take a base input \(x\) and build a twin \(x'\) that differs only in \(c\), with a different correct answer.
2. Run the model on both and record the states \(z^{(1)}, z^{(2)}\) and \(z'^{(1)}, z'^{(2)}\).
3. Re-run the decoder on the base with one state replaced: \((z^{(1)}, z'^{(2)})\).
4. Score a pass if the answer equals the twin's correct answer \(y^*(x')\).

The score is the **interchange intervention accuracy** of state \(k\):

\[
\mathrm{IIA}_k \;=\; \Pr\!\big[\, \hat y\big(x;\ \mathrm{do}(z^{(k)} = z'^{(k)})\big) = y^*(x') \,\big].
\]

Two details matter. The score is *directional*: it counts flips to the right answer, not any change. And diffusion states are sampled, so the probability is over the denoising noise as well as over examples; we fix seeds, repeat draws, and report spread.

### Concept 5: the controls that make a flip mean something

![Controls](figures/interp/slide_10.png)

A flip is only evidence next to swaps that should not flip.

| Swap state k with | Expected | If it fails |
|---|---|---|
| twin with c changed | flips to the twin's answer | state k does not carry c, or the answer ignores it |
| twin with c the same | stays | the swap breaks things generically |
| noise of the same size | stays | the state is fragile, not informative |
| twin with an irrelevant change | stays | state k carries the wrong thing |
| each other state j | follows its own content | c is spread out, or lives in another state |

The claim “state \(k\) computes \(c\)” needs the first row high and the next three low, for that \(k\), at matched accuracy. `cdr/causal.py` already implements this pattern, but it currently splits pairs on `batch.relation`, which on the binding data is the object count. It has to split on \(c\) itself, the left-of comparison.

### Concept 6: in diffusion there are two places to intervene

![Two clocks](figures/interp/slide_11.png)

In a latent diffusion reasoner each thought \(z^{(k)}\) is produced by denoising, \(z_T \rightarrow \dots \rightarrow z_0\). So there are two clocks: the reasoning clock \(k\) (which thought) and the denoising clock \(t\) (how far along that thought is). We can swap the committed state (orange box), or swap the noisy latent at step \(t\) and let denoising finish (blue box). That gives a curve \(\mathrm{IIA}_{k,t}\).

The hypothesis is that early swaps get overwritten, because the model re-derives \(c\) from the input as it denoises, while late swaps stick. The step \(t^*\) where the curve rises is when the thought *commits* to \(c\). This quantity does not exist for autoregressive latent reasoners, and it is exactly the distinction CDR makes between reasoning states and denoising steps. The curve on the slide is a sketch of the hypothesis, not data.

---

## Part 4. The formal problem

![Formal statement](figures/interp/slide_12.png)

**Task.** For each input \(x\), a known intermediate variable \(c = f(x)\) and answer \(y^* = g(c)\). A twin \(x'\) equals \(x\) except that \(c \to c'\), so \(y^*(x') = g(c')\).

**Model.** Reasoning states \(z^{(k)} \sim \pi_\theta(\cdot \mid x, z^{(<k)})\), each sampled by denoising \(z_T \to \dots \to z_0\); the answer is \(\hat y = D(h, z^{(1:K)})\).

**Scores for state k.**

\[
\mathrm{IIA}_k = \mathbb{E}_{x,x',\varepsilon}\Big[\mathbf 1\big(\hat y(x;\ \mathrm{do}(z^{(k)}=z'^{(k)})) = y^*(x')\big)\Big]
\quad\text{over pairs with } y^*(x')\neq y^*(x),
\]

\[
\mathrm{Stay}_k = \mathbb{E}\Big[\mathbf 1\big(\hat y(x;\ \mathrm{do}(z^{(k)}=z''^{(k)})) = \hat y(x)\big)\Big]
\quad\text{with } z'' \text{ from a same-}c\text{ twin},
\]

plus \(\mathrm{Noise}_k\) (matched-norm noise), \(\mathrm{Off}_k\) (irrelevant edit), and \(\mathrm{IIA}_{k,t}\) (swap at noise level \(t\), finish denoising).

**Hypotheses.**

- **H1.** Some state \(k\) has high \(\mathrm{IIA}_k\) while \(\mathrm{Stay}_k\), \(\mathrm{Noise}_k\) and \(\mathrm{Off}_k\) stay low.
- **H2.** Two models with the same accuracy can have very different IIA: the test separates shortcuts from computation.
- **H3.** \(\mathrm{IIA}_{k,t}\) rises at a commitment step \(t^*\) that differs across tasks and models.
- **H4.** The training signal shapes IIA: per-state credit raises it, broadcast outcome rewards may not.

A nonzero \(\Delta_{\text{latent}} = D(x, \mathrm{do}(z_k = z_k')) - D(x, z_k)\) on its own is only dependence on the latent. Uni-LaDiR already shows that for whole chains. The claim is the full pattern above.

---

## Part 5. Where this sits in the literature

![Literature map](figures/interp/slide_13.png)

This area moved fast in 2025–26. The map has kinds of reasoner as rows and strength of evidence as columns.

- **Text chain-of-thought.** Faithfulness has been studied with biased inputs (Turpin et al., 2023) and with edits to the written steps (Lanham et al., 2023).
- **Autoregressive latent reasoners (Coconut, CODI, SIM-CoT).** Now heavily studied, all on text tasks (ProsQA, ProntoQA, GSM8k, MMLU, HotpotQA):
  - Zhang et al. (2025) perturb and swap Coconut tokens across random problems and find they barely affect answers and encourage shortcut use.
  - Dilgren & Wiegreffe (2026) test readability and necessity by deleting latent steps.
  - Rizvi-Martel et al. (2026) find the claimed superposition of candidate paths collapses after fine-tuning.
  - Aswal et al. (2026) show that observed patterns also appear in matched control models, and that causal influence is graded and concentrated in low-rank directions: “hidden computation, not hidden explanation”.
  - Qiu et al. (2026, released last week) combine deletion, noise, mean and donor replacement, probes, and a mid-chain twin edit across 21 configurations, and sort chains into carriers, placeholders and assembling chains.
- **Text diffusion.** Engels et al. (2026) audit DiffusionGemma's transparency, ablate the bottleneck between denoising steps, and list activation patching across denoising steps as open work.
- **Latent diffusion, multimodal (LaDiR, Uni-LaDiR, LaDi-RL, CDR).** Evaluated by accuracy and, for Uni-LaDiR, whole-chain zeroing, shuffling and replacement. No per-state, twin-based causal tests found.

The lower-right cells are open: per-state twin tests with a known \(c\) on continuous latent diffusion over images, and interventions on the denoising clock.

---

## Part 6. What is new

![Novelty](figures/interp/slide_14.png)

Each claim is stated against its closest prior work. Run a full novelty audit before writing these into a paper.

- **N1. Twins with a known c, in images.** Prior work swaps in random donors (Zhang 2025) or splices text twins and counts whether the answer follows (Qiu 2026). New here: one-object visual edits where the intermediate fact is known from the scene graph, same-\(c\) and irrelevant-edit controls, and localization of the effect to a single state.
- **N2. Two clocks.** DiffusionGemma's audit names patching across denoising steps as future work, and it studies a token canvas. New here: interventions on both committed states \(k\) and noise levels \(t\) of continuous latents, and the commitment step \(t^*\) as a measured quantity.
- **N3. Does the training signal decide causal use?** Qiu et al. find that per-step supervision installs reliance on the chain; Engels et al. caution that heavy outcome RL might make latents more opaque. New here: compare broadcast outcome RL (the LaDi-RL rule) with per-state credit (the CDR rule) on IIA at matched accuracy. This is the bridge back to the main CDR claim.
- **N4. Shortcut-calibrated tasks.** Biased-answer datasets exist (Turpin 2023; Zhang 2025). New here: tasks where the shortcut's success rate is known exactly (one coordinate: 0.75), so models with the same accuracy can be ranked by causal use.

What is *not* new, and should not be claimed: the idea that latent chain-of-thought might not be causally used; deletion, noise and donor tests; interchange interventions as a method; probing pitfalls.

---

## Part 7. Why it matters, and why it is hard

![Why it matters](figures/interp/slide_15.png)

1. **Accuracy cannot see it.** Two models at 0.75 can be one that compares and one that guesses from a single coordinate.
2. **Oversight.** Latent chains remove the imperfect window text gave us, and outcome-only RL may make latents more opaque.
3. **Generalization.** Shortcuts fail when the correlation breaks; states that carry \(c\) should transfer to new layouts.
4. **Better science of architectures.** New latent reasoners are judged by accuracy. A causal score says whether the extra machinery reasons.

![Why it is hard](figures/interp/slide_16.png)

| Difficulty | Design answer |
|---|---|
| Meaning is distributed; no dimension means “blue's position” | swap whole states between twins |
| Probes find information the model ignores | score by intervention; probes only to guide |
| Noise and mean edits leave the learned manifold | swap in real states from real twins |
| Real photos cannot be edited one fact at a time | scene-graph slots first, then rendered CLEVR scenes with one object moved |
| Diffusion states are sampled | fix seeds, average over draws, report spread |
| \(c\) may be stored twice, or the decoder may read the input directly | swap each state and both; block the input path to the decoder |

The last row is not hypothetical. An earlier version of the binding model let the decoder see a summary of the whole scene through \(h\), which opens exactly this bypass. It was fixed by making \(h\) the question only.

---

## Part 8. What solving it unlocks

![Leverage](figures/interp/slide_17.png)

A reliable causal score is a measuring instrument, and other problems can use it.

- **Credit assignment (CDR):** a target metric for whether per-state credit produces states that matter.
- **Learned stopping:** a state with no causal effect is a natural signal to stop adding states.
- **Training signal:** reward intervention consistency directly (the third paper in the suggested program).
- **Shortcut audits:** find models and datasets that pass on accuracy alone.
- **Model editing:** write the correct \(c\) into a state to fix a wrong answer.
- **Monitoring:** know which state to watch when there is no text to read.

---

## Part 9. The first experiment

![First experiment](figures/interp/slide_18.png)

It runs on code we already have. On the binding task the inputs are scene-graph slots, so twins are exact edits of one coordinate and need no rendering.

**Twin pairs.**

- Move A across B: \(c\) changes, and the answer flips.
- Move B across A: \(c\) changes, and the answer flips.
- Move B but keep it on the same side: \(c\) stays the same, and the answer stays.

**Predictions, written before running.**

| Model | Accuracy | IIA, move A | IIA, move B |
|---|---|---|---|
| one state (shortcut) | 0.745 (measured) | high | ≈ 0 |
| two states, today | 0.478 (measured) | low | low |
| two states that compare | goal | high, at \(z^{(1)}\) | high, at \(z^{(2)}\) |

The one-state model reads only A, so swapping in a state from a B-twin cannot change anything. Accuracy hides this blindness to B, and the B column exposes it. Add a positive control as well: a model built to compare both coordinates, so we can show the test passes when the computation really is there.

**Code changes.**

1. Build twin pairs in `cdr/bind_data.py` by editing one x coordinate.
2. Make `cdr/causal.py` split on the left-of factor, not on object count.
3. Report IIA, Stay, Noise and Off per state, with binomial error bars, plus the positive-control model.

---

## Part 10. Teaching it to your advisor

![Advisor pitch](figures/interp/slide_19.png)

**Five sentences.** Latent reasoners are judged by answers, but a right answer does not show that the latent states computed the intermediate fact. Recent causal studies (2025–26) cover text autoregressive latents with mostly blunt edits; continuous latent diffusion and images are untested. Our test swaps one state with the same state from a twin input that differs only in that fact, and scores whether the answer moves to the twin's answer. What is new is twin scoring on images with known facts and controls, a second intervention clock (the denoising step), and a test of whether the training signal decides causal use. The first result will show that the 0.745 one-state model is blind to object B, which accuracy cannot reveal.

**Questions to expect.**

- *“Isn't this just activation patching?”* Patching is the tool. The contributions are the test design for latent diffusion over images (twins with a known fact, matched controls, per-state localization), the second clock, and the training-signal comparison.
- *“Why not just train a probe?”* Probes show the information is present, not that it is used (Concept 2). We use probes only to choose where to intervene.
- *“Qiu et al. just did this.”* They study text autoregressive latents (Coconut, CODI, SIM-CoT) on ProsQA, ProntoQA and GSM8k. Their twin edit splices text content mid-chain. There is no diffusion clock, no images with scene-graph ground truth, and no comparison of RL credit rules. We should cite them as the closest work and adopt their reporting standards (minimum detectable effect, pre-registered criteria).
- *“Does this abandon CDR?”* No. It is claim 3 of the proposal made rigorous, and N3 uses it to evaluate the credit rule, which is CDR's main claim. The reasoning trajectory is still the committed states \(z^{(1)},\dots,z^{(K)}\); the denoising path is the second clock, not the reasoning chain.
- *“What if the two-state model never learns to compare?”* Then the test reports a shortcut, which is a result in itself. A positive-control model that is built to compare shows the test can detect real computation.

---

## Glossary

- **Latent reasoning:** intermediate thoughts as vectors rather than words.
- **Intermediate variable c:** the fact the answer depends on, known from the data.
- **Shortcut:** a cheaper function that agrees with the true rule on most training data.
- **Probe:** a small classifier that reads a variable out of a state. It shows presence, not use.
- **Intervention, do(·):** setting a variable by hand and measuring the downstream effect.
- **Twin, counterfactual pair:** two inputs that differ only in c.
- **Interchange intervention:** replacing a state with the corresponding state from a twin's run.
- **IIA:** the fraction of twin swaps that move the answer to the twin's correct answer.
- **Carrier, placeholder, inert:** chains that hold the answer without being used, extra positions without content, and chains with no effect (Qiu et al., 2026).
- **Two clocks:** the reasoning index k (which thought) and the denoising index t (how far along it).
- **Commitment step t\*:** the denoising step after which a swapped-in fact sticks.

## References

- Hao et al. 2024. *Training large language models to reason in a continuous latent space* (Coconut). [arXiv 2412.06769](https://www.alphaxiv.org/abs/2412.06769)
- Kang et al. 2026. *Uni-LaDiR: latent diffusion unifies multimodal reasoning.* [arXiv 2609.19878](https://www.alphaxiv.org/abs/2609.19878)
- Kang et al. 2026. *LaDi-RL.* [arXiv 2602.01705](https://www.alphaxiv.org/abs/2602.01705)
- Zhang et al. 2025. *Do latent tokens think? A causal and adversarial analysis of chain-of-continuous-thought.* [arXiv 2512.21711](https://www.alphaxiv.org/abs/2512.21711)
- Dilgren & Wiegreffe 2026. *Are latent reasoning models easily interpretable?* [arXiv 2604.04902](https://www.alphaxiv.org/abs/2604.04902)
- Rizvi-Martel et al. 2026. *The illusion of superposition?* [arXiv 2604.06374](https://www.alphaxiv.org/abs/2604.06374)
- Cui et al. 2026. *How do latent reasoning methods perform under weak and strong supervision?* [arXiv 2602.22441](https://www.alphaxiv.org/abs/2602.22441)
- Aswal et al. 2026. *Observable patterns are not explanations: a causal-geometric analysis of latent reasoning models.* [arXiv 2606.12689](https://www.alphaxiv.org/abs/2606.12689)
- Qiu et al. 2026. *Does latent chain-of-thought actually reason? A single, unifying taxonomy for latent reasoning.* [arXiv 2610.21182](https://www.alphaxiv.org/abs/2610.21182)
- Engels et al. 2026. *How transparent is DiffusionGemma?* [arXiv 2606.20560](https://www.alphaxiv.org/abs/2606.20560)
- Geiger et al. 2023. *Causal abstraction: a theoretical foundation for mechanistic interpretability.* [arXiv 2301.04709](https://www.alphaxiv.org/abs/2301.04709)
- Zhang & Nanda 2023. *Towards best practices of activation patching in language models.* [arXiv 2309.16042](https://www.alphaxiv.org/abs/2309.16042)
- Turpin et al. 2023. *Language models don't always say what they think.* [arXiv 2305.04388](https://www.alphaxiv.org/abs/2305.04388)
- Lanham et al. 2023. *Measuring faithfulness in chain-of-thought reasoning.* [arXiv 2307.13702](https://www.alphaxiv.org/abs/2307.13702)
- Elazar et al. 2021. *Amnesic probing: behavioral explanation with amnesic counterfactuals.* TACL 9.
- Ravichander et al. 2021. *Probing the probing paradigm: does probing accuracy entail task relevance?* EACL.
