# Paper outline — Level 1 (shape only)

A scaffold for understanding the project, deepened one layer at a time. **Level 1 is
shape only**: every section gets at most two one-line bullets, no prose. The point is
for you to confirm you follow the skeleton before any detail is added to it.

Companion figures: `results/figures/fig1a_system_diagram.png` (one run) and
`results/figures/fig1b_experiment_design.png` (all 54).

---

## Abstract

- Ablate REINFORCE's two variance-reduction knobs — the baseline and the entropy
  bonus — on a peptide-design MDP, at a fixed oracle-call budget.
- The baseline buys stability, not speed; the policy beats search ~21x; it recovers
  the real HLA-A\*02:01 anchor motif unprompted.

## 1. Background

- MHC class I presentation determines what cytotoxic T cells can see;
  HLA-A\*02:01 is the best-characterised human allele.
- Peptide optimisation can be cast as a mutation MDP (PepPPO, Chen et al. 2023).

## 2. Motivation

- REINFORCE's baseline and entropy bonus are usually adopted on faith rather than
  measured.
- It is not obvious that *any* policy-gradient method beats plain search when the
  reward is a cheap oracle you can simply query many times.

## 3. Methods

- MDP: 9-mer state, 171 legal single substitutions per step, terminal-only reward =
  MHCflurry presentation score.
- 3 baselines x 3 entropy coefficients x 3 seeds x 2 thresholds, every run charged
  the same 256,000 oracle calls.

## 4. Results

- The baseline cuts raw gradient variance ~38x and prevents late-training decay;
  sample efficiency is unchanged. Scale-free, the ordering reverses (fig5a vs fig5b).
- 288 successes per 1000 calls vs 13.9 (random search) and 2.4 (greedy); P2 recovers
  L/M and P9 recovers V.

## 5. Discussion and limitations

- Every number is one predictor's opinion. NetMHCpan-4.1 agrees (figS9), which
  excludes overfitting to MHCflurry but not shared bias: both are trained on
  largely the same IEDB mass-spec data.
- Three seeds, one allele, one peptide length.

## Figures

- Main: system diagram; experiment design; equal-budget comparison; gradient
  variance by baseline mode, raw and scale-free (fig5a/fig5b — never one alone).
- Supplementary: learning curves, calls-to-threshold, diversity, anchor motif, the
  0.9 robustness arm.

---

# Level 2 — Methods, expanded

Each subsection is a paragraph's worth of bullets. The **seven contestable
decisions** are attached to the subsection they belong to, each with the live
alternative and what visibly changes if you flip it. Mark each one.

> Everything else in the project is conventional — a reasonable person wouldn't
> differ. These seven are where your sign-off actually means something.

---

## 3.1 The MDP

- **State**: a 9-mer peptide, 9 integers in 0–19. Start states are drawn uniformly at
  random over all 20⁹ sequences.
- **Action**: one single-residue substitution — a (position, new residue) pair.
- **Legal actions**: 9 positions x 19 residues = 171. Substituting a residue for
  itself is masked out, so the policy cannot waste a step on a no-op.
- **Horizon**: at most 5 mutations.
- **Reward**: 0 at every step except the last. At the last step it is MHCflurry's
  presentation score for HLA-A\*02:01, a number in [0, 1]. γ = 1.

> ### Decision 1 — terminal-only reward, no shaping
> **What we do:** all five actions share the credit for one final score.
> **Alternative:** shape the reward — e.g. give partial credit for placing a
> canonical anchor residue at P2 or P9.
> **If flipped:** credit assignment gets much easier and learning speeds up, but you
> have told the policy the answer. Recovering the anchor motif stops being evidence
> of anything, because you rewarded it directly. Potential-based shaping
> (Ng, Harada & Russell 1999) would preserve the optimal policy, but still forfeits
> the motif result.
> **Status:** considered and declined. ☐ agree ☐ disagree ☐ unsure

> ### Decision 2 — early stopping at the success threshold
> **What we do:** an episode halts the moment its peptide clears 0.75.
> **Alternative:** always run the full 5 steps.
> **If flipped:** episodes cost a predictable 5 oracle calls instead of ~2.9, so the
> budget buys ~40% fewer episodes. But two artifacts disappear: episode length stops
> being policy-dependent, and the terminal reward stops being truncated (you'd see
> what a halted episode *would* have reached). Early stopping is also why logs cannot
> be re-thresholded upward afterwards without bias.
> ☐ agree ☐ disagree ☐ unsure

## 3.2 The oracle and budget accounting

- **One oracle call = one peptide scored.** Not one batched API call — that would
  make a method look cheap purely for batching well.
- **The oracle is consulted at every step, not only the last.** Early stopping needs
  to know the score to decide whether to halt, so each still-active episode is scored
  after every mutation. An episode therefore costs **2.9–4.9 calls**, not 1 — it
  starts near 4.94 (almost always running the full 5 steps) and falls as the policy
  learns to clear the bar sooner. Only the *last* of those scores becomes the reward
  `R`; the earlier ones are spent purely on the stopping decision.
- Every method, learned or not, is charged the same **256,000 calls**.
- The oracle is ~97% of runtime (1.7 ms/peptide vs 6.3 ms per torch update), so the
  budget is a statistical choice, not a compute one.
- The memoisation cache is **off**. A cache hit carries no new information, and with
  it 256k calls would no longer be a fixed quantity of information.

> ### Decision 3 — the success threshold, 0.75
> **What we do:** success = presentation score > 0.75; 1.505% of random 9-mers clear
> it (measured on 20,000 samples).
> **Alternative:** 0.9, where 0.755% clear — about twice the bar.
> **If flipped:** we ran *both*. It costs no extra compute, since the budget is fixed
> in calls. At 0.9 the no-baseline failure gets worse (final success 0.55–0.68 vs
> 0.73–0.79) while baselines hold, so the stricter bar strengthens the main claim.
> The cost is a noisier learning curve, and therefore a noisier
> calls-to-fixed-success-rate — which is the headline metric.
> **Open:** which one leads the deck. ☐ 0.75 ☐ 0.9 ☐ both

## 3.3 Policy architecture

- `nn.Embedding(20, 32)` per position → flatten to 288, concatenated with a one-hot
  step counter → `Linear(→128)` + ReLU → two heads.
- **Position head** → 9 logits. **Residue head** → a 9 x 20 grid, of which only the
  row for the sampled position is read.
- Masked logits are set to `-inf`, so illegal actions have probability exactly 0.
- 62,781 parameters; one update takes 6.3 ms.

> ### Decision 4 — separate value network, not a shared trunk
> **What we do:** the critic is its own network with its own optimizer.
> **Alternative:** one trunk, two heads (policy + value) — the common design.
> **If flipped:** training the critic would change the shared weights, so the
> policy's features would shift because of *critic* learning rather than its own
> gradient. Any difference between `none` and `value` could then be "the baseline
> reduced variance" or "the critic reshaped the trunk", with nothing to separate
> them. Costs: more parameters, slightly slower.
> ☐ agree ☐ disagree ☐ unsure

## 3.4 The estimator and the three baselines

- Loss: `−Σ_t log π(a_t|s_t) · (R − b) − β·H(π)`, with the advantage **detached**.
- `none`: b = 0. `moving_avg`: an EMA of the batch mean return, decay 0.9,
  initialised to the first batch mean. `value`: per-step `R − V(s_t)`.
- **No advantage normalization.** Standardizing by the batch mean *is* a baseline, so
  it would erase the very thing being ablated.

> ### Decision 5 — hand-rolled estimator rather than a library
> **What we do:** the update is written out, guarded by a closed-form test that
> `none` and `moving_avg` agree in expectation on a toy reward.
> **Alternative:** a library implementation (Tianshou's `PGPolicy` is genuinely
> REINFORCE).
> **If flipped:** less code to be wrong — but `PGPolicy` has no baseline switch and
> no entropy bonus, which are precisely the two axes being ablated. All *numerics*
> still come from `torch.distributions` and Adam; only the estimator is ours.
> ☐ agree ☐ disagree ☐ unsure

> ### Decision 6 — learning rate 3e-3
> **What we do:** fixed by a pilot on the training oracle only, over
> {3e-4, 1e-3, 3e-3}, then extended upward to {6e-3, 1e-2, 3e-2} to check the pick
> wasn't at the edge of the swept range.
> **Alternative:** 6e-3 or 1e-2, both *faster* to threshold (6.4k and 5.7k calls vs
> 9.6k).
> **If flipped:** faster convergence, but policy entropy collapses — H falls
> 0.87 → 0.50 → 0.19 across those three rates. At 1e-2 the optimizer alone drives the
> policy near-deterministic, which confounds the entropy ablation. This is a judgment
> call I made rather than one the pilot's stated criterion dictates, so it is the one
> most worth your scrutiny.
> ☐ agree ☐ disagree ☐ unsure

## 3.5 Entropy bonus

- `β·H(π)` added to the objective, with `H = H(position) + H(residue | chosen
  position)`, averaged over the state-steps that actually occurred.
- The sum is an unbiased estimate of the joint entropy over all 171 legal actions
  (max log 171 ≈ 5.14 = log 9 + log 19).
- β is an **independent variable**, not a hyperparameter to tune. The deliverable is
  the shape of the response to β, not its argmax.

## 3.6 Experimental design

- 3 baselines x 3 entropy coefficients x 3 seeds x 2 thresholds = **54 runs**, each
  256,000 calls. 13.8M oracle calls total.
- Learning curves are indexed by **cumulative oracle calls, never update index** —
  early stopping makes episode length policy-dependent, so equal updates are not
  equal cost.
- Headline metric is **calls to reach a fixed success rate**, not final success rate,
  because the policy saturates deep inside the budget.

> ### Decision 7 — min–max bands over 3 seeds, not confidence intervals
> **What we do:** shaded bands show the full observed spread across 3 seeds.
> **Alternative:** ±1 sd, or a bootstrap CI.
> **If flipped:** a CI implies an inferential claim that 3 samples cannot support. An
> sd computed from 3 numbers is barely an estimate. Min–max is the honest statement
> "this is the whole spread we saw" — but it is *not* an error bar and must not be
> described as one.
> ☐ agree ☐ disagree ☐ unsure

## 3.7 Reference methods, at equal budget

- **Random mutation**: T uniform substitutions. Provably stationary on the uniform
  distribution it starts from, so it measures the environment, not a method.
- **Best-of-N random search**: sample and score until the budget is spent.
- **Greedy hill-climbing**: score all 171 neighbours, move to the best. Costs 171
  calls per step *regardless of outcome*, so it is compared as a distribution over
  many random restarts, never as a single peptide.

## 3.8 Measurement

- Gradient variance = `(1/B)Σ‖gᵢ − ḡ‖²`, the trace of the empirical gradient
  covariance, measured every 5 updates via per-episode `autograd.grad`.
- **Reported both raw and scale-free** (divided by the mean per-episode gradient norm
  squared). Raw tr(Σ) grows with gradient *size*, and the uncentred `none` advantage
  makes its gradients 11.7x longer — so the raw comparison answers the wrong
  question. See Results finding 2.
- Diversity: unique fraction and mean pairwise Hamming, logged every update, never
  fed back into the loss.

---

## What comes next

**Level 3**: the worked episode trace — one real peptide, five steps, every
intermediate number — plus the policy-architecture figure.

---

# Level 3 — the worked trace, and how to read the architecture

Level 2 named the design decisions. Level 3 attaches them to **numbers from one
real episode of one real trained policy**, so that every term in
[TERM_SHEET.md](TERM_SHEET.md) has a picture you can point at.

Three artefacts, generated together by `scripts/make_trace.py`:

| artefact | scope | what it is for |
| --- | --- | --- |
| `results/figures/walkthrough/walkthrough_forward_pass.png` | **one step** | the architecture, with the actual activations flowing through it |
| `results/figures/walkthrough/walkthrough_episode_trace.png` | **one episode** | the trajectory, and how one score becomes a gradient for every action |
| [LEVEL3_TRACE.md](LEVEL3_TRACE.md) | both | the same numbers as tables, so anything on a slide can be checked |

The trace shown is cell `moving_avg_e0.05_s0` — seed 0 of the best configuration
(289 successes per 1000 calls averaged over 3 seeds; 287 for this seed, 100%
success). The episode is chosen by a stated rule, not by eye:
scan the eight fixed probe starts in order, take the first episode that is both
successful and at least 3 steps long. A one-step episode is the most flattering
trace and the least instructive, because with one action there is no credit
assignment to show.

## 3.9 What actually moves from step to step

Worth stating plainly, because the figures look like more is flowing than is:

- **Carried between steps:** the peptide, and the step counter. Nothing else.
- **Recomputed from scratch every step:** the embedding, the 294-vector, the 128-d
  hidden `h_t`. The policy is an **MLP with no recurrent state** — it sees each
  state as if for the first time. That is legitimate here precisely because the
  peptide *is* the entire state: the MDP is fully observed and Markov, so history
  carries no information a policy would want.
- **Accumulated outside the network:** the per-step log-probs and entropies, held
  in Python lists and combined only at the end, in the loss. They are gradient
  bookkeeping, not inputs to the next forward pass.

Panel B of the episode trace makes this visible by stacking `h_t` for every step of one
episode: the rows differ *only* because the peptide and the counter did.

## 3.10 Term → picture

Every bracketed tag on the two walkthrough figures is a term-sheet entry. The mapping:

| term sheet term | notation | where to look | what it looks like |
| --- | --- | --- | --- |
| state | `s_t` | forward pass panel 1 | nine letter cells + a one-hot step counter |
| action | `a_t = (p, c)` | forward pass panel 7 | a (position, residue) pair — two numbers, not one |
| action mask | — | forward pass panel 6 | the hatched cells; probability exactly 0, not merely small |
| learned representation | — | forward pass panel 2 | a 9 × 32 heatmap, one row per position |
| shared trunk | `h_t` | forward pass panel 4, episode trace panel B | a 128-wide strip; ReLU, so never negative |
| policy, position head | `π(p \| s_t)` | forward pass panel 5 | nine bars summing to 1 |
| policy, residue head | `π(c \| s_t, p)` | forward pass panel 6 | a 9 × 20 grid, of which one row is read |
| log-prob | `log π_θ(a_t \| s_t)` | forward pass panel 7, episode trace panel C | the sum of two log-probs, because the action is a pair |
| entropy | `H_t` | forward pass panel 7, episode trace panel D | one number per step, against the 5.141 ceiling |
| trajectory | `s_0, a_0, …, s_T` | episode trace panel A | the peptide evolving, one orange cell per step |
| reward | `r_t` | episode trace panel A | zero at every step but the last |
| return | `R` | episode trace panel F | one number, shared by every step (γ = 1) |
| baseline | `b` | episode trace panel F | read from the run's own log, not invented |
| advantage | `A_t = R − b` | episode trace panel F | the **sign** is the whole story |
| per-episode loss | — | episode trace panel F | `−(Σ_t log π_θ)·A − β·H̄` |
| oracle call | — | episode trace panel F | 3 calls for a 3-step episode: one per peptide scored |

### The one thing to take from the trace

In the traced episode `R = 0.9613` — comfortably above the 0.75 success bar — but
`b = 0.9417`, so `A = +0.0197`. A **successful** episode earns an advantage of
almost nothing, because the policy's own average is already that good. "Good" is
relative to the baseline, not to the threshold.

That is also the clearest way to see why `none` fails (Results finding 2): with
`b = 0` the advantage is `R`, the reward is never negative, so *every* episode
pushes its own actions up and nothing is ever pushed down.

---

# Two decisions the supplemental studies raised

These came out of the add-on runs and need the same sign-off as decisions 1–7.

> ### Decision 8 — report β over the extended range, or only the published one
> **What we do:** report β ∈ {0, 0.01, 0.05} as the main grid, and {0.1, 0.3} as a
> supplemental dose-response (`fig6`).
> **Alternative:** fold 0.1 and 0.3 into the main grid, or drop them.
> **If flipped:** the extended range is what converts "small effect" from a
> possible admission of a dead knob into a measured claim — β has an **interior
> optimum at 0.05** under all three baselines, and degrades past it. Folding it in
> makes the main grid 5 × 3 × 3 and the headline table harder to read; dropping it
> leaves the narrow range unjustified.
> ☑ **supplemental** ☐ fold into main grid ☐ drop  — *signed off*

> ⚠️ **Correction (2026-12-06), rationale only — the decision stands.** "interior
> optimum at 0.05 under all three baselines" is wrong: β = 0.05 is best for the
> moving-average and learned-value baselines, but with NO baseline β = 0 is best
> (261.5 vs 207.6 batch successes/1000 calls). fig6's caption now says so. The
> decision is unaffected — the extended range is still what makes the claim
> measurable rather than asserted.

> ### Decision 9 — how to report the diversity correction
> **What we do:** state in Results that the earlier mode-collapse claim was wrong,
> show the fixed-start measurement, and keep the superseded number visible.
> **Alternative:** silently replace the old numbers with the new ones.
> **If flipped:** the correction is the most interesting thing the add-on found —
> at β ≤ 0.01 the policy returns *nearly the same peptide every time* from a given
> start, and the training log could not see it. Presenting the fixed-start numbers
> without saying what they overturned loses the methodological point, which is that
> a diversity metric pooled over different start states does not measure the policy.
> **Note:** this does not touch findings 1–3, and it strengthens the case for
> β = 0.05.
>
> **Signed off, with a reframing:** the correction is *project history*, not a
> result. The write-up takes its claims from the figures directly, not from
> RESULTS.md, so the superseded number does not need to appear in the paper at all.
>
> **What that changes:** every figure must now carry its own caveat, because a
> figure read in isolation is the only thing standing between a correct claim and
> a wrong one. In particular `fig7_pooled_diversity` plots the pooled metric and must say
> so on its face. Tracked below.
> ☑ **state the correction in RESULTS.md as history; write the paper from the
> figures** ☐ quietly replace ☐ unsure

---

## What comes next

**Level 4** (if you want it): the results section written out as claims with the
figure and the number attached to each, so the deck is a selection from it rather
than a separate piece of writing.
