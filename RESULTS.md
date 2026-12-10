# Results

Measured output of the full run, 2026-12-06. This file is the **numbers**; the
reasoning behind the design choices is in [DESIGN.md](DESIGN.md).

Everything here comes from 54 training runs (3 baseline modes x 3 entropy
coefficients x 3 seeds x 2 success thresholds) plus 9 reference-method runs, each
charged **256,000 oracle calls** — 13.8 million MHCflurry scores for the grid, 16.1
million including the reference runs. All 63 Slurm tasks completed; see
`results/logs/`. The design is drawn in `fig1b_experiment_design`.

Reproduce with:

```bash
source env.sh
sbatch scripts/submit_grid.sbatch        # 54 tasks, ~11 min each, all parallel
sbatch scripts/submit_references.sbatch  # 9 tasks
python scripts/make_figures.py           # figures + results/summary_table.csv
```

## The five findings

**1. The baseline does not buy speed. It buys stability.**

This is the opposite of what the variance-reduction story leads you to expect, and
it is the most interesting result here. Oracle calls to reach a 50% success rate are
flat across all nine cells — 8.1k to 9.3k, with seed spreads that overlap
everything. What separates the modes is what happens *after* convergence: with no
baseline the policy peaks near 0.83 mean reward and then **decays to 0.72**, while
both baselines climb to 0.94–0.95 and stay there. Final success rate: 0.73–0.79
without a baseline, 0.985–1.000 with one.

**2. The textbook "a baseline reduces gradient variance" does NOT hold here once the
measurement is made scale-free.**

The raw numbers look like a textbook confirmation, and they are misleading:

| baseline | raw tr(Σ) | mean per-episode ‖g‖ | **scale-free** tr(Σ)/(mean‖g‖)² |
| --- | --- | --- | --- |
| none | 166 – 218 | 10.05 | **1.44 – 2.03** |
| moving average | 1.67 – 10.8 | 0.862 | **2.73 – 3.13** |
| learned value | 1.78 – 15.6 | 0.944 | **2.49 – 2.75** |

Raw tr(Σ) is **scale-dependent**: it grows with the size of the gradients. With
`none` the advantage is never centred — terminal rewards lie in [0,1] and average
~0.9 at convergence — so its gradients are 11.7x longer. Squaring that gives ~136x,
which fully accounts for the ~101x raw gap.

Divide tr(Σ) by the mean per-episode gradient norm squared, which is invariant to
rescaling every gradient by any constant, and the ordering **reverses**: `none` is
*less* noisy per unit gradient size, by about 0.65x. The baseline is not reducing
relative noise. It is shrinking the gradients.

So what does make `none` fail? Not variance — the estimator itself. With `b = 0`
every advantage is `R ≥ 0`, so every update can only ever *increase* the probability
of whatever was sampled. The policy can never push a mediocre action down, only
reinforce good and mediocre alike, and over a long run it drifts. That is a fact
about the estimator, not an inference: it follows from the reward being
non-negative.

This is the project's least obvious result, and it only exists because the
measurement was questioned rather than reported. **Do not put "the baseline reduces
gradient variance 100x" on a slide.**

The learned critic does **not** beat a scalar moving average by enough to matter on
any of these metrics — worth saying out loud, because the cheaper method wins on
cost-effectiveness.

**3. REINFORCE beats both reference methods at an equal budget, decisively.**

| method | successes per 1000 oracle calls (0.75) | at 0.9 |
| --- | --- | --- |
| greedy hill-climbing | 2.4 | 2.0 |
| best-of-N random search | 13.9 | 6.3 |
| uniform random 9-mers | 15.0 | 7.6 |
| **REINFORCE, best cell** | **288** | **265** |

About **21x random search and 120x greedy**. Greedy reaches a 96.5% per-peptide
success rate but spends **408 oracle calls per peptide**, because all 171 neighbours
must be scored before one can be chosen. Comparing its success *rate* against the
policy's would be a category error; successes per 1000 calls is the comparison that
charges both methods honestly.

Note that random mutation is not in this table as a competitor. It is provably
stationary on the uniform distribution it starts from, so it measures the
environment, not a method.

**4. The policy recovered the real HLA-A\*02:01 anchor motif.**

Across 5,220 successful peptides: **P2 is 43% M and 41% L**, **P9 is 86% V** — the
canonical B-pocket and F-pocket anchors. Nothing in the reward told the policy that
positions 2 and 9 were special; it inferred that from the oracle alone.

The concentration is itself biologically right: the anchors are the constrained
positions while the non-anchor positions stay variable.

⚠️ **An earlier version of this file said the Hamming numbers (5.4–7.5 out of 9)
showed the policy was not mode-collapsed. That inference was wrong**, and the
supplemental study below shows why: those numbers are dominated by the diversity
of the *start states*, not of the policy. See "Diversity, re-measured".

**5. A held-out predictor confirms the policy is not overfit to MHCflurry — but it
is not evidence of binding.**

All 784 peptides from the comparison set were re-scored with **NetMHCpan-4.1**, a
predictor that was never in the training loop, submitted by hand to the DTU web
service. **79.7% of `best_policy` peptides clear NetMHCpan's own strong-binder
threshold** (%Rank_EL < 0.5) against **1.5% of random controls**. The two predictors
agree at Spearman **rho = +0.896** pooled, and — the part that matters — at
**+0.802 within the `best_policy` group alone**, so the agreement is not an artifact
of the control group pulling the correlation up.

| group | MHCflurry mean | NetMHCpan median %Rank_EL | NetMHCpan strong binders | within-group rho |
| --- | --- | --- | --- | --- |
| `best_policy` | 0.9486 | 0.087 | 79.7% | +0.802 |
| `greedy` | 0.8840 | 0.493 | 50.5% | +0.762 |
| `worst_policy` | 0.7398 | 0.417 | 55.7% | +0.801 |
| `random_control` | 0.0485 | 49.25 | 1.5% | +0.676 |

This rules out the policy having exploited MHCflurry-specific artifacts to any degree
a second predictor can detect. It does **not** establish binding: NetMHCpan-4.1 and
MHCflurry 2.x are trained largely on overlapping IEDB mass-spec data, so agreement is
weak evidence by construction — it excludes parochial overfitting to one model, not
shared bias in the field's training corpus.

The one ordering the two predictors disagree on is instructive. MHCflurry rates
`greedy`'s peptides above the worst policy cell's (0.8840 vs 0.7398); NetMHCpan
reverses it (median %Rank_EL 0.493 vs 0.417, strong-binder fraction 50.5% vs 55.7%).
That is the expected direction: greedy hill-climbs directly on MHCflurry's score,
scoring all 171 neighbours per step, so it is the most predictor-overfit method in
the comparison and has the most to lose under a different predictor.

Artifacts: `results/second_oracle/netmhcpan-4.1_raw.txt` (raw web output),
`results/second_oracle/comparison_netmhcpan-4.1.csv`, figure `figS9`.

## Entropy bonus

Smaller effect than the baseline, in the expected direction. Entropy 0.05 holds
diversity at ~6.9 Hamming where entropy 0 decays to ~5.5, and it costs a modest rise
in gradient variance (1.7 -> 10.8 for moving average). It slightly *improves*
successes per 1000 calls (264 -> 288), so on this problem the diversity is close to
free.

Both supplemental studies below sharpen this. The effect of β is real but was
measured over too narrow a range to see its shape, and the diversity it buys is
much larger than the Hamming numbers above suggest — because those numbers were
mostly not measuring the policy.

## The 0.9 robustness arm

Every finding above survives the stricter threshold, and the baseline's advantage
**widens**: without a baseline, final success falls to 0.554–0.680 at 0.9 (against
0.726–0.794 at 0.75), while the baselines hold 0.938–1.000. The harder the problem,
the more the baseline matters.

This arm cost no extra compute. The budget is fixed in oracle *calls*, so a stricter
bar only means episodes early-stop less often — the same 256k calls buy fewer,
longer episodes.

## Supplemental studies

Two questions the headline grid could not answer. Both come from a separate
45-cell run (5 β × 3 baselines × 3 seeds, threshold 0.75) in
`results/entropy_sweep/`, which also saves policy weights; the diversity numbers
come from `results/diversity_check/`, measured from those weights. The published 54 runs are untouched.

### β, extended outward — `fig6_entropy_dose_response.png`

The published grid swept β ∈ {0, 0.01, 0.05} and found a "small effect". That is a
statement about the range, not about β. Extending to 0.1 and 0.3:

| β | 0 | 0.01 | 0.05 | 0.1 | 0.3 |
| --- | --- | --- | --- | --- | --- |
| final policy entropy (moving avg) | 0.12 | 0.24 | 1.35 | 2.70 | 3.87 |
| successes / 1000 calls (moving avg) | 268 | 255 | **289** | 237 | 169 |
| final success rate (moving avg) | 0.995 | 0.990 | 0.995 | 0.906 | 0.714 |

β behaves as advertised: entropy rises monotonically toward the 5.141 ceiling, and
past 0.05 the entropy term starts to dominate the return term and performance
degrades. **The response has an interior optimum at β = 0.05, and it is the optimum
under all three baseline modes.** The published range happened to bracket it — luck
worth stating rather than hiding.

### Diversity, re-measured — `fig8_fixed_start_diversity.png`

The diversity logged during training pools 64 episodes that each began at an
*independent* uniform 9-mer. Independent random 9-mers are already 8.55 Hamming
apart, so a batch of endpoints inherits spread it did not earn. Holding the start
state fixed and running 64 episodes from it removes that inheritance: whatever
spread remains is the policy's own.

Mean pairwise Hamming, moving-average baseline:

| β | 0 | 0.01 | 0.05 | 0.1 | 0.3 |
| --- | --- | --- | --- | --- | --- |
| **same start state** | **0.10** | **0.23** | 2.26 | 3.62 | 4.49 |
| pooled over 8 starts | 4.69 | 4.90 | 6.37 | 7.21 | 7.65 |
| starts collapsing to ONE endpoint (of 8) | **5.3** | **4.0** | 0 | 0 | 0 |

At β ≤ 0.01 the within-start number is essentially zero. Checked directly on
`moving_avg_e0_s0`: **seven of the eight probe starts return a single peptide
across all 64 episodes** — from `GGRISEFMS`, 64 of 64 episodes give `YLRISIFMV`.
The eighth start yields two distinct endpoints. The converged policy is a
near-deterministic map from start state to endpoint.

At β ≥ 0.05 *no* start collapses, under any baseline or seed.

So the honest statement is the opposite of the old one: **at low β the policy *is*
mode-collapsed in the conditional sense, and the training log could not see it.**
Only at β ≥ 0.05 does real policy stochasticity appear. This does not touch findings
1–3, which are about reward and sample efficiency, and it strengthens the case for
β = 0.05 — which now buys genuine diversity rather than apparent diversity.

Note that `unique_fraction` is identical within-start and pooled, because endpoints
from different starts are essentially always distinct. It is Hamming distance, not
uniqueness, that the pooling inflates — worth knowing before quoting either.

**A measurement detail that mattered.** MHCflurry scores using torch, drawing from
the same global generator the policy samples actions from, and it initialises
lazily on first use. The probe therefore returned different peptides on a cold
oracle than on a warm one, which would have made "64 of 64 agree" an artefact of
call ordering. `rollout_from_start` now saves and restores the torch RNG state
around each scoring step, so the policy's stream is unaffected by the oracle. The
numbers above are from after that fix and reproduce exactly on re-run; they differ
from the pre-fix values by at most 0.1 Hamming, and no conclusion changed.
Regression test: `tests/test_fixed_start.py::test_rollouts_ignore_rng_the_oracle_consumes`.

## Caveats to state out loud

- **Every number here is MHCflurry's opinion**, not a binding measurement. The
  success threshold of 0.75 is cleared by 1.505% of random 9-mers (0.755% at 0.9),
  measured on 20,000 samples — that is the bar's real difficulty.
- **The second oracle is not independent evidence of binding.** The NetMHCpan-4.1
  cross-check was run (finding 5) and it clears the narrow question — the policy did
  not overfit to MHCflurry's idiosyncrasies. It cannot clear the broad one: both
  predictors are trained largely on the same IEDB mass-spec data, so they can share a
  bias that neither reveals. Nothing here is a binding measurement.
- **Learning rate was fixed on the training oracle only**, from a pilot over
  {3e-4, 1e-3, 3e-3} extended upward to {6e-3, 1e-2, 3e-2}. 3e-3 was chosen over the
  marginally faster 6e-3/1e-2 because those drive policy entropy to 0.50 and 0.19
  respectively — the optimizer alone would then be collapsing the policy, confounding
  the entropy ablation. See `results/pilot_lr.csv`.
- **Three seeds.** Spreads are reported as min-max or sd throughout, and some cells
  (notably learned value at 0.9) have wide spread on calls-to-75%.
- **Diversity metrics measured across different start states do not measure the
  policy.** This caught us once (see "Diversity, re-measured"); any future diversity
  claim here should be made from a fixed start state.

## Figures

In `results/figures/`, each at both thresholds (`_t0.75` / `_t0.9`):

| file | shows |
| --- | --- |
| `fig3_learning_curves` | mean reward vs oracle calls — the stability finding |
| `fig2_budget_honest` | successes/1000 calls vs the reference methods (log scale) |
| `fig4_calls_to_75pct` | sample efficiency by cell — the flat result (50% target: `figS1`) |
| `fig5a_grad_variance_raw` | raw tr(Σ) — scale-dependent, and misleading on its own |
| `fig5b_grad_variance_scalefree` | tr(Σ)/(mean‖g‖)² — the ordering reverses. Show with fig5a or not at all |
| `fig7_pooled_diversity` | the POOLED metric, confounded by start states — read with fig8 |
| `fig9_anchor_motif` | P2/P9 frequencies vs the known anchors |

Walkthrough and supplemental figures (single versions, not per-threshold):

| file | shows |
| --- | --- |
| `fig1b_experiment_design` | the factorial design and its oracle-call budget, at a glance |
| `walkthrough/walkthrough_forward_pass` | one forward pass with real activations — the Level 3 walkthrough |
| `walkthrough/walkthrough_episode_trace` | one episode end to end, with the credit-assignment arithmetic |
| `fig6_entropy_dose_response` | β extended to 0.1 and 0.3 — the interior optimum |
| `fig8_fixed_start_diversity` | same-start-state diversity — the correction above |
| `figS9_second_oracle_netmhcpan-4.1` | MHCflurry vs NetMHCpan-4.1 per group — the held-out-predictor check |

Full per-cell numbers: `results/summary_table.csv`. Per-update logs:
`results/runs/<cell>.csv`. Peptides from the last 10 batches of every run:
`results/runs/<cell>_peptides.csv`.
## Full tables

Mean over 3 seeds, ± sd. Generated by `scripts/make_figures.py`.

### Grid, threshold 0.75

| baseline | entropy | calls to 50% | calls to 75% | final success | grad var (median) | succ/1k (batch) |
| --- | --- | --- | --- | --- | --- | --- |
| no baseline | 0 | 8515 ± 938 | 11859 ± 1124 | 0.794 ± 0.044 | 166 | 256 |
| no baseline | 0.01 | 8673 ± 842 | 11340 ± 1296 | 0.741 ± 0.076 | 190 | 233 |
| no baseline | 0.05 | 9026 ± 1533 | 11064 ± 1555 | 0.726 ± 0.056 | 218 | 208 |
| moving average | 0 | 8078 ± 662 | 10764 ± 1414 | 0.992 ± 0.010 | 1.67 | 267 |
| moving average | 0.01 | 8422 ± 373 | 11006 ± 1516 | 0.985 ± 0.023 | 1.85 | 264 |
| moving average | 0.05 | 8932 ± 795 | 10911 ± 1762 | 0.993 ± 0.002 | 10.8 | 288 |
| learned value | 0 | 9095 ± 1561 | 12868 ± 1737 | 1.000 ± 0.000 | 1.78 | 270 |
| learned value | 0.01 | 9131 ± 1563 | 13715 ± 2930 | 0.999 ± 0.002 | 2.08 | 256 |
| learned value | 0.05 | 9288 ± 1979 | 13383 ± 1491 | 0.990 ± 0.008 | 15.6 | 288 |

### Grid, threshold 0.9

| baseline | entropy | calls to 50% | calls to 75% | final success | grad var (median) | succ/1k (batch) |
| --- | --- | --- | --- | --- | --- | --- |
| no baseline | 0 | 11494 ± 691 | 16269 ± 3708 | 0.657 ± 0.073 | 171 | 189 |
| no baseline | 0.01 | 10723 ± 2471 | 15781 ± 4133 | 0.680 ± 0.094 | 213 | 185 |
| no baseline | 0.05 | 11382 ± 2363 | 14668 ± 1907 | 0.554 ± 0.086 | 272 | 141 |
| moving average | 0 | 11013 ± 709 | 14967 ± 3410 | 0.996 ± 0.005 | 0.42 | 242 |
| moving average | 0.01 | 10474 ± 2061 | 13438 ± 1464 | 1.000 ± 0.000 | 0.453 | 248 |
| moving average | 0.05 | 11430 ± 1707 | 14243 ± 919 | 0.965 ± 0.005 | 12.1 | 265 |
| learned value | 0 | 12936 ± 1075 | 23998 ± 15263 | 0.938 ± 0.074 | 1.08 | 240 |
| learned value | 0.01 | 12965 ± 1043 | 19275 ± 7544 | 0.980 ± 0.015 | 1.45 | 245 |
| learned value | 0.05 | 12537 ± 1152 | 15784 ± 2559 | 0.957 ± 0.010 | 13.6 | 258 |

### Reference methods, equal budget

| method | threshold | peptides | calls/peptide | mean score | success | succ/1k | Hamming |
| --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 0.75 | 627 | 408.1 | 0.8908 | 0.965 | 2.4 | 8.10 |
| greedy | 0.9 | 538 | 475.8 | 0.9342 | 0.933 | 2.0 | 8.04 |
| random_search | 0.75 | 256000 | 1.0 | 0.0456 | 0.014 | 13.9 | 8.55 |
| random_search | 0.9 | 256000 | 1.0 | 0.0456 | 0.006 | 6.3 | 8.55 |
