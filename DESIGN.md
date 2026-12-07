# Design decisions

## Abstract

Peptides presented on class I MHC are what cytotoxic T cells actually see, so designing 9-mers that
a given allele will present is a standing problem in vaccine and immunotherapy design; HLA-A\*02:01
is the best-characterised human allele and the natural testbed. Following PepPPO (Chen et al.,
*Bioinformatics* 2023), we cast peptide optimisation as a mutation MDP — states are 9-mers, actions
substitute one residue, and the terminal reward is a predictor's presentation score — but we ask a
narrower and more sceptical question than that paper does. REINFORCE's two standard
variance-reduction knobs, the baseline and the entropy bonus, are usually adopted on faith, and it is
not obvious that *any* policy-gradient method beats plain search on a problem where the reward is a
cheap differentiable-free oracle that can simply be queried many times. We therefore ablate three
baseline modes (none, moving average, learned value) against three entropy coefficients over three
seeds, at a **fixed oracle-call budget** so that every configuration — and every reference method —
is charged honestly, and we compare against random mutation, best-of-N random search, and greedy
hill-climbing at equal cost. A single pilot configuration (moving average, entropy 0.01, one seed)
already clears the bar decisively: terminal reward rises from the random-9-mer floor of 0.046 to 0.90
and success rate from 1.5% to 97%, reaching **328 successes per 1000 oracle calls against random
sampling's 15** (22×, or 10× when the entire run including exploration is charged), with no loss of
diversity. Two caveats shape what comes next: the policy converges by ~25k of its 256k-call budget,
so the ablation will likely saturate and its real signal will lie in sample efficiency and gradient
variance rather than final success rate; and because MHCflurry and NetMHCpan share much of their
mass-spec training data, none of this is evidence that the peptides bind in a lab.

---

Every non-obvious choice in this project, with the argument for it and where it lives in code.
Decisions marked **[Q]** are ones an instructor is likely to probe; **[Bio]** are ones a protein
engineer would care about. Read with `README.md` (what the thing does) and `SPEC.md` (what was asked).

---

## 1. The reward oracle

**Presentation score, with no flanking sequence.** **[Q][Bio]**
MHCflurry's presentation score is a logistic regression over (affinity percentile, antigen-processing
score). MHCflurry ships *two* such regressions and *two* processing predictors — one pair trained
with N/C flanks, one without. Passing no flanks selects the `without_flanks` pair, so this is a model
trained for exactly our case, not a degraded fallback. We verified the weights differ
(`without_flanks`: intercept −6.976, affinity 11.603, processing 3.389).
*Why no flanks:* we mutate free peptides with no parent protein, so there is no flank to supply.
Flanks do carry real signal — `NLVPMVATV` scores 0.900 bare and 0.965 in a poly-A context — but the
choice is identical across every method we compare, so it cannot favour one.
*How:* `pep_reinforce/oracle.py` → `MHCflurryOracle`.

**One oracle call = one peptide scored.** **[Q]**
*Why:* this is the unit greedy hill-climbing is expensive in (9 positions × 19 substitutions = 171
peptides per step). Any other unit lets greedy hide its cost. Every method in the project is compared
on this axis. *How:* `Oracle.score` charges `len(peptides)`; `Oracle.budget` raises
`OracleBudgetExceeded`.

**The memo cache is off by default.**
*Why:* caching makes "oracle calls" ambiguous, and it helps greedy — which re-scores the same
neighbours constantly — far more than REINFORCE. Leaving it off keeps budgets comparable.

**Reward is skewed, not just low.** **[Bio]**
Random 9-mers: mean 0.046 but median 0.0075. Mean terminal reward is therefore a *tail statistic*
and is always reported beside the success rate. 1.48% of random 9-mers already clear 0.75, which is
itself a comment on how permissive the predictor is at this threshold.

**MHCflurry runs in float32.**
A peptide's score moves by ~1e-8 depending on what else shares its batch. Consequence: reproducibility
claims in this project belong to the *policy RNG*, never to oracle bits. Pinned in
`tests/test_oracle_mhcflurry.py` with `ORACLE_TOL = 1e-6`.

**Model release pinned to 2.3.0, cached inside the repo.**
*Why:* compute nodes have no internet, and an unpinned re-fetch could silently change weights between
runs. `env.sh` exports `MHCFLURRY_DOWNLOADS_DIR`; verified to load with the network blocked.

---

## 2. The MDP

**State = the 9-mer plus the step count.** **[Q]**
*Why include the step count:* with γ = 1, a terminal-only reward and a fixed horizon, "how many
mutations remain" changes the optimal action — without it the policy is not Markov. Fed as a one-hot
vector. The allele is fixed, so it is not in the state. *How:* `policy.py` → `encode`.

**Action = (position, new amino acid), current amino acid masked.** **[Q]**
Masked logits are set to `-inf`, so a no-op substitution has probability *exactly* zero, not merely
small. 171 legal actions. *Why mask:* an unmasked policy can waste its mutation budget on no-ops.
*How:* `MutationEnv.action_mask` (`env.py`), applied in `FactorizedPolicy.distributions`.

**Terminal-only reward, γ = 1.** **[Q]**
*Why:* intermediate peptides have no independent value — only the final candidate is a deliverable.
This buys honesty (one oracle call per episode in principle) at the cost of hard credit assignment:
all five actions share the blame for the final score.

**Early stopping at 0.75 is ON, and it costs ~5× the oracle calls.** **[Q]**
SPEC.md asked for early stopping *and* "an early stop costs one oracle call" — those are
contradictory, since deciding to stop at step *t* requires scoring at step *t*. **The spec had the
cost backwards: early stopping is the expensive option, not the cheap one.**
*Why keep it anyway:* (a) it lets the agent *commit* to a win instead of being forced to keep
mutating a good peptide, and (b) because a successful episode then ends early, "oracle calls to reach
a fixed success rate" becomes a real sample-efficiency metric rather than a restatement of the
episode count. Measured: episode length falls to ~2.9 as the policy learns, so it pays for itself.
*Two consequences that must be stated on any slide:* episode length becomes policy-dependent (so
**compare at equal calls, never equal updates**), and the terminal reward is *truncated* — an episode
stops at the first peptide over 0.75, not the best it might have reached, which biases mean reward
*down* while pushing success rate *up*. Every method compared must share the stopping rule.

**The forced-mutation landscape, measured.** **[Bio]**
On 100 random peptides scoring >0.75: one *uniformly random* mutation costs 0.23 presentation score —
but **55.8% of all 171 legal mutations keep the peptide above 0.75** (median 96 of 171), every peptide
had ≥10 safe options, and the *best* single mutation gains +0.10. Biologically this says the
neighbourhood of a good A\*02:01 binder is broad and largely neutral — consistent with anchor
positions (P2, P9) dominating and the middle positions being tolerant. Practically it says the
forced-mutation treadmill threatens a *random* policy far more than a trained one.

**Uniform random 9-mer start states**, with `start_peptides=` to swap in real proteome 9-mers later.
**Batched lockstep episodes** so all peptides needing a score at a step go out in one MHCflurry call
— this is why a run takes 7 minutes rather than hours.

---

## 3. The algorithm

**REINFORCE hand-written; numerics delegated.** **[Q]**
*Why not a library:* the nearest library REINFORCE (Tianshou `PGPolicy`) has **no baseline switch and
no entropy bonus** — precisely the two things we ablate — so it supplies only the `none`/`0.0` cell of
our grid. Our masked factorized action space and batched oracle would also each need custom code.
*How we honour the "don't implement RL yourself" advice anyway:* all sampling, log-probs and entropy
come from `torch.distributions.Categorical`, the optimizer is torch Adam, and the estimator is pinned
by tests (including SPEC's: `none` and `moving_avg` must agree in expectation).

**Factorized policy; amino-acid head read at the chosen position.**
One forward pass gives a `(9, 20)` head; we index the row of the sampled position. That satisfies
"conditioned on the position" without a second pass.

**MLP, not BiLSTM.** Peptides are fixed-length 9-mers, so there is no variable-length structure a
recurrent net would buy. 62k parameters, 6.3 ms/update measured.

**The value net is a separate network, not a head on the policy trunk.** **[Q]**
*Why:* a shared trunk would let critic learning reshape the policy's features, confounding the very
baseline ablation we are running.

**Advantages are NOT normalized.** **[Q]** — *the most important methodological decision here.*
Standardizing advantages subtracts the batch mean, and **subtracting a mean *is* a baseline**. It
would make `baseline=none` behave like `moving_avg` and erase the effect the whole project measures.
So we use raw `R − b`.

**`moving_avg` EMA is initialized to the first batch mean, not zero.**
*Why:* a zero init makes every early advantage positive, biasing the first updates upward.

**`baseline=none` means `b = 0`, so the advantage is always ≥ 0** — the gradient can only ever *raise*
the probability of actions that were taken. This is the high-variance failure mode the ablation is
designed to expose, not a bug.

**Entropy** = H(position) + H(amino acid | chosen position), averaged over the state-steps that
actually happened.

**Gradient variance = total variance of per-episode gradient *vectors*,** `(1/B) Σ‖gᵢ − ḡ‖²`. **[Q]**
*Why this definition:* SPEC.md offered "variance of the per-episode gradient norm or of the gradient
estimate" — the variance of a *norm* is not gradient variance. *How:* retain the batch graph, take one
`autograd.grad` per episode, every 5 updates (~73 ms, affordable because the oracle is 97% of runtime).

**Runs stop when one more update *could* overrun the budget**, so no run aborts mid-update and every
logged row is a complete batch.

---

## 4. The experiment

**Budget: 256,000 oracle calls per run**, 64 episodes per update, 27 runs in parallel on Slurm (~7 min
wall). The oracle is ~97% of runtime, so the budget is a statistical choice, not a compute one.

**Random mutation is a non-baseline, and we keep it anyway.** **[Q]**
At any T it is statistically identical to not mutating at all (mean 0.0465 vs 0.0462). That is
*correct*: uniform random substitution is a random walk whose stationary distribution is the uniform
distribution over 9-mers, which is where episodes start. It is a check that the environment does
nothing accidentally helpful.

**Random search is the real competitor, and it is not in SPEC.md.** **[Q]**
The honest "does RL help" test is best-of-N random sampling at equal calls: **15 successes per 1000
oracle calls**. Current result — converged policy **328/1k** (22×), and **149/1k** (10×) even charging
the entire run including exploration.

**Greedy is compared as a distribution over random restarts**, not as one peptide. It costs 171 calls
per step regardless of outcome (the neighbours must be scored to choose), so at 256k it gets a few
hundred restarts. Comparing one greedy peptide against ~800 REINFORCE peptides would be a category
error.

**Saturation risk, and the metric that answers it.** **[Q]**
The policy reaches 97% success and converges by ~25k calls, but each run gets 256k. All nine configs
will likely saturate, so **final success rate will show no differences between baseline modes.** The
signal moves to where SPEC.md already points: *oracle calls to reach a fixed success rate*, and
gradient variance. Those are the headline figures, not final success.

**Diversity is reported as a fraction, not a count** (counts scale with sample size), plus mean
pairwise Hamming distance. Current run: unique 1.000, Hamming 6.58 — the high mean is not one
repeated peptide.

**Nothing is tuned on the held-out oracle.** The learning-rate pilot uses the training oracle only.

---

## 5. What we will not claim **[Bio]**

- **Not that these peptides bind in a lab.** MHCflurry and NetMHCpan-4.1 are trained largely on
  overlapping mass-spec data, so agreement between them is weak evidence of reality.
- **There is no genuinely independent free second oracle.** MHCflurry's own affinity head shares
  submodels and training data with the presentation score, so it cannot test reward exploitation.
  This is why the **anchor-motif check** (P2 frequencies vs L/M, P9 vs V/L) is promoted above the
  NetMHCpan check: it is free, needs no web server, and directly asks whether the policy found real
  A\*02:01 biology or a predictor artifact.
- **A high score is a predictor score.** 1.48% of *random* 9-mers clear 0.75, which bounds how
  impressed anyone should be by the threshold itself.

---

## 6. Likely Q&A, compressed

| Question | One-line answer |
| --- | --- |
| Why RL here? | Because a search baseline might match it — and we measured: 328 vs 15 successes/1k calls at equal budget. |
| Why REINFORCE over PPO? | The question is what the baseline and entropy bonus *do*; PPO's clipping and GAE would confound both. SPEC scope. |
| Why a baseline at all? | `none` gives advantage ≥ 0, so gradients only ever push taken actions up — variance, no contrast. Measured by gradient variance. |
| Why an entropy bonus? | 171 actions and a terminal-only reward invite premature collapse onto one motif; diversity metrics test whether it happens. |
| Why terminal reward only? | Intermediate peptides aren't deliverables, and it keeps oracle accounting honest. Cost: hard credit assignment. |
| Why a second oracle? | To test reward-model exploitation — but no free oracle is independent, so the motif check carries this. |
| Limits of predictor scores? | Overlapping training data, no lab validation, and a permissive threshold. |

---

## 7. Pending edits

*(Decisions that discussion reveals need changing get appended here, with the reason, before any code
moves.)*

- None yet.
