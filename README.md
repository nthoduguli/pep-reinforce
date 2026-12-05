# pep-reinforce

REINFORCE on a peptide mutation MDP for HLA-A\*02:01 9-mers, with MHCflurry 2.x as the reward oracle.
Course project for MIT 6.7920. See [SPEC.md](SPEC.md) for the full build spec.

**Question:** how much do the REINFORCE baseline and the entropy bonus matter here, and does the
learned policy generalize to a predictor it never trained against?

## Status

| Build step | State |
| --- | --- |
| 1. `setup.sh` + oracle smoke test | done |
| 2. Mutation environment + random-mutation baseline | done |
| 3. REINFORCE, `moving_avg` baseline | not started |
| 4. Other baseline modes, entropy switch, logging | not started |
| 5. Greedy baseline, full grid | not started |
| 6. Figures, second-oracle check | not started |

## Setup

Run this **on a login node** — it needs internet for pip and the model download:

```bash
bash setup.sh
```

Then, in any shell (login or compute node):

```bash
source env.sh
```

`env.sh` points `MHCFLURRY_DOWNLOADS_DIR` at `./mhcflurry-models` inside the repo, so compute nodes
with no internet never try to download at import time. It also pins `OMP_NUM_THREADS=1`, since one
oracle call scores at most a few dozen 9-mers and thread contention costs more than it saves.

```bash
python -m pep_reinforce.smoke_test     # scores known epitopes, checks the oracle
python -m pytest tests/ -q             # 23 tests, ~20 s
python scripts/run_baselines.py        # reference methods -> results/baselines.csv
```

## The MDP

- **State** — a 9-mer as indices 0..19, plus the step count. The allele is fixed, so it is not in the state.
- **Action** — `(position, new amino acid)`, with the amino acid already at that position masked out,
  so 9 x 19 = 171 legal actions.
- **Transition** — deterministic: apply the substitution.
- **Initial state** — a uniformly random 9-mer. `MutationEnv(start_peptides=[...])` swaps in a pool
  (e.g. real proteome 9-mers) without touching anything else.
- **Reward** — 0 at every step except the terminal one, where it is the MHCflurry presentation score
  of the final peptide. `gamma = 1`.
- **Termination** — after `n_steps` mutations (default 5). See *early stopping* below.

## The oracle

`MHCflurryOracle` wraps `Class1PresentationPredictor` for one allele and returns the
**presentation score** in [0, 1], with **no flanking sequence**.

This works, and it is not a degraded path. The presentation score is a logistic regression over
(affinity percentile, antigen-processing score), and MHCflurry ships *two* of those regressions
alongside *two* processing predictors — one pair trained with N/C flanks, one pair trained without.
Passing no flanks selects the `without_flanks` pair, which is a model trained for exactly this case:

```
                intercept  affinity_score  processing_score
without_flanks   -6.97600       11.603340          3.388554
with_flanks      -7.20294       11.426708          4.025857
```

The reward is therefore "probability this peptide is presented by HLA-A\*02:01, judged from the
peptide alone". Flanks would add real information — `NLVPMVATV` scores 0.900 bare and 0.965 inside a
poly-A context — but since we mutate peptides with no parent protein, there is no flank to supply,
and the no-flank model is the right one. The choice is consistent across every method we compare.

Sanity check, scored bare:

| Peptide | Score | |
| --- | --- | --- |
| YLLEMLWRL | 0.996 | EBV LMP1 |
| NLVPMVATV | 0.900 | CMV pp65 |
| GILGFVFTL | 0.850 | influenza A M1 58–66 |
| GLCTLVAML | 0.640 | EBV BMLF1 |
| KKKKKKKKK | 0.003 | |

Two caveats. MHCflurry runs in **float32**, so a peptide's score moves by ~1e-8 depending on what
else is in its batch; reproducibility claims belong to the policy RNG, not to oracle bits. And
MHCflurry supports 8–15mers — restricting to 9-mers is this project's choice, not a model limit.

### Counting oracle calls

**One oracle call = one peptide scored.** Every method is compared at an equal number of these,
because that is the unit greedy hill-climbing is expensive in (171 peptides per step). `Oracle`
tracks `n_calls` and accepts a hard `budget` that raises `OracleBudgetExceeded` when passed.

A memo cache exists (`cache=True`) but is **off by default**: it would make "oracle calls" ambiguous
and it helps greedy, which re-scores the same peptides constantly, far more than it helps REINFORCE.

### Early stopping

SPEC.md asks for "terminate early if the score exceeds 0.75" *and* "only score the peptide at
termination, so an early stop costs one oracle call". Those cannot both hold — deciding whether to
stop at step `t` means scoring the peptide at step `t`. So it is an explicit option:

| `early_stop_threshold` | Behaviour | Cost |
| --- | --- | --- |
| `None` (default) | score only at `t = n_steps` | exactly 1 call/episode |
| `float` | score after every mutation | up to `n_steps` calls/episode |

The default is the cheap one. `success_threshold=0.75` is reporting-only and never changes dynamics.

## Where we start from: the feedback-free references

2000 episodes x 3 seeds, uniformly random start states, MHCflurry presentation score
(`results/baselines.csv`):

| Method | T | Mean score | Success rate (>0.75) |
| --- | --- | --- | --- |
| random start (no mutations) | — | 0.0462 ± 0.0026 | 1.48% ± 0.25% |
| random mutation | 1 | 0.0462 ± 0.0018 | 1.53% ± 0.20% |
| random mutation | 5 | 0.0465 ± 0.0034 | 1.50% ± 0.26% |
| random mutation | 20 | 0.0472 ± 0.0021 | 1.38% ± 0.43% |

Random mutation is **indistinguishable from not mutating at all**, at any T. That is correct, not a
bug: uniform random substitution is a random walk whose stationary distribution is the uniform
distribution over 9-mers, which is where the episodes started. It is a useful check that the
environment is doing nothing accidentally helpful, and it makes the null hypothesis sharp — any
improvement REINFORCE shows is the learning, not the mutation operator.

Two things to carry forward. The score distribution is **very skewed** (mean 0.046, median 0.0075),
so mean terminal reward is a tail statistic and should always be shown next to the success rate.
And random 9-mers clear 0.75 about **1.5%** of the time, so uniform random *sampling* finds roughly
30 binders per 2000 calls for free — that, not the mean score, is the bar to beat.

## Layout

```
setup.sh                 login-node setup: venv, deps, models, smoke test
env.sh                   source this in every shell
requirements.txt         pinned; MHCflurry 2.5.x is PyTorch, no TensorFlow
pep_reinforce/
  oracle.py              MHCflurryOracle, ToyOracle, call counting and budgets
  env.py                 the mutation MDP, batched
  baselines.py           random_start, random_mutation
  metrics.py             success rate, diversity, summary
  smoke_test.py          build step 1 check
scripts/run_baselines.py build step 2 check -> results/baselines.csv
tests/                   23 tests; the MHCflurry ones skip without models
results/                 small CSVs, committed so figures can be rebuilt
```

`ToyOracle` is a deterministic motif-match reward so the environment tests run in 0.1 s without
MHCflurry.
