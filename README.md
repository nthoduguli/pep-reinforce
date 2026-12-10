# pep-reinforce

REINFORCE on a peptide mutation MDP for HLA-A\*02:01 9-mers, with MHCflurry 2.x as the reward oracle.
Course project for MIT 6.7920. The write-up is
[docs/pep-reinforce-paper.pdf](docs/pep-reinforce-paper.pdf).

**Question:** how much do the REINFORCE baseline and the entropy bonus matter here, and does the
learned policy generalize to a predictor it never trained against?

Every comparison is made at an **equal oracle-call budget**, never at an equal number of updates.
Early stopping makes episode length policy-dependent, so equal updates are not equal cost.

## Status

| Build step | State |
| --- | --- |
| 1. `setup.sh` + oracle smoke test | done |
| 2. Mutation environment + random-mutation baseline | done |
| 3. REINFORCE, `moving_avg` baseline | done |
| 4. Other baseline modes, entropy switch, logging | done |
| 5. Greedy + random-search baselines, full grid | done |
| 6. Figures, anchor-motif check | done |
| 7a. Supplemental experiment 1: entropy dose-response | done |
| 7b. Supplemental experiment 2: same-start diversity | done |
| 8. Level 3 walkthrough (trace figures + term mapping) | done |
| 9. Second-oracle (NetMHCpan) check | done — 784 peptides, by hand |

55 tests pass (`python -m pytest tests/ -q`).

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
python -m pytest tests/ -q             # 55 tests, ~30 s
```

## Reproducing the results

```bash
sbatch scripts/submit_grid.sbatch        # 54 cells -> results/runs/
sbatch scripts/submit_references.sbatch  # 9 reference runs
python scripts/make_figures.py           # fig2-5b,7,9 + figS1-S8 + summary_table.csv
python scripts/make_design_figure.py     # fig1b (design schematic; reads results/ for its counts)

# Supplemental experiment 1: entropy dose-response (45 cells, also saves weights)
sbatch scripts/submit_entropy_sweep.sbatch
python scripts/make_entropy_figure.py    # fig6

# Supplemental experiment 2: same-start diversity (reads experiment 1's weights)
python scripts/run_diversity_check.py    # ~6 min serial, no Slurm needed
python scripts/make_diversity_figure.py  # fig8

# Walkthrough figures (needs a checkpoint from experiment 1)
python scripts/make_trace.py             # walkthrough figures + docs/LEVEL3_TRACE.md
```

### Figures for a write-up rather than a deck

Every figure script takes `--style paper`, which re-renders the same figure as a
vector PDF in a serif face at a 5.5 in single column (`--paper-width` changes
that), into `results/figures/paper/`:

```bash
python scripts/make_figures.py --style paper
python scripts/make_entropy_figure.py --style paper
python scripts/make_diversity_figure.py --style paper
python scripts/make_schematic.py --style paper   # see the note it prints
```

Paper figures carry no title and no explanatory note. That text is a caption's
job in a write-up, and a figure that prints it inside the image as well says the
same thing twice, at a size the typesetter cannot control and in pixels the reader
cannot select or search. Nothing is lost in the move: the scripts also write
`captions.tex` next to the PDFs, holding every title and note as a ready-to-paste
`figure` environment, so the claim a slide makes and the claim the paper makes
come from the same string in the same source file.

Only the panel titles and the data annotations (reference lines, direct series
labels, bar values) are drawn in both styles, because those name the data and no
caption can stand in for them.

Each array task is ~7 minutes on one CPU and they all run in parallel.
The two supplemental experiments are deliberately separate scripts: experiment 1
trains and saves weights, experiment 2 only measures, so the second can be re-run
with different settings without spending another oracle call on training.

## Reading order

| document | what it is |
| --- | --- |
| [docs/pep-reinforce-paper.pdf](docs/pep-reinforce-paper.pdf) | **the project report** — the finished write-up |
| [RESULTS.md](RESULTS.md) | the numbers, and the five findings |
| [DESIGN.md](DESIGN.md) | why the design is what it is |
| [MANIFEST.md](MANIFEST.md) | every file, tagged by what breaks without it |
| [docs/TERM_SHEET.md](docs/TERM_SHEET.md) | every RL term, defined against this code |
| [docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md) | the write-up skeleton + the 9 sign-off decisions |
| [docs/LEVEL3_TRACE.md](docs/LEVEL3_TRACE.md) | one episode, every intermediate number |
| [docs/INVENTORY.md](docs/INVENTORY.md) | narrative tour of the codebase |

`docs/` holds material written to explain the project. Nothing in `results/`
depends on it — see [MANIFEST.md](MANIFEST.md) §6.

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
| `0.75` (default) | score after every mutation, stop when it passes | up to `n_steps` calls/episode |
| `None` | score only at `t = n_steps` | exactly 1 call/episode |

Early stopping is **more** expensive, not less — the spec had this backwards. We keep it on anyway,
because it lets the agent *commit* to a win (without it, a good peptide at step 2 must still be
mutated three more times, and a uniformly random forced mutation costs a high scorer ~0.23
presentation score), and because a successful episode then ends early, which makes "oracle calls to
reach a fixed success rate" a real sample-efficiency metric rather than a restatement of the episode
count.

Two consequences when reading any result:

- Episode length becomes policy-dependent, so a better policy gets more episodes from the same
  budget. **Compare at equal calls, never equal updates.**
- The terminal reward is **truncated** — an episode stops at the first peptide over the threshold,
  not the best one it might have reached. That biases mean terminal reward *down* while pushing
  success rate *up*, so every method compared must run under the same stopping rule.

`success_threshold=0.75` is reporting-only and never changes dynamics.

## Where we start from: the feedback-free references

2000 episodes x 3 seeds, uniformly random start states, MHCflurry presentation score
 The last column is the budget-honest one:

| Method | T | Early stop | Mean score | Success rate | Calls/ep | **Successes / 1k calls** |
| --- | --- | --- | --- | --- | --- | --- |
| random start (no mutations) | — | off | 0.0462 ± 0.0026 | 1.48% | 1.00 | **14.8 ± 2.5** |
| random mutation | 1 | off | 0.0462 ± 0.0018 | 1.53% | 1.00 | **15.3 ± 2.0** |
| random mutation | 5 | off | 0.0465 ± 0.0034 | 1.50% | 1.00 | **15.0 ± 2.7** |
| random mutation | 20 | off | 0.0472 ± 0.0021 | 1.38% | 1.00 | **13.8 ± 4.3** |
| random mutation | 5 | 0.75 | 0.0605 ± 0.0029 | 3.62% | 4.91 | **7.4 ± 0.5** |
| random mutation | 20 | 0.75 | 0.1168 ± 0.0033 | 10.55% | 18.87 | **5.6 ± 0.2** |

Three things to carry forward.

**Random mutation without early stopping is indistinguishable from not mutating at all**, at any T.
That is correct, not a bug: uniform random substitution is a random walk whose stationary
distribution is the uniform distribution over 9-mers, which is where episodes started. It confirms
the environment does nothing accidentally helpful, and makes the null hypothesis sharp — any
improvement REINFORCE shows is the learning, not the mutation operator.

**Early stopping flatters per-episode numbers and hurts per-call ones.** It hands random mutation
5 lottery tickets instead of 1, so success rate more than doubles (1.5% → 3.6%, and 10.6% at T=20)
while efficiency halves (15.0 → 7.4 → 5.6 successes per 1k calls). This is why the
`successes_per_1k_calls` column exists, and why a baseline must never be quoted under a different
stopping rule than the method it is compared to.

**The bar is ~15 successes per 1000 oracle calls** — plain random sampling. Under early stopping at
T=5 (4.91 calls/episode), REINFORCE needs a per-episode success rate above **~7.4%** merely to *tie*
uniform random sampling. That is the number the ablation has to clear, and it is a far harder target
than "mean reward goes up".

Also note the score distribution is **very skewed** (mean 0.046, median 0.0075), so mean terminal
reward is a tail statistic and should always be shown beside the success rate.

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
tests/                   24 tests; the MHCflurry ones skip without models
results/                 small CSVs, committed so figures can be rebuilt
```

`ToyOracle` is a deterministic motif-match reward so the environment tests run in 0.1 s without
MHCflurry.
