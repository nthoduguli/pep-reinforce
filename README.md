# pep-reinforce

REINFORCE on a peptide mutation MDP for HLA-A\*02:01 9-mers, with MHCflurry 2.x as the reward
oracle. Course project for MIT 6.7920.

**Report: [docs/pep-reinforce-paper.pdf](docs/pep-reinforce-paper.pdf)**

Two questions, both answered at a fixed budget of **256,000 oracle calls per run**:

1. Does RL beat simple search when scoring a candidate is cheap enough that random search and
   greedy hill-climbing remain viable?
2. Do the two modifications almost always bolted onto REINFORCE — a learned baseline and an
   entropy bonus — actually deliver what the theory promises, namely lower gradient variance and
   a more diverse set of designs?

Every comparison is made at an equal number of oracle calls, never at an equal number of updates.
Early stopping makes episode length policy-dependent, so equal updates are not equal cost.

## Findings

**RL earns its place, by yield rather than by quality.** At an equal budget the best REINFORCE
configuration returned **74,230 successful peptides — 21x more than random search and ~120x more
than greedy hill-climbing**. Greedy is not inaccurate; it is expensive. It clears the threshold on
96.5% of the peptides it produces but spends 408 oracle calls on each one, because all 171
neighbours must be scored before a single mutation can be chosen. The nine REINFORCE cells differ
from each other by at most 16%, a gap that is irrelevant beside the 21x separating all of them
from random search.

**The baseline buys stability, not speed, and not relative variance.** Raw gradient variance is
roughly 100x smaller with a baseline than without, which looks like a textbook confirmation. It
is an artifact of scale: the unbaselined advantage is never centred and the presentation score is
non-negative, so its gradients are about 12x longer, and 12² more than covers the gap. Divide by
the mean per-episode gradient length squared and **the ordering reverses** — the unbaselined
estimator is the *least* dispersed per unit gradient length. What the baseline does buy is late
training: without one, mean reward peaks near 0.90 and then decays to 0.74–0.77, while both
baselines climb to 0.94–0.95 and hold. A scalar moving average captures everything the learned
critic does, which follows from the reward being terminal-only and undiscounted — every step of an
episode shares one return, so there is no reward-to-go structure for a state-dependent baseline to
exploit.

**Most of the apparent diversity is the random start state, not the entropy bonus.** Two
independent uniform 9-mers are already 8.55 Hamming apart, so the batch diversity in a training log
mostly measures where episodes began. Holding the start state fixed drops mean pairwise Hamming
from 6.37 to 2.26 at β = 0.05, and from 4.69 to **0.10** at β = 0 — at which point the converged
policy is close to a deterministic map from start state to endpoint. From a fixed start the
entropy bonus is the *only* source of diversity, and the two modifications interact: at β = 0.1
both baselines reach a fixed-start Hamming of about 3.6 while the unbaselined policy stalls at 2.2.
The entropy bonus supplies the diversity; the baseline keeps the policy stable enough to express
it. β = 0.05 is the useful setting, being the largest coefficient that costs no yield.

**The policy found biology, not just the predictor.** Nothing in the reward says that any position
matters more than another, yet across 5,220 successful peptides **P2 is 44% methionine and 42%
leucine, and P9 is 86% valine** — the canonical B- and F-pocket anchors of HLA-A\*02:01. Scored
against NetMHCpan-4.1, a predictor never in the training loop, **79.7% of the best configuration's
peptides clear its own strong-binder threshold against 1.5% of random controls**.

**What none of this establishes.** Every score here is a predictor's opinion, not a binding
measurement. NetMHCpan-4.1 and MHCflurry 2.x are trained largely on overlapping mass-spec data, so
their agreement rules out overfitting peculiar to one model, not the bias both inherit. All results
are three seeds at one budget, one allele, and one peptide length.

## Figures

In `results/figures/` as slide-style PNGs, and in `results/figures/paper/` as vector PDFs with a
`captions.tex` alongside. The report groups several of these into its own composite panels, so its
figure numbers do not match the filenames.

| figure | shows |
| --- | --- |
| `fig1a_system_diagram` | the mutation MDP end to end, one episode |
| `fig1b_experiment_design` | the factorial design and its oracle-call budget |
| `fig2_budget_honest` | successes per 1000 calls against the reference methods |
| `fig3_learning_curves` | mean terminal score vs cumulative oracle calls |
| `fig4_calls_to_75pct` | sample efficiency by cell — flat |
| `fig5a_grad_variance_raw` | raw tr(Σ) — scale-dependent, misleading alone |
| `fig5b_grad_variance_scalefree` | tr(Σ)/(mean‖g‖)² — the ordering reverses |
| `fig6_entropy_dose_response` | β extended to 0.1 and 0.3 |
| `fig7_pooled_diversity` | batch diversity, confounded by start states |
| `fig8_fixed_start_diversity` | same-start diversity — the policy's own spread |
| `fig9_anchor_motif` | P2/P9 frequencies against the known anchors |
| `figS1`–`figS8` | the same panels at the stricter 0.9 threshold |
| `figS9_second_oracle_netmhcpan-4.1` | MHCflurry vs NetMHCpan-4.1, per group |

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
python -m pytest tests/ -q             # 68 tests, ~100 s
```

## Reproducing the results

```bash
sbatch scripts/submit_grid.sbatch        # 54 cells -> results/runs/
sbatch scripts/submit_references.sbatch  # 9 reference runs
python scripts/make_figures.py           # fig2-5b, 7, 9 + figS1-S8 + summary_table.csv
python scripts/make_design_figure.py     # fig1b (counts read from results/)
python scripts/make_schematic.py         # fig1a

# Supplemental experiment 1: entropy dose-response (45 cells, also saves weights)
sbatch scripts/submit_entropy_sweep.sbatch
python scripts/make_entropy_figure.py    # fig6

# Supplemental experiment 2: same-start diversity (reads experiment 1's weights)
python scripts/run_diversity_check.py    # ~6 min serial, no Slurm needed
python scripts/make_diversity_figure.py  # fig8
```

Each array task is ~11 minutes on one CPU and they all run in parallel. The two supplemental
experiments are deliberately separate scripts: experiment 1 trains and saves weights, experiment 2
only measures, so the second can be re-run with different settings without spending another oracle
call on training.

The held-out-oracle check is semi-manual by design. NetMHCpan is licence-gated and this repo does
not script submissions to a public academic web service, so the automation stops at a peptide list
and picks up again at the parser:

```bash
python scripts/second_oracle.py export            # writes the peptide list
# ... score it by hand at the NetMHCpan-4.1 web server, save the raw output ...
python scripts/second_oracle.py compare --scores <file> --label netmhcpan-4.1
```

### Figures for a write-up rather than a deck

Every figure script takes `--style paper`, which re-renders the same figure as a vector PDF in a
serif face at a 5.5 in single column (`--paper-width` changes that), into `results/figures/paper/`:

```bash
python scripts/make_figures.py --style paper
python scripts/make_entropy_figure.py --style paper
python scripts/make_diversity_figure.py --style paper
python scripts/make_design_figure.py --style paper
python scripts/make_schematic.py --style paper   # see the note it prints
```

Paper figures carry no title and no explanatory note — that text is a caption's job, and a figure
printing it inside the image says the same thing twice at a size the typesetter cannot control.
Nothing is lost in the move: the scripts also write `captions.tex` next to the PDFs, holding every
title and note as a ready-to-paste `figure` environment, so the claim a slide makes and the claim
the paper makes come from the same string in the same source file. Only panel titles and data
annotations (reference lines, direct series labels, bar values) are drawn in both styles, because
those name the data and no caption can stand in for them.

## The MDP

- **State** — a 9-mer as indices 0..19, plus the step count. The allele is fixed, so it is not in
  the state.
- **Action** — `(position, new amino acid)`, with the amino acid already at that position masked
  out, so 9 x 19 = 171 legal actions.
- **Transition** — deterministic: apply the substitution.
- **Initial state** — a uniformly random 9-mer. `MutationEnv(start_peptides=[...])` swaps in a pool
  (e.g. real proteome 9-mers) without touching anything else.
- **Reward** — 0 at every step except the terminal one, where it is the MHCflurry presentation
  score of the final peptide. `gamma = 1`.
- **Termination** — after `n_steps` mutations (default 5), or early once the score clears the
  threshold.

## Oracle-call accounting

`MHCflurryOracle` wraps `Class1PresentationPredictor` for one allele and returns the presentation
score in [0, 1], with no flanking sequence.

**One oracle call = one peptide scored.** Every method is compared at an equal number of these,
because that is the unit greedy hill-climbing is expensive in. `Oracle` tracks `n_calls` and
accepts a hard `budget` that raises `OracleBudgetExceeded` when passed. A memo cache exists
(`cache=True`) but is **off by default**: it would make "oracle calls" ambiguous, and it helps
greedy, which re-scores the same peptides constantly, far more than it helps REINFORCE.

Early stopping is **more** expensive, not less — deciding whether to stop at step `t` means scoring
the peptide at step `t`, so an episode costs up to `n_steps` calls rather than one. It is kept on
anyway, because it lets the agent commit to a win, and because a successful episode then ends
early, which makes "oracle calls to reach a fixed success rate" a real sample-efficiency metric
rather than a restatement of the episode count. Two consequences when reading any result:

- Episode length is policy-dependent, so a better policy gets more episodes from the same budget.
  **Compare at equal calls, never equal updates.**
- The terminal reward is **truncated** — an episode stops at the first peptide over the threshold,
  not the best one it might have reached. That biases mean terminal reward down while pushing
  success rate up, so every method must run under the same stopping rule.

## Layout

```
setup.sh                 login-node setup: venv, deps, models, smoke test
env.sh                   source this in every shell
requirements.txt         pinned; MHCflurry 2.5.x is PyTorch, no TensorFlow
pep_reinforce/
  oracle.py              MHCflurryOracle, ToyOracle, call counting and budgets
  env.py                 the mutation MDP, batched
  policy.py              factorized masked policy + value network
  reinforce.py           the training loop, baseline and entropy switches
  baselines.py           random mutation, random search, greedy hill-climb
  fixed_start.py         the same-start-state diversity probe
  metrics.py             success rate, diversity, summary
  plotstyle.py           shared figure style; slide and paper render targets
  smoke_test.py          oracle check
configs/                 grid.yaml, entropy_sweep.yaml
scripts/                 runners, Slurm array jobs, figure scripts
tests/                   68 tests; the MHCflurry ones skip without models
results/                 run logs, summary tables, figures
docs/                    the report
```

`ToyOracle` is a deterministic motif-match reward so the environment tests run in 0.1 s without
MHCflurry.
