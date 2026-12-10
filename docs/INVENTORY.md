# Codebase inventory

What exists, what produced each result, and what is dead weight. Written for
someone picking the repo up cold — including you, next week.

Totals: **5,943 lines of Python** (1,745 package, 3,429 scripts, 769 tests),
**1,624 lines of documentation**, 55 passing tests, ~55 MB of results.

---

## 1. The package — `pep_reinforce/`

The library. Everything here is imported by tests and has no side effects on import.

| module | lines | what it owns | the one thing to know |
| --- | --- | --- | --- |
| `oracle.py` | 166 | MHCflurry presentation score; call accounting; `ToyOracle` | **1 call = 1 peptide scored**, not one batched API call. Cache is OFF on purpose. |
| `env.py` | 215 | the mutation MDP: state, 171 legal actions, early stopping | `step()` scores at **every** step when early stopping is on, not just the last |
| `policy.py` | 178 | `FactorizedPolicy` (two heads), `ValueNet` | Critic is a **separate network**, so critic learning cannot reshape the policy trunk |
| `reinforce.py` | 394 | the estimator, 3 baseline modes, entropy bonus, logging, checkpointing | The only hand-written gradient maths in the project; everything else is `torch.distributions` |
| `baselines.py` | 182 | random mutation, best-of-N random search, greedy hill-climb | Greedy costs 171 calls/step **regardless of outcome** |
| `metrics.py` | 54 | success rate, unique fraction, mean pairwise Hamming | Hamming pooled across start states does **not** measure the policy — see `fixed_start.py` |
| `fixed_start.py` | 125 | same-start-state diversity probe | The measurement that caught the mode-collapse error |
| `trace.py` | 210 | records every intermediate tensor of one episode | Uses **forward hooks on the real network**; asserts its log-probs match `policy.evaluate`. Pure walkthrough — removing it costs 8 tests and no result. |
| `plotstyle.py` | 113 | shared colours, colormaps, rcParams | Colour follows the entity, never its rank |
| `smoke_test.py` | 95 | scores known epitopes, sanity-checks the oracle | Run after `setup.sh` before anything else |

## 2. Scripts — `scripts/`

### Live — these produced the results in the repo

| script | produces | invoked by |
| --- | --- | --- |
| `run_grid.py` | `results/runs/<cell>.csv` + `_peptides.csv` | `submit_grid.sbatch` (array 0–53) |
| `run_references.py` | `results/references/` + `summary.csv` | `submit_references.sbatch` (array 0–8) |
| `run_entropy_sweep.py` | `results/entropy_sweep/{runs,checkpoints}/` | `submit_entropy_sweep.sbatch` (array 0–44) |
| `run_diversity_check.py` | `results/diversity_check/` | by hand, ~18 min serial |
| `make_figures.py` | fig2–5, 7, 9 + figS1–S8 + `summary_table.csv` | by hand |
| `make_entropy_figure.py` | fig6 | by hand |
| `make_diversity_figure.py` | fig8 | by hand |
| `make_trace.py` | `figures/walkthrough/` (2 figures, unnumbered), `docs/LEVEL3_TRACE.md` | by hand, needs a checkpoint |
| `make_schematic.py` | fig1a system diagram | by hand |

### Historical — ran once, kept for provenance, not part of the pipeline

| script | why it still exists |
| --- | --- |
| `pilot_lr.py` | fixed lr = 3e-3; its output `results/pilot_lr.csv` is cited in RESULTS.md caveats |
| *(none)* | `run_baselines.py` and `results/baselines.csv` were deleted: superseded by `run_references.py` and read by nothing. |

### Written but never run

| script | status |
| --- | --- |
| `second_oracle.py` | NetMHCpan cross-check. `export` was run (784 peptides are in `results/second_oracle/`), `compare` was not. **This is the one open scientific question.** Submission is by hand, per SPEC.md. |

## 3. Tests — `tests/`, 55 passing in ~28 s

| file | count | guards |
| --- | --- | --- |
| `test_env.py` | — | masking, early stopping, call accounting, episode bookkeeping |
| `test_reinforce.py` | — | **baseline unbiasedness** (`none` vs `moving_avg` agree in expectation), entropy maths, variable-length masking, budget never exceeded, seeded reproducibility |
| `test_trace.py` | 8 | trace matches `policy.evaluate`; masked actions have probability **exactly** 0 |
| `test_fixed_start.py` | 5 | the start really is held fixed; the metric can detect a deterministic policy |
| `test_oracle_mhcflurry.py` | — | known epitopes score high; requires the downloaded models |

All tests run on `ToyOracle` except `test_oracle_mhcflurry.py`, so the suite needs
no MHCflurry and finishes in seconds.

## 4. Results — what is on disk

| path | size | contents |
| --- | --- | --- |
| `results/runs/` | 12 MB | **the published grid**: 54 cells × (log + peptides) |
| `results/entropy_sweep/` | 25 MB | 45 supplemental cells + 45 checkpoints |
| `results/diversity_check/` | small | 45 fixed-start CSVs, measured from those checkpoints |
| `results/references/` | 13 MB | 9 reference-method runs |
| `results/figures/` | 6.6 MB | 21 PNGs |
| `results/logs/` | — | Slurm stdout for all 108 array tasks |

**13.8 M oracle calls** in the published grid, **~11.5 M** more in the supplemental
grid.

### The pipeline is deterministic — verified

All 9 cells that appear in **both** the published grid and the add-on grid
(`*_e0_s*`) are **byte-for-byte identical**, in both the per-update logs and the
peptide dumps. Those runs happened hours apart, on different compute nodes, through
different runner scripts. Seeding covers `torch`, `numpy`, and network
initialisation.

**Consequence: a "final re-run" would regenerate files identical to the ones on
disk.** Re-running is a provenance ritual here, not a correctness step.

## 5. Documentation — reading order

| file | lines | what it is |
| --- | --- | --- |
| `README.md` | 214 | setup, status, reproduction commands |
| `SPEC.md` | 143 | the original project specification |
| `DESIGN.md` | 231 | why the design is what it is. **The repo copy is stale** vs the Claude Doc, whose §7 has three logged entries the repo lacks. |
| `RESULTS.md` | 316 | the numbers, five findings, two supplemental studies |
| `docs/pep-reinforce-paper.pdf` | 13 pp | the project report — the finished write-up |
| `docs/TERM_SHEET.md` | 312 | every RL term defined against this code |
| `docs/PAPER_OUTLINE.md` | 354 | write-up skeleton, Levels 1–3, the 9 signed-off decisions |
| `docs/LEVEL3_TRACE.md` | 108 | one episode, every intermediate number |
| `docs/INVENTORY.md` | this | what you are reading |
| `MANIFEST.md` | 176 | every file, tagged by what breaks without it |

## 6. Known gaps

1. ~~**NetMHCpan cross-check not run**~~ — **done**: 784 peptides scored by
   NetMHCpan-4.1, rho = +0.896 pooled (figS9, RESULTS.md finding 5). It excludes
   overfitting to MHCflurry, not shared training-corpus bias.
2. **`DESIGN.md` repo copy is stale** against the Claude Doc (§7 decision log).
3. ~~**No paper-style figure output**~~ — **done**: `--style paper` on every figure
   script emits vector PDFs plus LaTeX captions to `results/figures/paper/`.
4. ~~`results/baselines.csv` is orphaned~~ — **deleted**, along with
   `scripts/run_baselines.py`.
