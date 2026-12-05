# pep-reinforce: build spec

Course project for MIT 6.7920 (Reinforcement Learning). Deck due Sat Dec 6, 11:59 PM. Talk on Dec 8 or 10.
Goal: a small, readable, runnable codebase. Insight matters more than performance. Do not over-engineer.

## Research question

In a PepPPO-style peptide mutation MDP (Chen et al., Bioinformatics 2023), how much do the REINFORCE baseline
and the entropy bonus matter for learning strong HLA-A*02:01 binders? Does the learned policy generalize to a
predictor it never trained against, or does it exploit the training reward model?

## Scope (do not expand)

- One allele: HLA-A*02:01. Peptides are 9-mers.
- One training oracle: MHCflurry 2.x presentation score.
- Algorithm: REINFORCE only. No PPO.
- CPU is enough. The HPC is optional, for extra seeds.

## MDP

- **State:** current 9-mer (as indices 0..19) and the step count. The allele is fixed, so it is not in the state.
- **Action:** (position in 0..8, new amino acid in 0..19, different from the current one). Use a factorized policy
  with a position head and an amino-acid head conditioned on the chosen position. Mask the current amino acid.
- **Transition:** deterministic. Apply the mutation.
- **Initial state:** a uniformly random 9-mer over the 20 amino acids. Keep this a config option, so real proteome
  9-mers can be swapped in later.
- **Reward:** 0 at every step except the last. At the last step it is the MHCflurry presentation score of the
  final peptide.
- **Termination:** after T mutations (default T = 5), or earlier if the score exceeds 0.75.
  Only score the peptide at termination, so an early stop costs one oracle call.
- **Discount:** gamma = 1.

## Algorithm: REINFORCE

- Update: grad J = E[ sum_t grad log pi(a_t | s_t) * (R - b) ].
- 64 episodes per update. Adam. Small network (embedding + one hidden layer or a small BiLSTM; keep it tiny).
- Baseline switch, three modes: `none`, `moving_avg` (exponential moving average of returns), `value`
  (a learned value network, trained by MSE on returns).
- Entropy bonus coefficient switch. Entropy is the sum of the position-head and amino-acid-head entropies.
- Log per update: mean reward, fraction of final peptides above 0.75, policy entropy, a gradient-variance estimate
  (variance of the per-episode gradient norm or of the gradient estimate across the batch), and cumulative
  oracle calls.

## Experiments

**Core ablation grid (the main result).**
- baseline in {none, moving_avg, value} x entropy coefficient in {0, 0.01, 0.05}.
- 3 seeds each. 9 configs x 3 seeds = 27 runs.
- The same fixed oracle-call budget for every run.
- Fix learning rate, batch size, T and network size after one short pilot on the training oracle only. Do not
  tune anything on the held-out oracle.

**Reference methods (same oracle-call budget, same start-state distribution).**
- Random mutation: pick a random position and amino acid for T steps.
- Greedy hill-climbing: for T steps, take the single mutation with the best oracle score.
  Note: this costs 9 x 19 = 171 oracle calls per step, so count calls honestly and compare at equal total calls.

**Metrics.**
- Fraction of final peptides above 0.75 presentation score.
- Mean terminal reward, as learning curves with seed spread.
- Oracle calls needed to reach a fixed success rate (sample efficiency).
- Diversity of final peptides: number of unique peptides and mean pairwise Hamming distance, to detect mode collapse.
- Gradient-variance estimate for each baseline mode.

**Closing analysis (do only if time allows; cut this first).**
- Write the final peptides of the best and worst configs to a text file, one per line, for scoring with the
  NetMHCpan-4.1 web server (done by hand by the user). Load the results and compare to the MHCflurry scores.
- Compare position 2 and position 9 amino-acid frequencies to the known A*02:01 anchor motif
  (position 2 mostly L or M, position 9 mostly V or L).

## Oracle: MHCflurry

- `pip install mhcflurry` (needs Python 3.11 or newer), then `mhcflurry downloads fetch models_class1_presentation`.
- Use `Class1PresentationPredictor.load()` and `predict(peptides=[...], alleles=["HLA-A*02:01"])`.
- Batch calls: score all 64 final peptides of an update in one call.
- **Verify first** that the presentation score works without flanking sequence, and what the reward means in that case.
  If it does not, fall back to the affinity-based score or percentile rank and document the choice in the README.
- Compute nodes often have no internet. Run the model download once on a login node.
  Set the downloads directory to a shared path if the cluster needs it.

## Suggested layout

```
pep-reinforce/
  README.md            overview, MDP, how to run
  SPEC.md              this file
  setup.sh             create env, install, fetch models, smoke test
  requirements.txt     pinned versions
  pep_reinforce/
    env.py             mutation environment and oracle wrapper
    policy.py          factorized policy and optional value net
    reinforce.py       training loop, baseline and entropy switches, logging
    baselines.py       random and greedy reference methods
  configs/grid.yaml    the 27-run grid
  scripts/
    run_grid.py        run one config and seed, write a CSV
    submit_grid.sbatch Slurm array job template
    make_figures.py    learning curves, summary table, diversity, variance
  results/             small CSV summaries (commit these)
  tests/               a few tests
```

Add to `.gitignore`: MHCflurry model caches, checkpoints, raw logs, `slurm-*.out`, `.env`.
Keep small result CSVs in git so figures can be rebuilt.

## Build order (stop at each check)

1. `setup.sh` works. Smoke test scores a few 9-mers with MHCflurry. Report the presentation-score question above.
2. Environment plus random-mutation baseline. Check that the mean score of random policies is low and sensible.
3. REINFORCE with `moving_avg` baseline, one seed. Check that reward rises clearly above random within minutes.
4. Add the other baseline modes and the entropy switch. Add logging.
5. Greedy baseline. Then run the full grid.
6. Figures. Then, only if time allows, the second-oracle check.

## Tests (keep small)

- Mutation never returns the same amino acid and never changes more than one position.
- Episodes terminate at T or when the score exceeds 0.75.
- Seeded runs are reproducible.
- Baseline modes `none` and `moving_avg` give identical gradients in expectation on a toy reward (optional).

## Pitfalls to avoid

- Do not tune on the held-out oracle.
- Compare methods at equal oracle-call budgets, not equal update counts.
- Report seeds with spread, never a single run.
- Log diversity. A high mean score from one repeated peptide is not a success.
- Do not claim the peptides bind in a lab. Both predictors are trained largely on overlapping mass-spec data.
- Do not add PPO, a bigger allele set, or reward shaping unless the core grid is finished.

## Schedule

- Fri evening: steps 1 to 4.
- Sat morning: step 5, launch the grid.
- Sat midday: step 6 and the second-oracle check.
- Sat afternoon: fill the course slide template. Submit before 11:59 PM.

## Deck notes (template: cover, 2 lightning slides, 10 appendix slides)

All explanations must be on the slides. Speaker notes are not accepted.
Likely Q&A topics: why RL for this problem (the honest answer is that a search baseline may match it, and the
baselines test that), why REINFORCE over PPO, why a baseline, why entropy, why terminal reward only,
why a second oracle, and the limits of predictor scores.
