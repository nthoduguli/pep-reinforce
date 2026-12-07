"""Same-start-state diversity: does the policy give varied answers to one question?

The diversity logged during training mixes two sources. Each batch starts from 64
*independent* uniform 9-mers, which are already ~8.55 Hamming apart from each other,
so a batch of endpoints inherits separation from its start states. A mean pairwise
Hamming of 6.9 is therefore not evidence that the policy is multi-modal -- a policy
that deterministically walked each start to its own nearest high-scoring peptide
would also score high on that metric.

The test that isolates the policy is to hold the start state fixed and ask for many
episodes from it. Any spread in the endpoints is then entirely the policy's own
stochasticity. This is the measurement the training log cannot make.

Cost is trivial: `n_per_start` episodes from each of `n_starts` peptides, ~3 oracle
calls each, so the default 8 x 64 is ~1,500 calls against a 256,000-call run.
"""

from __future__ import annotations

import numpy as np
import torch

from .env import N_AA, PEPTIDE_LENGTH, MutationEnv, to_string
from .metrics import mean_pairwise_hamming, success_rate, unique_fraction

# The start states are drawn from a seed that is deliberately NOT a run seed, so
# every cell of the grid is probed at the *same* start states and the comparison
# across cells is paired. Changing this changes the question being asked.
FIXED_START_SEED = 20261206


def fixed_start_peptides(
    n_starts: int = 8, peptide_length: int = PEPTIDE_LENGTH
) -> list[str]:
    """`n_starts` uniform random 9-mers -- the distribution the policy trained on."""
    rng = np.random.default_rng(FIXED_START_SEED)
    seqs = rng.integers(0, N_AA, size=(n_starts, peptide_length), dtype=np.int64)
    return [to_string(s) for s in seqs]


@torch.no_grad()
def rollout_from_start(
    policy,
    oracle,
    start: str,
    n_episodes: int,
    n_steps: int,
    early_stop_threshold: float | None,
    seed: int,
) -> tuple[list[str], np.ndarray]:
    """Run `n_episodes` from one fixed start. Returns (endpoints, terminal scores)."""
    env = MutationEnv(
        oracle=oracle,
        n_steps=n_steps,
        early_stop_threshold=early_stop_threshold,
        start_peptides=[start],
    )
    # Two things have to be true for this probe to be reproducible, and only the
    # first is obvious.
    #
    # 1. The policy samples from torch's GLOBAL generator, so the stream has to be
    #    seeded here. Otherwise the answer depends on whatever ran before -- for
    #    the original runs, the end state of training.
    #
    # 2. MHCflurry ALSO draws from that same global generator when it scores, and
    #    how much it draws depends on the batch size and on whether its predictor
    #    has been lazily initialised yet. Left alone, that puts the oracle's
    #    warm-up state into the policy's action sampling: the same call on a cold
    #    and a warm oracle returns different peptides. So the generator state is
    #    saved before each scoring step and restored after, which gives the policy
    #    an RNG stream that behaves as though the oracle never touched it.
    #
    # Without (2), "64 of 64 episodes agree" is not a reproducible measurement.
    torch.manual_seed(seed)
    rollout = env.reset(n_episodes, np.random.default_rng(seed))
    step = 0
    while not rollout.done:
        action = policy.act(rollout.seqs, step, env.action_mask(rollout.seqs))
        rng_state = torch.get_rng_state()
        env.step(rollout, action.positions, action.amino_acids)
        torch.set_rng_state(rng_state)
        step += 1
    return rollout.peptides(), rollout.rewards.copy()


def evaluate(
    policy,
    oracle,
    n_starts: int = 8,
    n_per_start: int = 64,
    n_steps: int = 5,
    early_stop_threshold: float | None = 0.75,
    success_threshold: float = 0.75,
    seed: int = 0,
) -> list[dict]:
    """One row per fixed start, plus a pooled row for the across-start contrast.

    The pooled row (`start_index = -1`) is the apples-to-apples comparison against
    the training-log diversity numbers: it mixes starts exactly as a training batch
    does. The per-start rows are the new measurement.
    """
    starts = fixed_start_peptides(n_starts)
    rows: list[dict] = []
    pooled: list[str] = []
    pooled_scores: list[np.ndarray] = []

    for i, start in enumerate(starts):
        peptides, scores = rollout_from_start(
            policy=policy,
            oracle=oracle,
            start=start,
            n_episodes=n_per_start,
            n_steps=n_steps,
            early_stop_threshold=early_stop_threshold,
            # Decorrelate starts without making the whole eval depend on run order.
            seed=seed * 1000 + i,
        )
        pooled.extend(peptides)
        pooled_scores.append(scores)
        rows.append(
            {
                "start_index": i,
                "start_peptide": start,
                "n_episodes": len(peptides),
                "unique_fraction": unique_fraction(peptides),
                "mean_pairwise_hamming": mean_pairwise_hamming(peptides),
                "mean_score": float(np.mean(scores)),
                "success_rate": success_rate(scores, success_threshold),
            }
        )

    all_scores = np.concatenate(pooled_scores)
    rows.append(
        {
            "start_index": -1,
            "start_peptide": "POOLED",
            "n_episodes": len(pooled),
            "unique_fraction": unique_fraction(pooled),
            "mean_pairwise_hamming": mean_pairwise_hamming(pooled),
            "mean_score": float(np.mean(all_scores)),
            "success_rate": success_rate(all_scores, success_threshold),
        }
    )
    return rows
