"""Reference methods, to be compared with REINFORCE at an equal oracle-call budget.

`random_mutation` is the null model: T random legal substitutions, no feedback.
`random_start` is the even weaker reference -- just score the start states, which
says what the start-state distribution alone gives you.

Greedy hill-climbing is build step 5 and is not here yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import N_AA
from .env import MutationEnv
from .metrics import summarize


@dataclass
class BaselineResult:
    peptides: list[str]
    scores: np.ndarray
    oracle_calls: int

    def summary(self, threshold: float = 0.75) -> dict[str, float]:
        out = summarize(self.peptides, self.scores, threshold)
        out["oracle_calls"] = self.oracle_calls
        out["calls_per_peptide"] = self.oracle_calls / max(len(self.peptides), 1)
        # The budget-honest figure: success rate per episode is not comparable
        # across methods that spend different numbers of calls per episode.
        n_success = out["success_rate"] * len(self.peptides)
        out["successes_per_1k_calls"] = (
            1000 * n_success / self.oracle_calls if self.oracle_calls else float("nan")
        )
        return out


def sample_legal_action(
    seqs: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform over legal (position, new amino acid) pairs for each row of `seqs`.

    Uniform over the 9 x 19 legal actions: pick a position uniformly, then pick
    uniformly among the 19 amino acids that are not already there. Drawing the
    offset in 1..19 and adding it mod 20 does that without rejection sampling.
    """
    batch = seqs.shape[0]
    pos = rng.integers(0, seqs.shape[1], size=batch)
    current = seqs[np.arange(batch), pos]
    offset = rng.integers(1, N_AA, size=batch)
    new_aa = (current + offset) % N_AA
    return pos, new_aa


def random_mutation(
    env: MutationEnv, n_episodes: int, rng: np.random.Generator
) -> BaselineResult:
    """T uniformly random legal substitutions per episode."""
    calls_before = env.oracle.n_calls
    rollout = env.reset(n_episodes, rng)
    while not rollout.done:
        pos, new_aa = sample_legal_action(rollout.seqs, rng)
        env.step(rollout, pos, new_aa)
    return BaselineResult(
        peptides=rollout.peptides(),
        scores=rollout.rewards.copy(),
        oracle_calls=env.oracle.n_calls - calls_before,
    )


def random_start(
    env: MutationEnv, n_episodes: int, rng: np.random.Generator
) -> BaselineResult:
    """Score the start states with no mutations at all: the floor to beat."""
    calls_before = env.oracle.n_calls
    rollout = env.reset(n_episodes, rng)
    peptides = rollout.peptides()
    scores = env.oracle.score(peptides)
    return BaselineResult(
        peptides=peptides,
        scores=scores,
        oracle_calls=env.oracle.n_calls - calls_before,
    )
