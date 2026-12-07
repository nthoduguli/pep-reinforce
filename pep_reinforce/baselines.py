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
from .env import MutationEnv, PEPTIDE_LENGTH, to_string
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


def random_search(
    env: MutationEnv, n_calls: int, rng: np.random.Generator, chunk: int = 256
) -> BaselineResult:
    """Sample random 9-mers until the budget is spent and keep the best.

    This is the reference method SPEC.md does not list, and it is the one that
    actually threatens the result: if REINFORCE cannot beat best-of-N sampling at
    an equal number of oracle calls, the RL machinery is not earning its place.

    Note this is the same *distribution* as `random_start`; what differs is the
    framing. Here the budget is the input and the success count is the output, so
    it drops straight into a comparison against a training run.
    """
    peptides: list[str] = []
    scores: list[float] = []
    calls_before = env.oracle.n_calls
    while env.oracle.n_calls - calls_before < n_calls:
        take = min(chunk, n_calls - (env.oracle.n_calls - calls_before))
        rollout = env.reset(take, rng)
        batch = rollout.peptides()
        peptides.extend(batch)
        scores.extend(env.oracle.score(batch))
    return BaselineResult(
        peptides=peptides,
        scores=np.asarray(scores, dtype=np.float64),
        oracle_calls=env.oracle.n_calls - calls_before,
    )


def _neighbours(seq: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """All 9 x 19 = 171 single substitutions of one peptide."""
    peptides, positions, amino_acids = [], [], []
    for pos in range(seq.shape[0]):
        for aa in range(N_AA):
            if aa == seq[pos]:
                continue
            mutated = seq.copy()
            mutated[pos] = aa
            peptides.append(to_string(mutated))
            positions.append(pos)
            amino_acids.append(aa)
    return peptides, np.array(positions), np.array(amino_acids)


NEIGHBOURHOOD_SIZE = PEPTIDE_LENGTH * (N_AA - 1)  # 171


def greedy_hill_climb(
    env: MutationEnv, n_calls: int, rng: np.random.Generator
) -> BaselineResult:
    """Steepest-ascent hill-climbing with random restarts, at a fixed budget.

    Each step scores every one of the 171 neighbours and moves to the best, so a
    step costs 171 calls *whatever happens* -- the neighbours have to be scored to
    be compared. That is why greedy is compared as a distribution over many random
    restarts rather than as a single peptide: at an equal budget REINFORCE
    produces hundreds of peptides for each one greedy produces, and comparing
    their success rates directly would be a category error.

    Restarts continue until the budget cannot afford another full step.
    """
    calls_before = env.oracle.n_calls
    peptides: list[str] = []
    scores: list[float] = []

    def spent() -> int:
        return env.oracle.n_calls - calls_before

    while n_calls - spent() >= NEIGHBOURHOOD_SIZE:
        seq = env.reset(1, rng).seqs[0]
        best_score = -np.inf
        for _ in range(env.n_steps):
            if n_calls - spent() < NEIGHBOURHOOD_SIZE:
                break
            candidates, positions, amino_acids = _neighbours(seq)
            values = env.oracle.score(candidates)
            best = int(np.argmax(values))
            best_score = float(values[best])
            seq = seq.copy()
            seq[positions[best]] = amino_acids[best]
            # Same stopping rule as the learned policy, so the comparison is fair.
            if (
                env.early_stop_threshold is not None
                and best_score > env.early_stop_threshold
            ):
                break
        if np.isfinite(best_score):
            peptides.append(to_string(seq))
            scores.append(best_score)

    return BaselineResult(
        peptides=peptides,
        scores=np.asarray(scores, dtype=np.float64),
        oracle_calls=spent(),
    )
