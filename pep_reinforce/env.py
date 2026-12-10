"""The peptide mutation MDP.

State      : a 9-mer as indices 0..19, plus the step count. The allele is fixed,
             so it is not part of the state.
Action     : (position, new amino acid), with the current amino acid at that
             position masked out.
Transition : deterministic -- apply the substitution.
Reward     : 0 everywhere except the terminal step, where it is the oracle score
             of the final peptide. gamma = 1.
Termination: after `n_steps` mutations, or earlier if the score passes
             `early_stop_threshold` (off by default -- see below).

Episodes are run as a *batch* in lockstep so that all peptides needing a score at
a given step go to the oracle in one MHCflurry call.

On early stopping
-----------------
A natural-sounding pair of requirements -- "terminate early once the score exceeds
0.75" *and* "only score the peptide at termination, so an early stop costs one
oracle call" -- cannot both hold: deciding whether to stop at step t requires
scoring the peptide at step t.
So `early_stop_threshold` is an explicit option:

  float (default 0.75)  score after every mutation; stop the first time the score
                        passes the threshold. Up to n_steps calls per episode.
  None                  score only at t = n_steps. Exactly 1 oracle call per
                        episode, but the agent can never lock in a win.

We default to early stopping even though it costs up to 5x the oracle calls,
because it buys two things. The agent can *commit*: without it, a peptide that is
already good at step 2 must still be mutated three more times, and a uniformly
random forced mutation costs a high scorer about 0.23 presentation score. And
because a successful episode then ends early and costs fewer calls, "oracle calls
to reach a fixed success rate" becomes a meaningful sample-efficiency metric
rather than a restatement of the episode count.

Two consequences to keep in mind when reading results:

  * Episode length becomes policy-dependent, so a better policy gets more
    episodes out of the same budget. Compare at equal calls, never equal updates.
  * The terminal reward is *truncated*: an episode stops at the first peptide
    above the threshold rather than the best one it might have reached. That
    biases mean terminal reward down while pushing success rate up, so every
    method being compared must run under the same stopping rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import AA_TO_IDX, AMINO_ACIDS, N_AA
from .oracle import Oracle

PEPTIDE_LENGTH = 9


def to_string(seq: np.ndarray) -> str:
    """Index array -> peptide string."""
    return "".join(AMINO_ACIDS[i] for i in seq)


def to_indices(peptide: str) -> np.ndarray:
    """Peptide string -> index array."""
    return np.array([AA_TO_IDX[aa] for aa in peptide], dtype=np.int64)


@dataclass
class Rollout:
    """One batch of episodes, in lockstep."""

    seqs: np.ndarray  # (B, L) int64, current peptides
    t: int = 0  # mutations applied so far
    active: np.ndarray = field(default=None)  # (B,) bool
    rewards: np.ndarray = field(default=None)  # (B,) float, set at termination
    start_seqs: np.ndarray = field(default=None)  # (B, L), for diagnostics

    def __post_init__(self) -> None:
        batch = self.seqs.shape[0]
        if self.active is None:
            self.active = np.ones(batch, dtype=bool)
        if self.rewards is None:
            self.rewards = np.full(batch, np.nan, dtype=np.float64)
        if self.start_seqs is None:
            self.start_seqs = self.seqs.copy()

    @property
    def done(self) -> bool:
        return not self.active.any()

    def peptides(self) -> list[str]:
        return [to_string(s) for s in self.seqs]


class MutationEnv:
    """Batched peptide mutation environment."""

    def __init__(
        self,
        oracle: Oracle,
        n_steps: int = 5,
        success_threshold: float = 0.75,
        early_stop_threshold: float | None = 0.75,
        peptide_length: int = PEPTIDE_LENGTH,
        start_peptides: list[str] | None = None,
    ) -> None:
        """
        Args:
          oracle: reward model.
          n_steps: T, the mutation budget per episode.
          success_threshold: only used for reporting the success rate. Changing it
            does not change the dynamics.
          early_stop_threshold: stop the first time the score passes this. See the
            module docstring for the cost. None = score once, at T.
          start_peptides: pool of start states to sample from (e.g. real proteome
            9-mers). None = uniformly random 9-mers, the default start distribution.
        """
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        self.oracle = oracle
        self.n_steps = n_steps
        self.success_threshold = success_threshold
        self.early_stop_threshold = early_stop_threshold
        self.peptide_length = peptide_length
        self.start_peptides = start_peptides
        if start_peptides is not None:
            bad = [p for p in start_peptides if len(p) != peptide_length]
            if bad:
                raise ValueError(f"start peptides of wrong length: {bad[:3]}")
            self._start_pool = np.stack([to_indices(p) for p in start_peptides])

    # -- start states --------------------------------------------------------

    def reset(self, batch_size: int, rng: np.random.Generator) -> Rollout:
        if self.start_peptides is None:
            seqs = rng.integers(
                0, N_AA, size=(batch_size, self.peptide_length), dtype=np.int64
            )
        else:
            picks = rng.integers(0, len(self._start_pool), size=batch_size)
            seqs = self._start_pool[picks].copy()
        return Rollout(seqs=seqs)

    # -- dynamics ------------------------------------------------------------

    def action_mask(self, seqs: np.ndarray) -> np.ndarray:
        """(B, L, N_AA) bool: True where the substitution is legal.

        Illegal means "the amino acid already there", which would make the action
        a no-op and let the policy waste steps.
        """
        mask = np.ones((*seqs.shape, N_AA), dtype=bool)
        b, pos = np.meshgrid(
            np.arange(seqs.shape[0]), np.arange(seqs.shape[1]), indexing="ij"
        )
        mask[b, pos, seqs] = False
        return mask

    def step(
        self, rollout: Rollout, positions: np.ndarray, amino_acids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply one mutation to every active episode.

        Args:
          positions: (B,) int, position to mutate.
          amino_acids: (B,) int, new amino acid. Must differ from the current one
            at `positions` for every active episode.

        Returns:
          (reward, newly_done), both (B,). Reward is 0 for episodes that did not
          terminate on this step, and the oracle score for those that did.
        """
        if rollout.done:
            raise RuntimeError("step() called on a finished rollout")
        active = rollout.active
        idx = np.flatnonzero(active)
        pos = np.asarray(positions, dtype=np.int64)[idx]
        new_aa = np.asarray(amino_acids, dtype=np.int64)[idx]

        if pos.size and (pos.min() < 0 or pos.max() >= self.peptide_length):
            raise ValueError("position out of range")
        if new_aa.size and (new_aa.min() < 0 or new_aa.max() >= N_AA):
            raise ValueError("amino acid out of range")
        current = rollout.seqs[idx, pos]
        if np.any(current == new_aa):
            raise ValueError(
                "action would substitute an amino acid for itself; the policy "
                "must mask the current amino acid"
            )

        rollout.seqs[idx, pos] = new_aa
        rollout.t += 1

        # Who needs a score? At the last step, everyone still active. Before
        # that, everyone still active only if early stopping is on.
        last_step = rollout.t >= self.n_steps
        reward = np.zeros(active.shape[0], dtype=np.float64)
        newly_done = np.zeros(active.shape[0], dtype=bool)

        if not last_step and self.early_stop_threshold is None:
            return reward, newly_done

        scores = self.oracle.score([to_string(rollout.seqs[i]) for i in idx])

        if last_step:
            stop = np.ones(idx.size, dtype=bool)
        else:
            stop = scores > self.early_stop_threshold

        stopped = idx[stop]
        reward[stopped] = scores[stop]
        newly_done[stopped] = True
        rollout.rewards[stopped] = scores[stop]
        rollout.active[stopped] = False
        return reward, newly_done
