"""Factorized policy and value network.

The action is a pair (position, new amino acid), so the policy has two heads: a
position head over the 9 positions, and an amino-acid head read at the *chosen*
position. That is what "amino-acid head conditioned on the chosen position"
means here, and it needs only one forward pass.

All of the numerics that are easy to get wrong -- log-softmax, log-probs,
entropy, masking -- are left to `torch.distributions.Categorical`. Nothing in
this file reimplements them. The only thing this project writes by hand is the
REINFORCE update itself, in `reinforce.py`, because the baseline and entropy
switches are the object of study.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from . import N_AA
from .env import PEPTIDE_LENGTH

EMBED_DIM = 32
HIDDEN = 128


def encode(
    seqs: np.ndarray, step: int, n_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, L) peptide indices + the step count -> network inputs.

    Episodes run in lockstep, so every episode in the batch is at the same step
    and one scalar is enough. The step count is part of the state because with
    gamma = 1, a terminal-only reward and a fixed horizon, "how many mutations
    remain" changes the optimal action.
    """
    seq_t = torch.as_tensor(seqs, dtype=torch.long)
    onehot = torch.zeros(seq_t.shape[0], n_steps + 1, dtype=torch.float32)
    onehot[:, min(step, n_steps)] = 1.0
    return seq_t, onehot


class _Trunk(nn.Module):
    """Per-residue embedding -> flatten -> one hidden layer.

    Peptides are fixed-length 9-mers, so there is no variable-length structure a
    recurrent net would buy; an MLP is smaller and ~6 ms per update on CPU.
    """

    def __init__(
        self,
        n_steps: int,
        peptide_length: int = PEPTIDE_LENGTH,
        embed_dim: int = EMBED_DIM,
        hidden: int = HIDDEN,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(N_AA, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(peptide_length * embed_dim + n_steps + 1, hidden),
            nn.ReLU(),
        )

    def forward(self, seqs: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        flat = self.embed(seqs).flatten(1)
        return self.net(torch.cat([flat, steps], dim=1))


@dataclass
class Action:
    """One sampled batch of actions, with the quantities REINFORCE needs."""

    positions: np.ndarray  # (B,) int
    amino_acids: np.ndarray  # (B,) int
    log_prob: torch.Tensor  # (B,) differentiable
    entropy: torch.Tensor  # (B,) differentiable


class FactorizedPolicy(nn.Module):
    def __init__(
        self,
        n_steps: int = 5,
        peptide_length: int = PEPTIDE_LENGTH,
        embed_dim: int = EMBED_DIM,
        hidden: int = HIDDEN,
    ) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.peptide_length = peptide_length
        self.trunk = _Trunk(n_steps, peptide_length, embed_dim, hidden)
        self.pos_head = nn.Linear(hidden, peptide_length)
        self.aa_head = nn.Linear(hidden, peptide_length * N_AA)

    def logits(
        self, seqs: torch.Tensor, steps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(seqs, steps)
        pos_logits = self.pos_head(h)
        aa_logits = self.aa_head(h).view(-1, self.peptide_length, N_AA)
        return pos_logits, aa_logits

    def distributions(
        self, seqs: np.ndarray, step: int, mask: np.ndarray
    ) -> tuple[Categorical, torch.Tensor]:
        """Position distribution and the masked per-position amino-acid logits.

        `mask` is (B, L, N_AA) from `MutationEnv.action_mask`: False exactly at
        the amino acid already present. Setting those logits to -inf makes the
        probability of a no-op substitution exactly zero, not merely small.

        Every position has 19 legal substitutions, so the position head needs no
        mask of its own.
        """
        seq_t, step_t = encode(seqs, step, self.n_steps)
        pos_logits, aa_logits = self.logits(seq_t, step_t)
        mask_t = torch.as_tensor(np.asarray(mask), dtype=torch.bool)
        aa_logits = aa_logits.masked_fill(~mask_t, float("-inf"))
        return Categorical(logits=pos_logits), aa_logits

    def act(self, seqs: np.ndarray, step: int, mask: np.ndarray) -> Action:
        pos_dist, aa_logits = self.distributions(seqs, step, mask)
        positions = pos_dist.sample()
        rows = torch.arange(len(positions))
        aa_dist = Categorical(logits=aa_logits[rows, positions])
        amino_acids = aa_dist.sample()
        return Action(
            positions=positions.numpy(),
            amino_acids=amino_acids.numpy(),
            log_prob=pos_dist.log_prob(positions) + aa_dist.log_prob(amino_acids),
            entropy=pos_dist.entropy() + aa_dist.entropy(),
        )

    def evaluate(
        self,
        seqs: np.ndarray,
        step: int,
        mask: np.ndarray,
        positions: np.ndarray,
        amino_acids: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-prob and entropy of *given* actions. Used by the tests."""
        pos_dist, aa_logits = self.distributions(seqs, step, mask)
        pos_t = torch.as_tensor(positions, dtype=torch.long)
        aa_t = torch.as_tensor(amino_acids, dtype=torch.long)
        aa_dist = Categorical(logits=aa_logits[torch.arange(len(pos_t)), pos_t])
        return (
            pos_dist.log_prob(pos_t) + aa_dist.log_prob(aa_t),
            pos_dist.entropy() + aa_dist.entropy(),
        )


class ValueNet(nn.Module):
    """V(s) for the `value` baseline mode, trained by MSE on episode returns.

    Deliberately a *separate* network with its own optimizer rather than a head
    on the policy trunk: a shared trunk would let critic learning reshape the
    policy's features, which would confound the baseline ablation we are running.
    """

    def __init__(
        self,
        n_steps: int = 5,
        peptide_length: int = PEPTIDE_LENGTH,
        embed_dim: int = EMBED_DIM,
        hidden: int = HIDDEN,
    ) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.trunk = _Trunk(n_steps, peptide_length, embed_dim, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seqs: np.ndarray, step: int) -> torch.Tensor:
        seq_t, step_t = encode(seqs, step, self.n_steps)
        return self.head(self.trunk(seq_t, step_t)).squeeze(-1)
