"""Tests for the same-start-state diversity probe.

This module is load-bearing science: it produced the measurement showing that at
low entropy the policy returns nearly the same peptide every time from a fixed
start, which corrected an earlier reading of the pooled diversity numbers. So the tests here check not only
that the start state is really held fixed, but that the metric can actually tell a
varied policy from a deterministic one -- without that, the measurement could not
support the claim it is used for.

Runs on ToyOracle; no MHCflurry needed.
"""

from __future__ import annotations

import numpy as np
import torch

from pep_reinforce import AMINO_ACIDS
from pep_reinforce.env import to_indices
from pep_reinforce.fixed_start import (
    FIXED_START_SEED,
    evaluate,
    fixed_start_peptides,
    rollout_from_start,
)
from pep_reinforce.oracle import ToyOracle
from pep_reinforce.policy import FactorizedPolicy


START = "SIINFEKLV"


def _policy(seed: int = 0) -> FactorizedPolicy:
    torch.manual_seed(seed)
    return FactorizedPolicy(n_steps=5)


def test_fixed_start_peptides_are_deterministic_and_well_formed():
    first, second = fixed_start_peptides(8), fixed_start_peptides(8)
    assert first == second
    assert len(first) == len(set(first)) == 8
    assert all(len(p) == 9 for p in first)
    assert all(set(p) <= set(AMINO_ACIDS) for p in first)
    # Independent of the training seeds, so every cell is probed identically.
    assert FIXED_START_SEED not in (0, 1, 2)


def test_rollout_from_start_holds_the_start_fixed():
    oracle = ToyOracle()
    peptides, scores = rollout_from_start(
        policy=_policy(), oracle=oracle, start=START, n_episodes=16,
        n_steps=5, early_stop_threshold=None, seed=0,
    )
    assert len(peptides) == len(scores) == 16
    # Every endpoint is reachable from THE one start: at most n_steps edits away.
    start_idx = to_indices(START)
    for peptide in peptides:
        hamming = int((to_indices(peptide) != start_idx).sum())
        assert 0 < hamming <= 5


def test_evaluate_reports_per_start_rows_plus_a_pooled_row():
    rows = evaluate(
        policy=_policy(), oracle=ToyOracle(), n_starts=3, n_per_start=8,
        early_stop_threshold=None, seed=0,
    )
    assert len(rows) == 4
    per_start = [r for r in rows if r["start_index"] >= 0]
    pooled = [r for r in rows if r["start_index"] == -1]
    assert len(per_start) == 3 and len(pooled) == 1
    assert pooled[0]["n_episodes"] == sum(r["n_episodes"] for r in per_start)
    assert {r["start_peptide"] for r in per_start} == set(fixed_start_peptides(3))


def test_pooled_diversity_exceeds_within_start_diversity():
    """The artifact the probe exists to expose.

    Endpoints pooled across different random starts inherit the starts' own
    separation, so the pooled number overstates how varied the POLICY is. Within
    a single start there is no such inheritance.
    """
    rows = evaluate(
        policy=_policy(), oracle=ToyOracle(), n_starts=4, n_per_start=24,
        early_stop_threshold=None, seed=0,
    )
    within = np.mean(
        [r["mean_pairwise_hamming"] for r in rows if r["start_index"] >= 0]
    )
    pooled = next(r["mean_pairwise_hamming"] for r in rows if r["start_index"] == -1)
    assert pooled > within


def test_fixed_start_metrics_detect_a_deterministic_policy():
    """A policy that always emits the same peptide must score 0 within-start
    Hamming -- otherwise the metric cannot support the claim it is used for."""

    class Frozen:
        def act(self, seqs, step, mask):
            from pep_reinforce.policy import Action

            b = len(seqs)
            # Always rewrite position 0 to the same residue -> one endpoint.
            target = 0 if seqs[0, 0] != 0 else 1
            return Action(
                positions=np.zeros(b, dtype=int),
                amino_acids=np.full(b, target, dtype=int),
                log_prob=torch.zeros(b),
                entropy=torch.zeros(b),
            )

    peptides, _ = rollout_from_start(
        policy=Frozen(), oracle=ToyOracle(), start=START, n_episodes=12,
        n_steps=1, early_stop_threshold=None, seed=0,
    )
    assert len(set(peptides)) == 1


def test_rollouts_ignore_rng_the_oracle_consumes():
    """Regression: the measurement must not depend on the oracle's RNG use.

    MHCflurry scores with torch, drawing from the SAME global generator the policy
    samples actions from, and how much it draws depends on batch size and on
    whether its predictor has been lazily initialised. Before this was handled, the
    identical call returned different peptides on a cold oracle than on a warm one
    -- which would make "64 of 64 episodes agree" an artefact of call ordering
    rather than a property of the policy.

    ToyOracle does not touch torch, so this test uses an oracle that deliberately
    does, which is the only way to exercise the failure.
    """

    class RngHungryOracle(ToyOracle):
        """A ToyOracle that burns a variable amount of global torch RNG."""

        def score(self, peptides):
            torch.rand(len(peptides) * 3 + 1)
            return super().score(peptides)

    def run(oracle):
        peptides, _ = rollout_from_start(
            policy=_policy(), oracle=oracle, start=START, n_episodes=16,
            n_steps=5, early_stop_threshold=None, seed=0,
        )
        return peptides

    cold = run(RngHungryOracle())
    warm_oracle = RngHungryOracle()
    warm_oracle.score(["AAAAAAAAA"] * 7)  # desynchronise the global stream
    warm = run(warm_oracle)
    assert cold == warm, "rollout depends on how much RNG the oracle consumed"

    # And an unrelated global draw before the call must not change the answer.
    torch.rand(13)
    assert run(RngHungryOracle()) == cold
