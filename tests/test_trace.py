"""Tests for the episode-trace machinery behind the Level 3 walkthrough.

`trace.py` exists to EXPLAIN the training loop, so the thing worth testing is that
it describes the same computation the loss is built from. A trace that quietly
diverged from `policy.evaluate` would be a figure that teaches a computation this
project does not perform.

Nothing in the published results depends on this module -- but these tests do keep
it honest enough to build future case studies on, which is why it is tested at all
rather than treated as throwaway plotting code.

Runs on ToyOracle; no MHCflurry needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pep_reinforce import AMINO_ACIDS
from pep_reinforce.env import MutationEnv
from pep_reinforce.oracle import ToyOracle
from pep_reinforce.policy import FactorizedPolicy
from pep_reinforce.trace import rescore, trace_episode


START = "SIINFEKLV"


def _policy(seed: int = 0) -> FactorizedPolicy:
    torch.manual_seed(seed)
    return FactorizedPolicy(n_steps=5)


def _env(oracle=None, **kw) -> MutationEnv:
    return MutationEnv(
        oracle=oracle if oracle is not None else ToyOracle(),
        n_steps=5,
        start_peptides=[START],
        **kw,
    )


def test_trace_logprob_matches_the_loss_function():
    """The decomposition shown in the figure must equal what policy.evaluate gives.

    trace_episode asserts this internally; this test is the external guard, so a
    future refactor that breaks it fails here rather than silently producing a
    figure with wrong numbers on it.
    """
    policy, env = _policy(), _env()
    trace = trace_episode(policy, env, START, seed=0)
    assert trace.length >= 1
    for step in trace.steps:
        assert step.logp == pytest.approx(step.logp_pos + step.logp_aa, abs=1e-5)
        assert step.entropy == pytest.approx(
            step.entropy_pos + step.entropy_aa, abs=1e-5
        )
        recomputed, _ = policy.evaluate(
            step.seq_before[None, :],
            step.t,
            env.action_mask(step.seq_before[None, :]),
            np.array([step.chosen_pos]),
            np.array([step.chosen_aa]),
        )
        assert float(recomputed[0].detach()) == pytest.approx(step.logp, abs=1e-5)


def test_trace_starts_where_it_was_told_to():
    trace = trace_episode(_policy(), _env(), START, seed=3)
    assert trace.steps[0].peptide_before == START


def test_trace_chain_is_consistent_and_changes_one_residue_per_step():
    trace = trace_episode(_policy(), _env(), START, seed=1)
    for earlier, later in zip(trace.steps, trace.steps[1:]):
        assert earlier.peptide_after == later.peptide_before
    for step in trace.steps:
        before, after = step.peptide_before, step.peptide_after
        differing = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        assert differing == [step.chosen_pos]
        assert after[step.chosen_pos] == AMINO_ACIDS[step.chosen_aa]
        # The action mask forbids no-ops, so the residue must actually change.
        assert before[step.chosen_pos] != after[step.chosen_pos]


def test_trace_masked_actions_have_exactly_zero_probability():
    """Not "small" -- exactly 0. That is the difference between masking and
    penalising, and it is the claim the figure makes in print."""
    trace = trace_episode(_policy(), _env(), START, seed=0)
    for step in trace.steps:
        assert step.action_mask.sum() == 9 * 19
        illegal = step.aa_probs[~step.action_mask]
        assert np.all(illegal == 0.0)
        assert np.all(np.isneginf(step.aa_logits[~step.action_mask]))
        np.testing.assert_allclose(step.aa_probs.sum(axis=1), 1.0, atol=1e-5)


def test_trace_rewards_are_terminal_only():
    trace = trace_episode(_policy(), _env(), START, seed=0)
    assert all(step.reward == 0.0 for step in trace.steps[:-1])
    assert trace.steps[-1].reward == pytest.approx(trace.terminal_reward)
    # gamma = 1 and a terminal-only reward: every step shares one advantage.
    advantages = trace.advantages(baseline=0.5)
    assert len(set(advantages)) == 1


def test_trace_is_reproducible_for_a_seed():
    a = trace_episode(_policy(), _env(), START, seed=7)
    b = trace_episode(_policy(), _env(), START, seed=7)
    assert [s.peptide_after for s in a.steps] == [s.peptide_after for s in b.steps]
    assert a.terminal_reward == b.terminal_reward


def test_trace_leaves_no_forward_hooks_behind():
    """The hooks capture activations; leaking one would slow and perturb training."""
    policy = _policy()
    trace_episode(policy, _env(), START, seed=0)
    assert not policy.trunk._forward_hooks
    assert not policy.trunk.embed._forward_hooks


def test_rescore_does_not_change_the_recorded_reward():
    oracle = ToyOracle()
    trace = trace_episode(_policy(), _env(oracle), START, seed=0)
    reward_before = trace.terminal_reward
    rescore(trace, oracle)
    assert trace.terminal_reward == reward_before
    assert np.isfinite([s.score_after for s in trace.steps]).all()
    # The final step's displayed score IS the reward, not a second opinion.
    assert trace.steps[-1].score_after == pytest.approx(reward_before, abs=1e-9)
