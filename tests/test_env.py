"""Tests for the mutation MDP. These use ToyOracle, so no MHCflurry needed."""

import numpy as np
import pytest

from pep_reinforce import AMINO_ACIDS, N_AA
from pep_reinforce.baselines import random_mutation, sample_legal_action
from pep_reinforce.env import MutationEnv, PEPTIDE_LENGTH, to_indices, to_string
from pep_reinforce.oracle import OracleBudgetExceeded, ToyOracle


def make_env(**kwargs):
    """Env with early stopping OFF unless a test asks for it.

    The class default is early_stop_threshold=0.75 (see test_default_is_early_
    stopping); tests that want the fixed-horizon dynamics say so explicitly so
    they keep testing what their names claim.
    """
    kwargs.setdefault("early_stop_threshold", None)
    return MutationEnv(oracle=ToyOracle(), **kwargs)


def test_default_is_early_stopping_at_the_success_threshold():
    env = MutationEnv(oracle=ToyOracle())
    assert env.early_stop_threshold == 0.75
    assert env.success_threshold == 0.75


def test_string_index_roundtrip():
    pep = "YLLPAIVHV"
    assert to_string(to_indices(pep)) == pep


# -- mutation mechanics -----------------------------------------------------


def test_mutation_changes_exactly_one_position_and_never_to_itself():
    env = make_env(n_steps=5)
    rng = np.random.default_rng(0)
    rollout = env.reset(64, rng)
    for _ in range(5):
        before = rollout.seqs.copy()
        pos, new_aa = sample_legal_action(rollout.seqs, rng)
        env.step(rollout, pos, new_aa)
        diff = before != rollout.seqs
        assert (diff.sum(axis=1) == 1).all(), "more than one position changed"
        changed_pos = diff.argmax(axis=1)
        assert (changed_pos == pos).all(), "a position other than the chosen one moved"
        rows = np.arange(len(pos))
        assert (rollout.seqs[rows, pos] != before[rows, pos]).all()


def test_sampled_actions_are_always_legal():
    rng = np.random.default_rng(1)
    seqs = rng.integers(0, N_AA, size=(2000, PEPTIDE_LENGTH))
    pos, new_aa = sample_legal_action(seqs, rng)
    assert (seqs[np.arange(len(pos)), pos] != new_aa).all()
    assert new_aa.min() >= 0 and new_aa.max() < N_AA


def test_sampled_actions_are_uniform_over_legal_pairs():
    """sample_legal_action must not bias toward particular amino acids."""
    rng = np.random.default_rng(2)
    seqs = np.zeros((40000, PEPTIDE_LENGTH), dtype=np.int64)  # all alanine
    _, new_aa = sample_legal_action(seqs, rng)
    counts = np.bincount(new_aa, minlength=N_AA)
    assert counts[0] == 0, "substituted alanine for alanine"
    expected = len(new_aa) / (N_AA - 1)
    assert np.abs(counts[1:] - expected).max() < 0.15 * expected


def test_step_rejects_a_no_op_substitution():
    env = make_env()
    rollout = env.reset(4, np.random.default_rng(0))
    same = rollout.seqs[:, 3]
    with pytest.raises(ValueError, match="itself"):
        env.step(rollout, np.full(4, 3), same)


def test_step_rejects_out_of_range_actions():
    env = make_env()
    rollout = env.reset(2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="position"):
        env.step(rollout, np.full(2, PEPTIDE_LENGTH), np.zeros(2, dtype=int))
    with pytest.raises(ValueError, match="amino acid"):
        env.step(rollout, np.zeros(2, dtype=int), np.full(2, N_AA))


def test_action_mask_excludes_exactly_the_current_amino_acid():
    env = make_env()
    rollout = env.reset(8, np.random.default_rng(0))
    mask = env.action_mask(rollout.seqs)
    assert mask.shape == (8, PEPTIDE_LENGTH, N_AA)
    assert (mask.sum(axis=-1) == N_AA - 1).all()
    b, pos = np.meshgrid(np.arange(8), np.arange(PEPTIDE_LENGTH), indexing="ij")
    assert not mask[b, pos, rollout.seqs].any()


# -- termination and reward -------------------------------------------------


def test_terminates_after_exactly_n_steps_without_early_stopping():
    env = make_env(n_steps=5)
    rng = np.random.default_rng(0)
    rollout = env.reset(16, rng)
    for step in range(1, 6):
        pos, new_aa = sample_legal_action(rollout.seqs, rng)
        reward, newly_done = env.step(rollout, pos, new_aa)
        if step < 5:
            assert not rollout.done
            assert not newly_done.any()
            assert (reward == 0).all(), "reward must be 0 before termination"
        else:
            assert rollout.done
            assert newly_done.all()
            # The terminal reward is the oracle score, which ToyOracle may put at
            # 0.0 for a peptide matching no motif position -- so check it is the
            # recorded score, not that it is positive.
            assert np.array_equal(reward, rollout.rewards)
    assert not np.isnan(rollout.rewards).any()
    assert ((rollout.rewards >= 0) & (rollout.rewards <= 1)).all()


def test_one_oracle_call_per_episode_without_early_stopping():
    oracle = ToyOracle()
    env = MutationEnv(oracle=oracle, n_steps=5, early_stop_threshold=None)
    random_mutation(env, 64, np.random.default_rng(0))
    assert oracle.n_calls == 64


def test_early_stopping_ends_episodes_above_the_threshold():
    # ToyOracle scores the fraction of positions matching its motif, so starting
    # one mutation away from the motif guarantees a 1.0 score after that mutation.
    motif = "YLLPAIVHV"
    oracle = ToyOracle(motif=motif)
    env = MutationEnv(oracle=oracle, n_steps=5, early_stop_threshold=0.75)
    start = "A" + motif[1:]
    rollout = env.reset(1, np.random.default_rng(0))
    rollout.seqs[0] = to_indices(start)
    reward, newly_done = env.step(
        rollout, np.array([0]), np.array([AMINO_ACIDS.index("Y")])
    )
    assert newly_done[0] and rollout.done
    assert reward[0] == 1.0
    assert rollout.t == 1, "stopped after one mutation, not five"
    assert oracle.n_calls == 1


def test_early_stopping_costs_up_to_n_steps_calls_per_episode():
    """The documented cost of early stopping: a score at every step."""
    oracle = ToyOracle()
    env = MutationEnv(oracle=oracle, n_steps=5, early_stop_threshold=1.01)  # never
    random_mutation(env, 10, np.random.default_rng(0))
    assert oracle.n_calls == 50


def test_step_on_finished_rollout_raises():
    env = make_env(n_steps=1)
    rng = np.random.default_rng(0)
    rollout = env.reset(2, rng)
    pos, new_aa = sample_legal_action(rollout.seqs, rng)
    env.step(rollout, pos, new_aa)
    with pytest.raises(RuntimeError, match="finished"):
        env.step(rollout, pos, new_aa)


# -- start states -----------------------------------------------------------


def test_start_peptides_pool_is_used():
    pool = ["YLLPAIVHV", "NLVPMVATV"]
    env = MutationEnv(oracle=ToyOracle(), start_peptides=pool)
    rollout = env.reset(32, np.random.default_rng(0))
    starts = {to_string(s) for s in rollout.start_seqs}
    assert starts <= set(pool)
    assert len(starts) == 2, "both start peptides should appear in 32 draws"


def test_start_peptides_of_wrong_length_rejected():
    with pytest.raises(ValueError, match="length"):
        MutationEnv(oracle=ToyOracle(), start_peptides=["TOOSHORT"])


# -- oracle -----------------------------------------------------------------


def test_oracle_counts_every_peptide():
    oracle = ToyOracle()
    oracle.score(["AAAAAAAAA"] * 7)
    assert oracle.n_calls == 7


def test_oracle_cache_is_off_by_default():
    oracle = ToyOracle()
    oracle.score(["AAAAAAAAA"] * 7)
    assert oracle.n_cache_hits == 0
    cached = ToyOracle(cache=True)
    cached.score(["AAAAAAAAA"] * 7)
    assert cached.n_calls == 1 and cached.n_cache_hits == 6


def test_oracle_budget_is_enforced():
    oracle = ToyOracle(budget=10)
    oracle.score(["AAAAAAAAA"] * 10)
    assert oracle.calls_remaining == 0
    with pytest.raises(OracleBudgetExceeded):
        oracle.score(["CCCCCCCCC"])


# -- reproducibility --------------------------------------------------------


def test_seeded_runs_are_reproducible():
    def run(seed):
        env = MutationEnv(oracle=ToyOracle(), n_steps=5)
        return random_mutation(env, 32, np.random.default_rng(seed))

    a, b, c = run(0), run(0), run(1)
    assert a.peptides == b.peptides
    assert np.array_equal(a.scores, b.scores)
    assert a.peptides != c.peptides, "different seeds should differ"
