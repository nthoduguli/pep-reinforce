"""Tests that pin the REINFORCE estimator itself.

The course advice is not to implement RL algorithms yourself. This project does
write its own update, because the baseline and entropy switches are the object of
study and no library exposes them -- so these tests are the part that honours the
advice: they check the estimator's maths rather than trusting it.

All of them use ToyOracle, so the whole file runs in seconds without MHCflurry.
"""

import numpy as np
import pytest
import torch

from pep_reinforce import N_AA
from pep_reinforce.env import MutationEnv, PEPTIDE_LENGTH, to_indices, to_string
from pep_reinforce.oracle import ToyOracle
from pep_reinforce.policy import FactorizedPolicy, ValueNet
from pep_reinforce.reinforce import Batch, TrainConfig, Trainer


def make_policy(n_steps=5, seed=0):
    torch.manual_seed(seed)
    return FactorizedPolicy(n_steps=n_steps)


def single_state():
    env = MutationEnv(oracle=ToyOracle(), n_steps=1)
    seqs = to_indices("AAAAAAAAA")[None, :]
    return env, seqs, env.action_mask(seqs)


# -- masking -----------------------------------------------------------------


def test_masked_action_has_exactly_zero_probability():
    """Not merely small: a no-op substitution must be impossible."""
    env, seqs, mask = single_state()
    policy = make_policy()
    _, aa_logits = policy.distributions(seqs, 0, mask)
    probs = torch.softmax(aa_logits[0], dim=-1)
    for pos in range(PEPTIDE_LENGTH):
        current = seqs[0, pos]
        assert probs[pos, current].item() == 0.0
        assert (probs[pos] > 0).sum().item() == N_AA - 1


def test_log_probs_normalize_over_the_171_legal_actions():
    env, seqs, mask = single_state()
    policy = make_policy()
    pos_dist, aa_logits = policy.distributions(seqs, 0, mask)
    pos_logp = torch.log_softmax(pos_dist.logits, dim=-1)[0]
    aa_logp = torch.log_softmax(aa_logits[0], dim=-1)
    joint = pos_logp[:, None] + aa_logp
    legal = torch.as_tensor(mask[0], dtype=torch.bool)
    total = joint[legal].exp().sum().item()
    assert legal.sum().item() == PEPTIDE_LENGTH * (N_AA - 1) == 171
    assert total == pytest.approx(1.0, abs=1e-5)


def test_sampled_actions_are_always_legal():
    env, seqs, mask = single_state()
    policy = make_policy()
    batch = np.repeat(seqs, 256, axis=0)
    action = policy.act(batch, 0, env.action_mask(batch))
    current = batch[np.arange(256), action.positions]
    assert (current != action.amino_acids).all()


# -- entropy -----------------------------------------------------------------


def test_uniform_policy_entropy_is_log9_plus_log19():
    """With zeroed heads the policy is exactly uniform over legal actions."""
    env, seqs, mask = single_state()
    policy = make_policy()
    with torch.no_grad():
        for head in (policy.pos_head, policy.aa_head):
            head.weight.zero_()
            head.bias.zero_()
    _, entropy = policy.evaluate(seqs, 0, mask, np.array([0]), np.array([1]))
    expected = np.log(PEPTIDE_LENGTH) + np.log(N_AA - 1)
    assert float(entropy[0].detach()) == pytest.approx(expected, abs=1e-5)


def test_entropy_falls_when_the_policy_sharpens():
    env, seqs, mask = single_state()
    policy = make_policy()
    _, before = policy.evaluate(seqs, 0, mask, np.array([0]), np.array([1]))
    before = before.detach()
    with torch.no_grad():
        policy.pos_head.weight.mul_(0.0)
        policy.pos_head.bias.copy_(torch.tensor([9.0] + [0.0] * 8))
    _, after = policy.evaluate(seqs, 0, mask, np.array([0]), np.array([1]))
    after = after.detach()
    assert float(after[0]) < float(before[0])


# -- the estimator -----------------------------------------------------------


def exact_expected_gradient(policy, seqs, mask, rewards, baseline):
    """The REINFORCE gradient in *closed form*, summed over all 171 actions.

    sum_a pi(a) * grad log pi(a) * (R(a) - b), with pi(a) detached. Enumerating
    the action space makes this exact, so the baseline-invariance check below has
    no Monte Carlo error to hide behind.
    """
    pos_dist, aa_logits = policy.distributions(seqs, 0, mask)
    pos_logp = torch.log_softmax(pos_dist.logits, dim=-1)[0]
    aa_logp = torch.log_softmax(aa_logits[0], dim=-1)
    joint = pos_logp[:, None] + aa_logp

    legal = torch.as_tensor(mask[0], dtype=torch.bool)
    # Illegal entries carry -inf, and 0 * -inf is nan, so zero them explicitly.
    # Their probability is 0, so dropping them changes nothing.
    safe_logp = torch.where(legal, joint, torch.zeros_like(joint))
    probs = torch.where(legal, joint.exp(), torch.zeros_like(joint)).detach()

    weight = probs * (torch.as_tensor(rewards, dtype=torch.float32) - baseline)
    objective = (weight.detach() * safe_logp).sum()
    grads = torch.autograd.grad(objective, list(policy.parameters()), allow_unused=True)
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, policy.parameters())
        ]
    )


def all_action_rewards(oracle, seqs):
    """(L, N_AA) toy reward of the peptide produced by each substitution."""
    rewards = np.zeros((PEPTIDE_LENGTH, N_AA))
    for pos in range(PEPTIDE_LENGTH):
        for aa in range(N_AA):
            mutated = seqs[0].copy()
            mutated[pos] = aa
            rewards[pos, aa] = oracle.score([to_string(mutated)])[0]
    return rewards


def test_baseline_leaves_the_expected_gradient_unchanged():
    """SPEC.md's test: `none` and `moving_avg` agree in expectation.

    This is the identity the whole baseline ablation rests on --
    E[grad log pi] = 0, so subtracting any constant b changes the variance of
    the estimator but not its mean. If this ever fails, the ablation is
    measuring a bug rather than variance reduction.
    """
    oracle = ToyOracle()
    env, seqs, mask = single_state()
    policy = make_policy()
    rewards = all_action_rewards(oracle, seqs)

    g_none = exact_expected_gradient(policy, seqs, mask, rewards, baseline=0.0)
    legal = np.asarray(mask[0], dtype=bool)
    for b in (float(rewards[legal].mean()), 0.5, -3.0):
        g_other = exact_expected_gradient(policy, seqs, mask, rewards, baseline=b)
        assert torch.allclose(g_none, g_other, atol=1e-5), f"baseline b={b} shifted it"
    assert g_none.abs().sum() > 0, "gradient is trivially zero; test proves nothing"


def test_per_episode_loss_ignores_inactive_steps():
    """An episode that stopped early must contribute only the steps it took."""
    cfg = TrainConfig(n_episodes=3, n_steps=2, early_stop_threshold=None)
    trainer = Trainer(cfg, oracle=ToyOracle())
    log_probs = [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([1.0, 1.0, 1.0])]
    # Episode 1 is inactive on the second step: it stopped after one mutation.
    masks = [
        np.array([True, True, True]),
        np.array([True, False, True]),
    ]
    batch = Batch(
        returns=np.array([1.0, 1.0, 1.0]),
        peptides=["AAAAAAAAA"] * 3,
        log_probs=log_probs,
        entropies=log_probs,
        values=[],
        masks=masks,
    )
    advantages = [torch.ones(3), torch.ones(3)]
    per_episode = trainer._per_episode_loss(batch, advantages)
    assert per_episode.tolist() == [-2.0, -1.0, -2.0]
    assert batch.episode_lengths.tolist() == [2, 1, 2]


def test_grad_variance_is_zero_for_identical_episodes():
    """A sanity anchor: no spread between episodes means no variance."""
    cfg = TrainConfig(n_episodes=4, n_steps=1)
    trainer = Trainer(cfg, oracle=ToyOracle())
    shared = trainer.policy.pos_head.bias.sum()
    per_episode = shared.expand(4)
    var, norm = trainer._grad_variance(per_episode)
    assert var == pytest.approx(0.0, abs=1e-10)
    assert norm > 0


# -- end to end --------------------------------------------------------------


@pytest.mark.parametrize("baseline", ["none", "moving_avg", "value"])
def test_learns_a_toy_objective(baseline):
    """Every baseline mode must improve on a reward with a known optimum."""
    cfg = TrainConfig(
        baseline=baseline,
        entropy_coef=0.01,
        n_steps=5,
        n_episodes=64,
        budget=15000,
        seed=0,
        grad_var_every=1000,  # not what this test measures
    )
    rows = Trainer(cfg, oracle=ToyOracle()).run()
    first = np.mean([r["mean_reward"] for r in rows[:5]])
    last = np.mean([r["mean_reward"] for r in rows[-5:]])
    assert last > first, f"{baseline} did not improve: {first:.3f} -> {last:.3f}"


def test_budget_is_never_exceeded_and_no_update_is_partial():
    cfg = TrainConfig(n_steps=5, n_episodes=64, budget=9000, seed=0)
    trainer = Trainer(cfg, oracle=ToyOracle())
    rows = trainer.run()
    assert trainer.oracle.n_calls <= cfg.budget
    # Every row is a whole batch, so episode counts advance by exactly n_episodes.
    assert [r["episodes"] for r in rows] == [
        cfg.n_episodes * (i + 1) for i in range(len(rows))
    ]


def test_seeded_runs_are_reproducible():
    def run(seed):
        cfg = TrainConfig(n_steps=5, n_episodes=32, budget=6000, seed=seed)
        return Trainer(cfg, oracle=ToyOracle()).run()

    a, b, c = run(0), run(0), run(1)
    assert [r["mean_reward"] for r in a] == [r["mean_reward"] for r in b]
    assert [r["mean_reward"] for r in a] != [r["mean_reward"] for r in c]


def test_value_baseline_uses_a_separate_network():
    """A shared trunk would let critic learning reshape policy features."""
    cfg = TrainConfig(baseline="value", n_steps=5)
    trainer = Trainer(cfg, oracle=ToyOracle())
    assert isinstance(trainer.value_net, ValueNet)
    policy_params = {id(p) for p in trainer.policy.parameters()}
    value_params = {id(p) for p in trainer.value_net.parameters()}
    assert policy_params.isdisjoint(value_params)


def test_no_value_net_unless_requested():
    for mode in ("none", "moving_avg"):
        trainer = Trainer(TrainConfig(baseline=mode), oracle=ToyOracle())
        assert trainer.value_net is None


def test_rejects_unknown_baseline_mode():
    with pytest.raises(ValueError, match="baseline must be one of"):
        TrainConfig(baseline="gae")


# -- checkpointing -----------------------------------------------------------
#
# save_checkpoint is what makes a trained policy answerable to questions the
# training log cannot answer. Tested here, with the rest of Trainer.

def test_checkpoint_round_trips(tmp_path):
    cfg = TrainConfig(baseline="value", entropy_coef=0.05, budget=400, seed=0)
    trainer = Trainer(cfg, oracle=ToyOracle())
    trainer.run()
    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(path)

    payload = torch.load(path, weights_only=False)
    assert payload["config"]["baseline"] == "value"
    assert payload["config"]["entropy_coef"] == 0.05
    assert payload["oracle_calls"] == trainer.oracle.n_calls
    assert "value_net" in payload  # the critic travels with the policy

    restored = FactorizedPolicy(
        n_steps=cfg.n_steps, embed_dim=cfg.embed_dim, hidden=cfg.hidden
    )
    restored.load_state_dict(payload["policy"])
    seqs = to_indices("SIINFEKLV")[None, :]
    mask = MutationEnv(oracle=ToyOracle()).action_mask(seqs)
    for net in (trainer.policy, restored):
        net.eval()
    with torch.no_grad():
        a, _ = trainer.policy.distributions(seqs, 0, mask)
        b, _ = restored.distributions(seqs, 0, mask)
    torch.testing.assert_close(a.logits, b.logits)


def test_checkpoint_omits_the_critic_when_there_is_none(tmp_path):
    trainer = Trainer(
        TrainConfig(baseline="moving_avg", budget=400, seed=0), oracle=ToyOracle()
    )
    trainer.run()
    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(path)
    assert "value_net" not in torch.load(path, weights_only=False)

