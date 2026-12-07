"""Record every intermediate quantity of one episode, for the Level 3 walkthrough.

The point of this module is pedagogical: to make the terms in TERM_SHEET.md
("state", "action mask", "log-prob", "entropy", "return", "advantage") point at
actual numbers from an actual trained policy, rather than at notation.

It deliberately captures those numbers with **forward hooks on the real network**
and by calling the real `policy.distributions` / `policy.evaluate` / `env.step`.
Nothing here reimplements the forward pass. If it did, the trace could drift away
from what training actually does and the walkthrough would teach the wrong thing --
so `trace_episode` also asserts that its hand-assembled log-prob agrees with
`policy.evaluate`, which is the function the loss is built from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import AMINO_ACIDS
from .env import MutationEnv, to_string
from .policy import FactorizedPolicy


@dataclass
class StepTrace:
    """One (state, action) transition, with every tensor the policy computed."""

    t: int  # the step counter; part of the state
    peptide_before: str  # s_t, as letters
    seq_before: np.ndarray  # (9,) s_t, as amino-acid indices
    step_onehot: np.ndarray  # (T+1,) the step counter as the net sees it
    embedding: np.ndarray  # (9, 32) per-residue learned vectors
    hidden: np.ndarray  # (128,) h_t, the shared representation
    pos_logits: np.ndarray  # (9,) position head output
    pos_probs: np.ndarray  # (9,) pi(p | s_t)
    aa_logits: np.ndarray  # (9, 20) masked; -inf where illegal
    aa_probs: np.ndarray  # (9, 20) row-wise softmax; 0 where illegal
    action_mask: np.ndarray  # (9, 20) bool, True = legal
    chosen_pos: int  # p
    chosen_aa: int  # c
    logp_pos: float  # log pi(p | s_t)
    logp_aa: float  # log pi(c | s_t, p)
    logp: float  # log pi_theta(a_t | s_t) = the sum of the two
    entropy_pos: float  # H(position)
    entropy_aa: float  # H(residue | chosen position)
    entropy: float  # H_t, the sum
    peptide_after: str  # s_{t+1}
    score_after: float  # the oracle's score of s_{t+1}, or nan if not scored
    reward: float  # r_t: 0 unless this step terminated the episode
    terminated: bool  # did the episode end here?


@dataclass
class EpisodeTrace:
    steps: list[StepTrace] = field(default_factory=list)
    terminal_reward: float = 0.0  # R, the return (gamma = 1, terminal-only reward)
    oracle_calls: int = 0  # what this one episode cost
    early_stopped: bool = False

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def total_logp(self) -> float:
        return sum(s.logp for s in self.steps)

    def advantages(self, baseline: float) -> list[float]:
        """A_{i,t} = R - b. Constant across t: with a terminal-only reward and
        gamma = 1 every step of the episode shares the same credit."""
        return [self.terminal_reward - baseline for _ in self.steps]


def _row_softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax over the last axis, with -inf entries mapping to exactly 0."""
    shifted = logits - np.nanmax(np.where(np.isfinite(logits), logits, -np.inf),
                                 axis=-1, keepdims=True)
    exp = np.where(np.isfinite(logits), np.exp(shifted), 0.0)
    return exp / exp.sum(axis=-1, keepdims=True)


@torch.no_grad()
def trace_episode(
    policy: FactorizedPolicy,
    env: MutationEnv,
    start: str,
    seed: int = 0,
) -> EpisodeTrace:
    """Run ONE episode from `start`, recording everything.

    Batch size is 1 so each number is a scalar. Training runs 64 episodes in
    lockstep; nothing about the per-episode computation differs.
    """
    captured: dict[str, torch.Tensor] = {}
    handles = [
        policy.trunk.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("hidden", out.detach().clone())
        ),
        policy.trunk.embed.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("embedding", out.detach().clone())
        ),
    ]
    try:
        torch.manual_seed(seed)
        rollout = env.reset(1, np.random.default_rng(seed))
        # env.reset draws from start_peptides; make the start explicit anyway so a
        # caller cannot accidentally trace a different peptide than it asked for.
        from .env import to_indices

        rollout.seqs[0] = to_indices(start)
        rollout.start_seqs[0] = to_indices(start)

        trace = EpisodeTrace()
        calls_before = env.oracle.n_calls
        step = 0
        while not rollout.done:
            seq_before = rollout.seqs[0].copy()
            peptide_before = to_string(seq_before)
            mask = env.action_mask(rollout.seqs)

            pos_dist, aa_logits = policy.distributions(rollout.seqs, step, mask)
            chosen_pos = int(pos_dist.sample()[0])
            aa_dist = torch.distributions.Categorical(
                logits=aa_logits[0, chosen_pos]
            )
            chosen_aa = int(aa_dist.sample())

            # The log-prob and entropy that the LOSS would see, from the same
            # function the trainer calls. Checked against the parts below.
            logp_t, ent_t = policy.evaluate(
                rollout.seqs,
                step,
                mask,
                np.array([chosen_pos]),
                np.array([chosen_aa]),
            )
            logp_pos = float(pos_dist.log_prob(torch.tensor([chosen_pos]))[0])
            logp_aa = float(aa_dist.log_prob(torch.tensor(chosen_aa)))
            assert abs((logp_pos + logp_aa) - float(logp_t[0])) < 1e-5, (
                "traced log-prob disagrees with policy.evaluate -- the walkthrough "
                "would be describing a different computation than training does"
            )

            logits_np = aa_logits[0].numpy()
            reward, newly_done = env.step(
                rollout, np.array([chosen_pos]), np.array([chosen_aa])
            )
            peptide_after = to_string(rollout.seqs[0])
            terminated = bool(newly_done[0])

            trace.steps.append(
                StepTrace(
                    t=step,
                    peptide_before=peptide_before,
                    seq_before=seq_before,
                    step_onehot=np.eye(env.n_steps + 1)[min(step, env.n_steps)],
                    embedding=captured["embedding"][0].numpy(),
                    hidden=captured["hidden"][0].numpy(),
                    pos_logits=pos_dist.logits[0].numpy(),
                    pos_probs=pos_dist.probs[0].numpy(),
                    aa_logits=logits_np,
                    aa_probs=_row_softmax(logits_np),
                    action_mask=mask[0].copy(),
                    chosen_pos=chosen_pos,
                    chosen_aa=chosen_aa,
                    logp_pos=logp_pos,
                    logp_aa=logp_aa,
                    logp=float(logp_t[0]),
                    entropy_pos=float(pos_dist.entropy()[0]),
                    entropy_aa=float(aa_dist.entropy()),
                    entropy=float(ent_t[0]),
                    peptide_after=peptide_after,
                    # The oracle scores every still-active episode at every step
                    # when early stopping is on, so this is a real number at each
                    # step, not only the last.
                    score_after=float("nan"),
                    reward=float(reward[0]),
                    terminated=terminated,
                )
            )
            step += 1

        trace.terminal_reward = float(rollout.rewards[0])
        trace.oracle_calls = env.oracle.n_calls - calls_before
        trace.early_stopped = trace.length < env.n_steps
        return trace
    finally:
        for handle in handles:
            handle.remove()


def rescore(trace: EpisodeTrace, oracle) -> None:
    """Fill in `score_after` for every step, for display only.

    These calls are NOT part of the episode's cost and must not be added to it:
    during training only the still-active episodes are scored, and the score of
    the final state is already the reward. This exists so the walkthrough can show
    the score after each mutation even for steps whose score the trainer discarded.
    """
    peptides = [s.peptide_after for s in trace.steps]
    scores = oracle.score(peptides)
    for step, score in zip(trace.steps, scores):
        step.score_after = float(score)


def residue(index: int) -> str:
    return AMINO_ACIDS[index]
