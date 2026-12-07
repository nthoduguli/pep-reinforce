"""REINFORCE with switchable baseline and entropy bonus.

    grad J = E[ sum_t grad log pi(a_t | s_t) * (R - b) ]

gamma = 1 and the reward is terminal-only, so the return of every step in an
episode is just that episode's final oracle score.

This update is written by hand rather than taken from a library because the
baseline mode and the entropy coefficient *are the experiment*. The nearest
library equivalent (Tianshou's `PGPolicy`) has neither a baseline switch nor an
entropy bonus, so it would supply only the `none`/`0.0` cell of the grid. All the
error-prone numerics are still delegated to `torch.distributions` and Adam; see
`policy.py`.

Deliberately absent: advantage normalization. Standardizing advantages subtracts
the batch mean, which *is* a baseline, and would make `none` behave like
`moving_avg` -- erasing the effect this project measures.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from .env import MutationEnv
from .metrics import summarize
from .oracle import MHCflurryOracle, Oracle
from .policy import FactorizedPolicy, ValueNet

BASELINE_MODES = ("none", "moving_avg", "value")


@dataclass
class TrainConfig:
    baseline: str = "moving_avg"
    entropy_coef: float = 0.0
    lr: float = 1e-3
    value_lr: float = 1e-3
    n_episodes: int = 64
    n_steps: int = 5
    budget: int = 256_000
    ema_decay: float = 0.9
    grad_var_every: int = 5
    seed: int = 0
    success_threshold: float = 0.75
    early_stop_threshold: float | None = 0.75
    embed_dim: int = 32
    hidden: int = 128
    # How many trailing batches of peptides to keep in memory. The CSV logs
    # aggregates only, but the anchor-motif check needs the peptides the
    # converged policy actually emits, and re-running the grid to get them
    # would cost more than holding 10 batches (640 peptides).
    keep_batches: int = 10

    def __post_init__(self) -> None:
        if self.baseline not in BASELINE_MODES:
            raise ValueError(
                f"baseline must be one of {BASELINE_MODES}, got {self.baseline!r}"
            )
        if self.entropy_coef < 0:
            raise ValueError("entropy_coef must be >= 0")

    @property
    def name(self) -> str:
        return f"{self.baseline}_e{self.entropy_coef:g}_s{self.seed}"


@dataclass
class Batch:
    """One batch of episodes, with the tensors the update needs."""

    returns: np.ndarray  # (B,) terminal oracle score
    peptides: list[str]  # (B,) final peptides
    log_probs: list[torch.Tensor]  # per step, (B,)
    entropies: list[torch.Tensor]  # per step, (B,)
    values: list[torch.Tensor]  # per step, (B,); empty unless baseline="value"
    masks: list[np.ndarray]  # per step, (B,) bool: active *before* that step
    seqs: list[np.ndarray] = field(default_factory=list)  # per step, (B, L)

    @property
    def episode_lengths(self) -> np.ndarray:
        return np.sum([m.astype(int) for m in self.masks], axis=0)


class Trainer:
    """Runs one configuration until the oracle-call budget is spent."""

    def __init__(self, config: TrainConfig, oracle: Oracle | None = None) -> None:
        self.cfg = config
        # Seed torch before constructing the nets so initialization is seeded too.
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)

        self.oracle = oracle if oracle is not None else MHCflurryOracle()
        self.oracle.budget = config.budget
        self.env = MutationEnv(
            oracle=self.oracle,
            n_steps=config.n_steps,
            success_threshold=config.success_threshold,
            early_stop_threshold=config.early_stop_threshold,
        )
        self.policy = FactorizedPolicy(
            n_steps=config.n_steps,
            embed_dim=config.embed_dim,
            hidden=config.hidden,
        )
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=config.lr)

        self.value_net = None
        self.value_opt = None
        if config.baseline == "value":
            self.value_net = ValueNet(
                n_steps=config.n_steps,
                embed_dim=config.embed_dim,
                hidden=config.hidden,
            )
            self.value_opt = torch.optim.Adam(
                self.value_net.parameters(), lr=config.value_lr
            )

        # None until the first batch: initializing the EMA at 0 would make every
        # early advantage positive and bias the first updates upward.
        self.ema: float | None = None
        self.n_episodes_done = 0
        self.cum_successes = 0.0
        self.calls_this_update = 0
        # (oracle_calls, peptides, returns) for the most recent batches.
        self.recent_batches: deque[tuple[int, list[str], np.ndarray]] = deque(
            maxlen=config.keep_batches
        )

    # -- rollout -------------------------------------------------------------

    def collect(self) -> Batch:
        calls_before = self.oracle.n_calls
        rollout = self.env.reset(self.cfg.n_episodes, self.rng)
        batch = Batch(
            returns=np.zeros(0), peptides=[], log_probs=[], entropies=[],
            values=[], masks=[],
        )
        step = 0
        while not rollout.done:
            # Act on the whole batch; the env applies only to active episodes and
            # inactive entries are masked out of the loss below.
            active_before = rollout.active.copy()
            seqs_before = rollout.seqs.copy()
            mask = self.env.action_mask(rollout.seqs)
            action = self.policy.act(rollout.seqs, step, mask)

            if self.value_net is not None:
                batch.values.append(self.value_net(seqs_before, step))

            batch.log_probs.append(action.log_prob)
            batch.entropies.append(action.entropy)
            batch.masks.append(active_before)
            batch.seqs.append(seqs_before)

            self.env.step(rollout, action.positions, action.amino_acids)
            step += 1

        batch.returns = rollout.rewards.copy()
        batch.peptides = rollout.peptides()
        self.n_episodes_done += self.cfg.n_episodes
        self.calls_this_update = self.oracle.n_calls - calls_before
        return batch

    # -- the update ----------------------------------------------------------

    def _advantages(self, batch: Batch) -> tuple[list[torch.Tensor], float]:
        """Per-step advantage tensors, detached, plus the baseline value logged."""
        returns = torch.as_tensor(batch.returns, dtype=torch.float32)
        n_steps = len(batch.log_probs)

        if self.cfg.baseline == "none":
            # b = 0, so the advantage is always >= 0: the gradient can only ever
            # raise the probability of actions that were taken. This is the
            # high-variance failure mode the ablation is meant to expose.
            return [returns] * n_steps, 0.0

        if self.cfg.baseline == "moving_avg":
            baseline = (
                float(batch.returns.mean()) if self.ema is None else float(self.ema)
            )
            return [returns - baseline] * n_steps, baseline

        values = [v.detach() for v in batch.values]
        mean_v = float(torch.cat(values).mean())
        return [returns - v for v in values], mean_v

    def _per_episode_loss(
        self, batch: Batch, advantages: list[torch.Tensor]
    ) -> torch.Tensor:
        """(B,) tensor: the REINFORCE loss contribution of each episode.

        Keeping it per-episode is what makes the gradient-variance estimate
        possible without a second rollout.
        """
        total = torch.zeros(self.cfg.n_episodes)
        for log_prob, adv, mask in zip(batch.log_probs, advantages, batch.masks):
            m = torch.as_tensor(mask, dtype=torch.float32)
            total = total - log_prob * adv * m
        return total

    def _grad_variance(self, per_episode: torch.Tensor) -> tuple[float, float]:
        """Total variance (1/B) sum_i ||g_i - gbar||^2 of per-episode gradients.

        The spec's wording ("variance of the per-episode gradient norm or of the
        gradient estimate") is ambiguous; the variance of a *norm* is not gradient
        variance, so we use the standard total variance of the gradient vectors.
        Costs one backward pass per episode, so it runs every `grad_var_every`
        updates -- affordable only because the oracle dominates runtime.
        """
        params = [p for p in self.policy.parameters() if p.requires_grad]
        grads = []
        for i in range(per_episode.shape[0]):
            g = torch.autograd.grad(
                per_episode[i], params, retain_graph=True, allow_unused=True
            )
            grads.append(
                torch.cat(
                    [
                        (gi if gi is not None else torch.zeros_like(p)).reshape(-1)
                        for gi, p in zip(g, params)
                    ]
                )
            )
        stacked = torch.stack(grads)
        centered = stacked - stacked.mean(dim=0)
        return (
            float((centered**2).sum(dim=1).mean()),
            float(stacked.norm(dim=1).mean()),
        )

    def update(self, measure_grad_var: bool) -> dict:
        batch = self.collect()
        advantages, baseline_value = self._advantages(batch)
        per_episode = self._per_episode_loss(batch, advantages)

        grad_var, grad_norm = float("nan"), float("nan")
        if measure_grad_var:
            grad_var, grad_norm = self._grad_variance(per_episode)

        # Entropy is the mean over the state-steps that actually happened.
        masks = [torch.as_tensor(m, dtype=torch.float32) for m in batch.masks]
        n_active = float(sum(float(m.sum()) for m in masks))
        entropy = sum((e * m).sum() for e, m in zip(batch.entropies, masks)) / n_active

        loss = per_episode.mean() - self.cfg.entropy_coef * entropy
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        if self.value_net is not None:
            returns = torch.as_tensor(batch.returns, dtype=torch.float32)
            value_loss = (
                sum(
                    (((v - returns) ** 2) * m).sum()
                    for v, m in zip(batch.values, masks)
                )
                / n_active
            )
            self.value_opt.zero_grad()
            value_loss.backward()
            self.value_opt.step()

        if self.cfg.baseline == "moving_avg":
            mean_return = float(batch.returns.mean())
            self.ema = (
                mean_return
                if self.ema is None
                else self.cfg.ema_decay * self.ema
                + (1 - self.cfg.ema_decay) * mean_return
            )

        return self._log_row(
            batch, float(entropy.detach()), baseline_value, grad_var, grad_norm
        )

    def _log_row(
        self,
        batch: Batch,
        entropy: float,
        baseline_value: float,
        grad_var: float,
        grad_norm: float,
    ) -> dict:
        stats = summarize(batch.peptides, batch.returns, self.cfg.success_threshold)
        lengths = batch.episode_lengths
        self.recent_batches.append(
            (self.oracle.n_calls, list(batch.peptides), batch.returns.copy())
        )
        batch_successes = stats["success_rate"] * len(batch.peptides)
        self.cum_successes += batch_successes
        return {
            "oracle_calls": self.oracle.n_calls,
            "episodes": self.n_episodes_done,
            "mean_reward": stats["mean_score"],
            "median_reward": stats["median_score"],
            "max_reward": stats["max_score"],
            "success_rate": stats["success_rate"],
            # Two different questions, so two columns. The batch rate is what the
            # *current* policy achieves per call -- the number to compare against
            # random sampling's 15. The cumulative rate charges the whole run,
            # exploration included, and is the honest whole-budget figure.
            "batch_successes_per_1k_calls": (
                1000 * batch_successes / max(self.calls_this_update, 1)
            ),
            "successes_per_1k_calls": (
                1000 * self.cum_successes / max(self.oracle.n_calls, 1)
            ),
            "entropy": entropy,
            "grad_var": grad_var,
            "grad_norm": grad_norm,
            "baseline_value": baseline_value,
            "mean_episode_len": float(lengths.mean()),
            "frac_early_stop": float((lengths < self.cfg.n_steps).mean()),
            "unique_fraction": stats["unique_fraction"],
            "mean_pairwise_hamming": stats["mean_pairwise_hamming"],
        }

    # -- persistence ---------------------------------------------------------

    def save_checkpoint(self, path) -> None:
        """Write the trained weights, so the policy can be probed after training.

        Without this there is no way to ask a converged policy a new question -- the
        only record of a run was its aggregate CSV, and answering "what does this
        policy do from a FIXED start state?" meant retraining from scratch.
        The config travels with the weights so a checkpoint is self-describing.
        """
        payload = {
            "policy": self.policy.state_dict(),
            "config": asdict(self.cfg),
            "oracle_calls": self.oracle.n_calls,
        }
        if self.value_net is not None:
            payload["value_net"] = self.value_net.state_dict()
        torch.save(payload, path)

    # -- the run -------------------------------------------------------------

    @property
    def worst_case_update_cost(self) -> int:
        """Most calls one more update could possibly need."""
        per_episode = (
            self.cfg.n_steps if self.cfg.early_stop_threshold is not None else 1
        )
        return self.cfg.n_episodes * per_episode

    def run(self, verbose: bool = False) -> list[dict]:
        """Update until one more update could overrun the budget.

        Stopping on the *worst case* means a run never aborts part-way through an
        update, so every logged row is a complete batch.
        """
        rows = []
        update = 0
        while self.oracle.calls_remaining >= self.worst_case_update_cost:
            measure = update % self.cfg.grad_var_every == 0
            row = self.update(measure_grad_var=measure)
            row["update"] = update
            rows.append(row)
            if verbose and (update % 25 == 0 or update < 5):
                print(
                    f"  update {update:>4} calls {row['oracle_calls']:>7} "
                    f"mean {row['mean_reward']:.4f} succ {row['success_rate']:.3f} "
                    f"H {row['entropy']:.3f} len {row['mean_episode_len']:.2f}"
                )
            update += 1
        return rows


LOG_FIELDS = [
    "update",
    "oracle_calls",
    "episodes",
    "mean_reward",
    "median_reward",
    "max_reward",
    "success_rate",
    "batch_successes_per_1k_calls",
    "successes_per_1k_calls",
    "entropy",
    "grad_var",
    "grad_norm",
    "baseline_value",
    "mean_episode_len",
    "frac_early_stop",
    "unique_fraction",
    "mean_pairwise_hamming",
]
