"""Reward oracles.

`MHCflurryOracle` is the training reward: the MHCflurry 2.x *presentation score*
for one allele. `ToyOracle` is a fast deterministic stand-in used by the tests so
they never need the real model.

Every oracle counts calls, where **one call = one peptide scored**. That is the
unit the greedy baseline is expensive in (9 positions x 19 substitutions = 171
peptides per step), so it is the unit all methods must be compared at.
"""

from __future__ import annotations

import logging
import os
from typing import Sequence

import numpy as np

from . import AMINO_ACIDS

DEFAULT_ALLELE = "HLA-A*02:01"


class OracleBudgetExceeded(RuntimeError):
    """Raised when an oracle is asked for more scores than its budget allows."""


class Oracle:
    """Counts peptide scores. Subclasses implement `_score_uncached`."""

    def __init__(self, budget: int | None = None, cache: bool = False) -> None:
        self.budget = budget
        # A cache makes runs faster but makes "oracle calls" ambiguous, and it
        # helps the greedy baseline (which re-scores the same peptides) far more
        # than it helps REINFORCE. Off by default so budgets stay comparable.
        self.cache_enabled = cache
        self._cache: dict[str, float] = {}
        self.n_calls = 0  # peptides charged against the budget
        self.n_cache_hits = 0

    def score(self, peptides: Sequence[str]) -> np.ndarray:
        """Score peptides, charging one call per peptide."""
        peptides = list(peptides)
        if not peptides:
            return np.zeros(0, dtype=np.float64)

        if self.cache_enabled:
            # dict.fromkeys de-duplicates within this call too, not just against
            # earlier calls, and keeps insertion order so results stay aligned.
            todo = list(dict.fromkeys(p for p in peptides if p not in self._cache))
            self.n_cache_hits += len(peptides) - len(todo)
        else:
            todo = peptides

        self._charge(len(todo))
        if todo:
            values = self._score_uncached(todo)
            if len(values) != len(todo):
                raise RuntimeError(
                    f"oracle returned {len(values)} scores for {len(todo)} peptides"
                )
            if self.cache_enabled:
                self._cache.update(zip(todo, (float(v) for v in values)))

        if self.cache_enabled:
            return np.array([self._cache[p] for p in peptides], dtype=np.float64)
        return np.asarray(values, dtype=np.float64)

    def _charge(self, n: int) -> None:
        if self.budget is not None and self.n_calls + n > self.budget:
            raise OracleBudgetExceeded(
                f"{self.n_calls} calls used, {n} more requested, budget {self.budget}"
            )
        self.n_calls += n

    def _score_uncached(self, peptides: list[str]) -> np.ndarray:
        raise NotImplementedError

    @property
    def calls_remaining(self) -> float:
        return float("inf") if self.budget is None else self.budget - self.n_calls


class MHCflurryOracle(Oracle):
    """MHCflurry presentation score, no flanking sequence.

    The presentation score is a logistic regression over (affinity percentile,
    antigen-processing score). MHCflurry ships two of those regressions and two
    processing predictors: one pair trained *with* N/C flanks, one *without*. We
    pass no flanks, so the `without_flanks` pair is used -- a supported path, not
    a degraded one. The score is in [0, 1] and is monotone in predicted
    presentation likelihood for the given allele.
    """

    def __init__(
        self,
        allele: str = DEFAULT_ALLELE,
        budget: int | None = None,
        cache: bool = False,
        chunk_size: int = 1024,
    ) -> None:
        super().__init__(budget=budget, cache=cache)
        self.allele = allele
        self.chunk_size = chunk_size
        self._predictor = None

    @property
    def predictor(self):
        """Load lazily: importing and loading MHCflurry costs ~10 s."""
        if self._predictor is None:
            if "MHCFLURRY_DOWNLOADS_DIR" not in os.environ:
                raise RuntimeError(
                    "MHCFLURRY_DOWNLOADS_DIR is not set. Run `source env.sh` first "
                    "-- compute nodes have no internet and must read the local "
                    "model cache."
                )
            # MHCflurry logs a line per prediction batch and shows a tqdm bar;
            # with one call per update that is thousands of lines of noise.
            logging.getLogger("mhcflurry").setLevel(logging.WARNING)
            from mhcflurry import Class1PresentationPredictor

            self._predictor = Class1PresentationPredictor.load()
        return self._predictor

    def _score_uncached(self, peptides: list[str]) -> np.ndarray:
        out = np.empty(len(peptides), dtype=np.float64)
        for start in range(0, len(peptides), self.chunk_size):
            chunk = peptides[start : start + self.chunk_size]
            df = self.predictor.predict(
                peptides=chunk, alleles=[self.allele], verbose=0
            )
            # predict() preserves input order, but it also de-duplicates nothing
            # and renumbers rows, so index by peptide_num rather than trusting
            # positional alignment.
            scores = df.sort_values("peptide_num")["presentation_score"].to_numpy()
            out[start : start + len(chunk)] = scores
        return out


class ToyOracle(Oracle):
    """Deterministic fake reward for tests: fraction of positions matching a motif.

    Fast, dependency-free, and has an obvious optimum, so tests can check the
    mutation mechanics, termination rule and reproducibility without MHCflurry.
    """

    def __init__(
        self,
        motif: str = "YLLPAIVHV",
        budget: int | None = None,
        cache: bool = False,
    ) -> None:
        super().__init__(budget=budget, cache=cache)
        if any(aa not in AMINO_ACIDS for aa in motif):
            raise ValueError(f"motif has non-standard amino acids: {motif}")
        self.motif = motif

    def _score_uncached(self, peptides: list[str]) -> np.ndarray:
        return np.array(
            [
                sum(a == b for a, b in zip(p, self.motif)) / len(self.motif)
                for p in peptides
            ],
            dtype=np.float64,
        )
