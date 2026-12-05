"""Tests that need the real MHCflurry models. Skipped if they are not downloaded.

Loading the predictor costs ~10 s, so this is one module-scoped fixture and a
handful of assertions, not a test per peptide.
"""

import os

import numpy as np
import pytest

from pep_reinforce.oracle import MHCflurryOracle

pytestmark = pytest.mark.skipif(
    "MHCFLURRY_DOWNLOADS_DIR" not in os.environ,
    reason="run `source env.sh` and `bash setup.sh` to get the models",
)

# MHCflurry runs in float32, so a peptide's score shifts by ~1e-8 depending on
# what else shares its batch. Fine for a reward, but it means exact
# reproducibility claims belong to the policy RNG, not to oracle bits.
ORACLE_TOL = 1e-6


@pytest.fixture(scope="module")
def oracle():
    return MHCflurryOracle()


def test_presentation_score_works_without_flanks(oracle):
    """The headline question: no flanking sequence, still a usable score."""
    scores = oracle.score(["NLVPMVATV", "GILGFVFTL", "KKKKKKKKK"])
    assert ((scores >= 0) & (scores <= 1)).all()
    assert scores[0] > 0.75 and scores[1] > 0.75
    assert scores[2] < 0.05


def test_predictor_uses_the_no_flank_submodels(oracle):
    """Not a fallback: there is a model trained for the no-flank case."""
    weights = oracle.predictor.weights_dataframe
    assert "without_flanks" in weights.index
    assert oracle.predictor.processing_predictor_without_flanks is not None


def test_scores_align_with_input_order_despite_duplicates(oracle):
    """A converging policy emits repeated peptides; order must still hold."""
    peptides = ["NLVPMVATV", "KKKKKKKKK", "NLVPMVATV", "GILGFVFTL", "KKKKKKKKK"]
    scores = oracle.score(peptides)
    assert len(scores) == len(peptides)
    by_peptide = {}
    for peptide, score in zip(peptides, scores):
        by_peptide.setdefault(peptide, []).append(score)
    for peptide, values in by_peptide.items():
        assert np.ptp(values) < ORACLE_TOL, f"{peptide} scored inconsistently"
    assert by_peptide["NLVPMVATV"][0] > 0.75
    assert by_peptide["KKKKKKKKK"][0] < 0.05


def test_chunking_does_not_change_scores(oracle):
    peptides = ["NLVPMVATV", "KKKKKKKKK", "GILGFVFTL", "YLLEMLWRL", "AAAAAAAAA"]
    whole = oracle.score(peptides)
    chunked = MHCflurryOracle(chunk_size=2).score(peptides)
    assert np.allclose(whole, chunked, atol=ORACLE_TOL)


def test_fully_collapsed_batch_is_handled(oracle):
    scores = oracle.score(["YLLEMLWRL"] * 8)
    assert len(scores) == 8
    assert np.ptp(scores) < ORACLE_TOL
