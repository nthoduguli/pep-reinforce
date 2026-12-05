"""Build-step-1 smoke test: does the oracle load, and does it score 9-mers sanely?

    source env.sh && python -m pep_reinforce.smoke_test

Checks that MHCflurry loads from the local model cache (no internet), that the
presentation score works with no flanking sequence, and that known HLA-A*02:01
binders score far above random 9-mers. Exits non-zero if any of that fails.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .oracle import DEFAULT_ALLELE, MHCflurryOracle

# Well-known HLA-A*02:01 9-mer epitopes.
KNOWN_BINDERS = {
    "NLVPMVATV": "CMV pp65",
    "GILGFVFTL": "influenza A M1 58-66",
    "GLCTLVAML": "EBV BMLF1",
    "YLLEMLWRL": "EBV LMP1",
    "KLVALGINAV": "(10-mer, should be rejected)",
}
# Peptides that should score near zero: charged/polar, no A*02:01 anchors.
EXPECTED_NON_BINDERS = ["KKKKKKKKK", "DDDDDDDDD", "RRRHRRRHR", "EGEGEGEGE"]


def main() -> int:
    ok = True
    oracle = MHCflurryOracle(allele=DEFAULT_ALLELE)

    t0 = time.time()
    binders = [p for p in KNOWN_BINDERS if len(p) == 9]
    binder_scores = oracle.score(binders)
    print(f"loaded + first call in {time.time() - t0:.1f} s")
    print(f"allele: {oracle.allele}   flanks: none passed")
    print()

    print("known A*02:01 binders")
    for pep, score in zip(binders, binder_scores):
        print(f"  {pep}  {score:.4f}   {KNOWN_BINDERS[pep]}")

    non_scores = oracle.score(EXPECTED_NON_BINDERS)
    print("expected non-binders")
    for pep, score in zip(EXPECTED_NON_BINDERS, non_scores):
        print(f"  {pep}  {score:.4f}")

    rng = np.random.default_rng(0)
    alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    random_peptides = ["".join(rng.choice(alphabet, 9)) for _ in range(200)]
    t0 = time.time()
    random_scores = oracle.score(random_peptides)
    dt = time.time() - t0
    print()
    print(
        f"200 random 9-mers in {dt:.2f} s ({1000 * dt / 200:.1f} ms/peptide): "
        f"mean {random_scores.mean():.4f}, median {np.median(random_scores):.4f}, "
        f"frac>0.75 {(random_scores > 0.75).mean():.3f}"
    )
    print(f"oracle calls charged: {oracle.n_calls}")

    # --- assertions ---------------------------------------------------------
    print()
    checks = [
        (
            "all scores in [0, 1]",
            all(
                0.0 <= float(s) <= 1.0
                for s in [*binder_scores, *non_scores, *random_scores]
            ),
        ),
        ("every known binder scores > 0.5", bool((binder_scores > 0.5).all())),
        ("every expected non-binder scores < 0.1", bool((non_scores < 0.1).all())),
        (
            "known binders beat random 9-mers by > 0.5 on average",
            float(binder_scores.mean() - random_scores.mean()) > 0.5,
        ),
        ("oracle call counting works", oracle.n_calls == len(binders) + 4 + 200),
    ]
    for label, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}")
        ok &= passed

    # The presentation predictor should refuse a 10-mer for a 9-mer-only run only
    # if we ask it to; it actually supports 8-15mers. Just note the length policy.
    print()
    print("note: MHCflurry supports 8-15mers; this project restricts to 9-mers")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
