"""REINFORCE on a peptide mutation MDP for HLA-A*02:01 9-mers."""

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
N_AA = len(AMINO_ACIDS)

__all__ = ["AMINO_ACIDS", "AA_TO_IDX", "N_AA"]
