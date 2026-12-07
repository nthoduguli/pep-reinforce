"""Parsing NetMHCpan output.

This is the one code path in the project that is driven by a file produced
somewhere else, by hand, once. It had never been exercised against real output
until the day it was needed -- and it failed, on a banner line that appears in
every NetMHCpan result. These tests are that file, in miniature.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from second_oracle import PEPTIDE_RE, parse_scores

# Shape of a real NetMHCpan-4.1 peptide-list run, trimmed to a few rows. The two
# "# Rank Threshold ... peptides" lines are the trap: each contains both
# "peptide" and "rank", so a parser that takes the FIRST loose match as its
# header never reaches the real one two lines below.
NETMHCPAN = """# NetMHCpan version 4.1b

# Tmpdir made /var/www/services/services/NetMHCpan-4.1/tmp/netMHCpanamD7jd
# Input is in PEPTIDE format
# Make EL predictions

HLA-A02:01 : Distance to training data  0.000 (using nearest neighbor HLA-A02:01)

# Rank Threshold for Strong binding peptides   0.500
# Rank Threshold for Weak binding peptides   2.000
-----------------------------------------------------------------------------------
 Pos         MHC        Peptide      Core Of Gp Gl Ip Il        Icore        Identity  Score_EL %Rank_EL BindLevel
-----------------------------------------------------------------------------------
   1 HLA-A*02:01      AAAEYYTNK AAAEYYTNK  0  0  0  0  0    AAAEYYTNK         PEPLIST 0.0007910   19.573
   1 HLA-A*02:01      YLLPAIVHI YLLPAIVHI  0  0  0  0  0    YLLPAIVHI         PEPLIST 0.9612000    0.012 <= SB
   1 HLA-A*02:01      YVYEFGGGV YVYEFGGGV  0  0  0  0  0    YVYEFGGGV         PEPLIST 0.3753680    0.576 <= WB
-----------------------------------------------------------------------------------
"""


def write(tmp_path, text, name="scores.txt"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_netmhcpan_banner_does_not_capture_the_header(tmp_path):
    """The regression. Before the fix this raised SystemExit."""
    values, column, lower_is_better = parse_scores(write(tmp_path, NETMHCPAN))
    assert column == "%Rank_EL"
    assert lower_is_better is True
    assert values == {
        "AAAEYYTNK": 19.573,
        "YLLPAIVHI": 0.012,
        "YVYEFGGGV": 0.576,
    }


def test_binder_tags_do_not_shift_columns(tmp_path):
    """`<= SB` / `<= WB` append tokens at the END of a row, so earlier indices
    must still line up. A tagged and an untagged row have to parse alike."""
    values, _, _ = parse_scores(write(tmp_path, NETMHCPAN))
    assert values["YLLPAIVHI"] == 0.012   # tagged <= SB
    assert values["AAAEYYTNK"] == 19.573  # untagged


def test_separator_and_comment_lines_are_skipped(tmp_path):
    values, _, _ = parse_scores(write(tmp_path, NETMHCPAN))
    assert len(values) == 3, "dashes and # lines must not become peptides"


def test_rank_is_preferred_over_raw_score(tmp_path):
    """A percentile is allele-calibrated; a raw score is not. When both columns
    are present the rank must win, and the direction flag with it."""
    values, column, lower_is_better = parse_scores(write(tmp_path, NETMHCPAN))
    assert column == "%Rank_EL"
    assert values["YLLPAIVHI"] != 0.9612  # not Score_EL
    assert lower_is_better


def test_csv_fallback_still_works(tmp_path):
    text = "peptide,score\nYLLPAIVHI,0.96\nAAAEYYTNK,0.01\n"
    values, column, lower_is_better = parse_scores(write(tmp_path, text, "s.csv"))
    assert values == {"YLLPAIVHI": 0.96, "AAAEYYTNK": 0.01}
    assert lower_is_better is False, "a plain 'score' column is higher-is-better"


def test_tsv_with_rank_column(tmp_path):
    text = "Peptide\t%Rank\nYLLPAIVHI\t0.01\n"
    values, _, lower_is_better = parse_scores(write(tmp_path, text, "s.tsv"))
    assert values == {"YLLPAIVHI": 0.01}
    assert lower_is_better is True


def test_unparseable_file_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        parse_scores(write(tmp_path, "no columns here\njust prose\n"))


def test_peptide_regex_rejects_non_peptides():
    assert PEPTIDE_RE.match("YLLPAIVHI")
    assert not PEPTIDE_RE.match("PEPLIST")      # the Identity column value
    assert not PEPTIDE_RE.match("HLA-A*02:01")  # the MHC column value
    assert not PEPTIDE_RE.match("YLLPAIVHIX")   # X is not a standard residue
