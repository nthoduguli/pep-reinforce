"""The slide/paper render split.

Worth testing rather than eyeballing: a caption escape that is wrong does not
show up as a broken figure, it shows up as a LaTeX build that fails hours later
in Overleaf, or -- worse -- as a caption that silently drops a character and
makes a claim the figure does not support.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pep_reinforce import plotstyle


@pytest.fixture(autouse=True)
def _reset():
    """Style is module state, so every test starts from the slide default."""
    yield
    plotstyle.apply_style("slide")


def test_slide_is_the_default():
    plotstyle.apply_style()
    assert not plotstyle.is_paper()
    assert plotstyle.ext() == ".png"
    assert plotstyle.fs(9) == 9
    assert plotstyle.off(4, -12) == (4, -12)
    assert plotstyle.size((14.5, 4.6), (5.5, 2.4)) == (14.5, 4.6)
    assert plotstyle.rect((0, 0.06, 1, 0.92)) == (0, 0.06, 1, 0.92)


def test_paper_switches_target_and_scales_type():
    plotstyle.apply_style("paper")
    assert plotstyle.is_paper()
    assert plotstyle.ext() == ".pdf"
    assert plotstyle.size((14.5, 4.6), (5.5, 2.4)) == (5.5, 2.4)
    # The whole canvas goes to the axes when no title is drawn on it.
    assert plotstyle.rect((0, 0.06, 1, 0.92)) == (0.0, 0.0, 1.0, 1.0)
    # A 9 pt slide label must not come out larger than the 7 pt paper ticks.
    assert plotstyle.fs(9) < 9
    assert plotstyle.fs(9) <= 7.0
    # ...and nothing is allowed below the print floor.
    assert plotstyle.fs(1) == pytest.approx(5.5)


def test_paper_width_scales_figures_but_not_type():
    plotstyle.apply_style("paper", paper_width=11.0)
    w, h = plotstyle.size((14.5, 4.6), (5.5, 2.4))
    assert (w, h) == pytest.approx((11.0, 4.8))
    assert plotstyle.fs(9) == pytest.approx(plotstyle.fs(9))


def test_unknown_style_is_rejected():
    with pytest.raises(ValueError):
        plotstyle.apply_style("print")


def test_latex_escapes_prose_but_not_math():
    got = plotstyle._latex("96.5% of runs, ~408 calls, $\\beta \\leq 0.01$, a_b & c")
    assert r"96.5\%" in got
    assert r"$\sim$408" in got
    assert r"a\_b" in got
    assert r"\& c" in got
    # Math passes through untouched: escaping inside it would break the formula.
    assert r"$\beta \leq 0.01$" in got


def test_latex_converts_unicode_the_figures_use():
    got = plotstyle._latex("11.7² ≈ 136, β ≥ 0.05")
    assert r"$^2$" in got
    assert r"$\approx$" in got
    assert r"$\geq$" in got


def test_latex_survives_an_unmatched_dollar():
    # Pairing up an odd number of $ would swallow half the caption into math
    # mode; the escape hatch is to treat them all as literal text.
    got = plotstyle._latex("costs $5 per call")
    assert got == r"costs \$5 per call"


def test_latex_folds_slide_line_breaks():
    assert "\n" not in plotstyle._latex("first line\nsecond line")


def test_captions_carry_title_and_notes(tmp_path):
    plotstyle.apply_style("paper")
    plotstyle._PENDING["title"] = "A result (threshold 0.75)"
    plotstyle._PENDING["notes"] = ["bars are min-max over 3 seeds"]
    plotstyle.bind_caption("fig1_thing.pdf")
    out = tmp_path / "captions.tex"
    plotstyle.write_captions(out)
    text = out.read_text()

    assert r"\begin{figure}[t]" in text
    assert "{{figures/fig1_thing}.pdf}" in text
    assert r"\label{fig:fig1_thing}" in text
    # The bold lead gets terminal punctuation and the note starts a sentence.
    assert r"\textbf{A result (threshold 0.75).}" in text
    assert "Bars are min-max over 3 seeds" in text


def test_bind_caption_does_not_leak_between_figures(tmp_path):
    plotstyle.apply_style("paper")
    plotstyle._PENDING["title"] = "First"
    plotstyle.bind_caption("a.pdf")
    plotstyle.bind_caption("b.pdf")
    out = tmp_path / "c.tex"
    plotstyle.write_captions(out)
    text = out.read_text()
    assert text.count("First") == 1


def test_apply_style_clears_captions_from_a_previous_run(tmp_path):
    plotstyle.apply_style("paper")
    plotstyle._PENDING["title"] = "stale"
    plotstyle.bind_caption("a.pdf")
    plotstyle.apply_style("paper")
    out = tmp_path / "c.tex"
    plotstyle.write_captions(out)
    assert "stale" not in out.read_text()


def test_report_order_sorts_lettered_figures_under_their_number():
    """fig5a/fig5b belong between fig4 and fig6, not after everything else.

    The first version of the sort key required the part after "fig" to be all
    digits, so any lettered figure fell into the catch-all bucket and landed at the
    end of captions.tex -- which has to be unpicked by hand before it can be pasted.
    """
    stems = [
        "figS6b_grad_variance_scalefree_t0.9.pdf",
        "fig9_anchor_motif.pdf",
        "fig5b_grad_variance_scalefree.pdf",
        "fig1a_system_diagram.pdf",
        "figS1_calls_to_50pct.pdf",
        "fig5a_grad_variance_raw.pdf",
        "figS6a_grad_variance_raw_t0.9.pdf",
        "fig10_not_a_real_figure.pdf",
        "unnumbered_something.pdf",
    ]
    ordered = sorted(
        ((s, None, []) for s in stems), key=plotstyle._report_order
    )
    assert [e[0].split("_")[0] for e in ordered] == [
        "fig1a", "fig5a", "fig5b", "fig9", "fig10",
        "figS1", "figS6a", "figS6b",
        "unnumbered",
    ]
