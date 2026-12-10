"""Shared figure style, so every plot in the deck reads as one system.

Colours are the first three slots of the data-viz reference categorical palette, in
their fixed order. That order is the colour-blind-safety mechanism, not a preference:
the first three slots are the documented all-pairs-safe subset in both light and dark
modes, so they stay separable for a CVD viewer and on a washed-out projector.

Two rules that the figures below depend on:

* Colour follows the entity, never its rank. `BASELINE_COLOURS` pins a hue to a
  baseline mode, so a figure that drops a mode does not repaint the survivors.
* Reference methods are NOT series 4 and 5. They are annotations -- a fixed bar the
  learned policy is measured against -- so they are drawn in grey, dashed, and
  directly labelled, never in a categorical hue.
"""

from __future__ import annotations

import re

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# Fixed slot order: blue, orange, aqua.
SERIES = ["#257de0", "#f47230", "#00b894"]

BASELINE_ORDER = ["none", "moving_avg", "value"]
BASELINE_COLOURS = dict(zip(BASELINE_ORDER, SERIES))
BASELINE_LABELS = {
    "none": "no baseline",
    "moving_avg": "moving average",
    "value": "learned value",
}

# Entropy coefficient is an ordered quantity, so it gets one hue at three
# lightnesses (an ordinal ramp), not three unrelated categorical hues. Steps are
# from the blue ramp at 250/450/650, all of which clear the 2:1 ordinal floor on a
# light surface.
ENTROPY_COLOURS = {0.0: "#84b9f3", 0.01: "#257de0", 0.05: "#0f4a96"}


# -- render targets ----------------------------------------------------------
#
# One set of figure code, two targets:
#
#   slide (default)  sans, 11 pt, 8x4.5 in, PNG at 200 dpi. Every figure is read
#                    on its own on a projector, so it carries its own title and a
#                    self-contained explanatory note.
#   paper            serif, 8 pt, 5.5 in column, vector PDF. The title and the
#                    note move OUT of the image and into a LaTeX caption, which is
#                    that text's job in a paper -- leaving them inside as well is
#                    how a figure ends up saying the same thing twice at two
#                    different sizes, one of them unselectable and unsearchable.
#
# The split is declared at the call site, not guessed: `figure_title` and `note`
# are routed to the caption file, while `panel_title` and ordinary data
# annotations (reference lines, direct labels, bar values) are drawn in BOTH
# modes, because those name the data and no caption can stand in for them.

PAPER_WIDTH_IN = 5.5  # NeurIPS/ICML single-column text width

_STYLE = "slide"
_PAPER_WIDTH = PAPER_WIDTH_IN
_PENDING: dict = {"title": None, "notes": []}
_CAPTIONS: list[tuple[str, str | None, list[str]]] = []


def apply_style(style: str = "slide", paper_width: float = PAPER_WIDTH_IN) -> None:
    """Matplotlib rcParams for slide-legible, recessive-furniture figures.

    `style="paper"` switches to a serif, single-column, vector-PDF target. Colours
    are NOT changed: the palette is already validated for a light surface and for
    colour-vision deficiency, and print is the case it was validated against.
    """
    global _STYLE, _PAPER_WIDTH, _PENDING, _CAPTIONS
    if style not in ("slide", "paper"):
        raise ValueError(f"unknown style {style!r}; expected 'slide' or 'paper'")
    _STYLE = style
    _PAPER_WIDTH = paper_width
    _PENDING = {"title": None, "notes": []}
    _CAPTIONS = []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 4.5),
            "figure.dpi": 200,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            # Recessive furniture: the data is the only thing with weight.
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelcolor": TEXT_PRIMARY,
            "ytick.labelcolor": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "legend.frameon": False,
            "legend.fontsize": 10,
            # 2px lines and >=8px markers, per the mark spec.
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
            "lines.solid_capstyle": "round",
        }
    )
    if style == "paper":
        scale = paper_width / PAPER_WIDTH_IN
        plt.rcParams.update(
            {
                "figure.figsize": (paper_width, 3.2 * scale),
                # Vector out: a PDF stays sharp at any zoom and keeps the text as
                # text. fonttype 42 embeds TrueType rather than Type 3, which is
                # what most conference style checkers require.
                "savefig.format": "pdf",
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "figure.dpi": 300,
                # Serif, to sit with the body text rather than against it. STIX is
                # the Times-metric face matplotlib ships, so this needs no fonts
                # installed on the machine that renders it.
                "font.family": "serif",
                "font.serif": ["STIXGeneral", "DejaVu Serif"],
                "mathtext.fontset": "stix",
                "font.size": 8,
                "axes.titlesize": 8,
                "axes.titleweight": "normal",
                "axes.labelsize": 8,
                "axes.titlepad": 4,
                "xtick.labelsize": 7,
                "ytick.labelsize": 7,
                "legend.fontsize": 7,
                # Furniture scales down with the page; the data does not get
                # thinner than ~1 pt or it disappears in print.
                "axes.linewidth": 0.6,
                "grid.linewidth": 0.4,
                "lines.linewidth": 1.2,
                "lines.markersize": 3.5,
            }
        )


# Highlight ink for "this is the element the policy picked". Orange is slot 2 of the
# categorical palette, used here as an accent rather than a series: in the trace
# figures there is only ever one series, so no hue is spent on identity.
HIGHLIGHT = SERIES[1]
MASKED = "#cccccc"


def sequential_cmap():
    """One hue, light -> dark. For magnitudes with a natural zero: probabilities,
    and post-ReLU activations (which cannot be negative)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "pep_seq", ["#f4f8fd", "#84b9f3", "#257de0", "#0f4a96"]
    )


def diverging_cmap():
    """Two hues with a NEUTRAL GREY midpoint, for signed quantities: embedding
    weights and raw logits. The grey midpoint is the rule that keeps zero readable
    -- a hue at the middle would make 'near zero' look like a third category."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "pep_div", ["#b34a10", "#f47230", "#f2f2f2", "#257de0", "#0f4a96"]
    )


# Slide body text is 11 pt, paper body text is 8 pt. Every hard-coded size in the
# figure scripts is a SLIDE point size, so paper mode has to carry them down by the
# same ratio or a 9 pt data label ends up larger than the 7 pt tick labels beside
# it. Floored at 5.5 pt: below that nothing is readable in print, and a label too
# small to read is worse than one that is slightly too big.
_FONT_SCALE = 8.0 / 11.0
_MIN_POINTS = 5.5


def fs(points: float) -> float:
    """A font size given in slide points, carried to the active target."""
    if not is_paper():
        return points
    return max(points * _FONT_SCALE, _MIN_POINTS)


def off(dx: float, dy: float) -> tuple[float, float]:
    """An annotation offset given in slide points, carried to the active target.

    Scaled with the type rather than with the canvas, because what these offsets
    are really clearing is the height of a line of text.
    """
    if not is_paper():
        return (dx, dy)
    return (dx * _FONT_SCALE, dy * _FONT_SCALE)


def add_style_args(parser) -> None:
    """Add `--style` and `--paper-width` to an argparse parser.

    Shared so the figure scripts cannot drift on the flag name: a deck built from
    three scripts where one of them spells it `--paper` is a deck with one figure
    in the wrong typeface.
    """
    parser.add_argument(
        "--style",
        choices=["slide", "paper"],
        default="slide",
        help="slide (default): PNG, sans, with the title and the explanatory note "
        "drawn into the image, so each figure stands alone on a projector. "
        "paper: vector PDF, serif, single-column, with the title and note moved "
        "out to a captions.tex beside the figures.",
    )
    parser.add_argument(
        "--paper-width",
        type=float,
        default=PAPER_WIDTH_IN,
        help="column width in inches for --style paper (default 5.5, the NeurIPS "
        "and ICML text width). Figure heights scale with it.",
    )


# -- target queries ----------------------------------------------------------


def is_paper() -> bool:
    return _STYLE == "paper"


def ext() -> str:
    """Output extension for the active target."""
    return ".pdf" if is_paper() else ".png"


def size(slide: tuple[float, float], paper: tuple[float, float]) -> tuple[float, float]:
    """Pick a figure size for the active target.

    The two are given separately rather than derived by scaling, because they are
    not the same drawing. Squeezing a 14.5 in three-panel slide figure to 5.5 in
    while keeping its aspect leaves panels under 2 in tall, with axis labels taller
    than the axes. The paper geometry is chosen per figure instead.
    """
    if not is_paper():
        return slide
    scale = _PAPER_WIDTH / PAPER_WIDTH_IN
    return (paper[0] * scale, paper[1] * scale)


def rect(slide_rect: tuple[float, float, float, float]):
    """`tight_layout` rect for the active target.

    Slide figures reserve a strip at the top for the suptitle and sometimes one at
    the bottom for the note. In paper mode neither is drawn, so the whole canvas
    goes to the axes.
    """
    return (0.0, 0.0, 1.0, 1.0) if is_paper() else slide_rect


# -- title and note routing --------------------------------------------------


def figure_title(fig, text: str, *, x: float = 0.045, fontsize: float = 13) -> None:
    """The figure's own headline. Drawn as a suptitle on a slide; becomes the bold
    lead sentence of the LaTeX caption in a paper."""
    _PENDING["title"] = text
    if is_paper():
        return
    fig.suptitle(
        text, x=x, ha="left", fontsize=fontsize, fontweight="bold", color=TEXT_PRIMARY
    )


def axes_title(ax, text: str, **kw) -> None:
    """Same job as `figure_title`, for a single-axes figure where the headline is
    set with `ax.set_title` rather than a suptitle."""
    _PENDING["title"] = text
    if is_paper():
        return
    ax.set_title(text, **kw)


def panel_title(ax, text: str, *, paper: str | None = None, **kw) -> None:
    """A panel's label within a multi-panel figure. Drawn in BOTH targets: it says
    which subset of the data the panel holds, and a caption cannot carry that
    without the reader counting panels.

    `paper=` supplies a shorter alternative, for panel titles written as slide
    narration ("A. beta does what it is supposed to") rather than as labels.
    """
    if is_paper():
        ax.set_title(paper if paper is not None else text, loc=kw.get("loc", "left"))
    else:
        ax.set_title(text, **kw)


def note(target, x: float, y: float, text: str, *, fontsize: float = 9.5,
         va: str = "top", **kw) -> None:
    """A self-contained explanatory paragraph. Drawn under the axes on a slide,
    where the figure travels without a caption; routed INTO the caption in a paper.

    `target` is a Figure (placed in figure coordinates) or an Axes (placed in axes
    fraction). Data annotations -- reference-line labels, direct series labels, bar
    values -- are not notes and are drawn directly, in both targets.
    """
    _PENDING["notes"].append(text)
    if is_paper():
        return
    if hasattr(target, "savefig"):
        target.text(x, y, text, fontsize=fontsize, color=TEXT_SECONDARY, va=va, **kw)
    else:
        target.annotate(
            text,
            xy=(x, y),
            xycoords="axes fraction",
            fontsize=fontsize,
            color=TEXT_SECONDARY,
            va=va,
            **kw,
        )


def bind_caption(filename: str) -> None:
    """Attach the title and notes recorded since the last figure to `filename`.
    Called by each script's `finish`, in both targets, so the pending slots are
    never carried across figures."""
    global _PENDING
    _CAPTIONS.append((filename, _PENDING["title"], list(_PENDING["notes"])))
    _PENDING = {"title": None, "notes": []}


# -- caption export ----------------------------------------------------------

# Characters that are markup in LaTeX but prose here. `~` matters most: left
# alone it renders as a non-breaking space, so "~476 oracle calls" would silently
# become "476 oracle calls" and the figure would claim an exact number it does
# not have.
_UNICODE = {
    "\u00d7": r"$\times$",
    "\u2248": r"$\approx$",
    "\u00b2": r"$^2$",
    "\u2265": r"$\geq$",
    "\u2264": r"$\leq$",
    "\u2192": r"$\rightarrow$",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
    "~": r"$\sim$",
    "^": r"\^{}",
    # Greek that reaches a caption outside math mode: left as a raw byte it is a
    # LaTeX build error on a stock pdflatex, not a typo the author would spot.
    "\u03b2": r"$\beta$",
    "\u03c3": r"$\sigma$",
    "\u03a3": r"$\Sigma$",
    "\u03b1": r"$\alpha$",
    "\u03b3": r"$\gamma$",
    "\u03c0": r"$\pi$",
    "\n": " ",
}

# The full single-pass table: prose characters that are markup, plus the LaTeX
# specials that only need a backslash.
_CHAR = dict(_UNICODE)
_CHAR.update({c: "\\" + c for c in "&%#_"})


def _latex(text: str) -> str:
    """Escape prose for a LaTeX caption, leaving `$...$` math untouched.

    Odd numbers of `$` mean the math cannot be paired up, so nothing is treated as
    math and the dollars are escaped as literals -- better a visible `$` than a
    caption that silently swallows half its text into math mode.
    """
    if text.count("$") % 2:
        chunks, math = [text.replace("$", r"\$")], False
    else:
        chunks, math = text.split("$"), True
    out = []
    for i, chunk in enumerate(chunks):
        if math and i % 2:
            out.append("$" + chunk + "$")
            continue
        # ONE left-to-right pass over the original characters. Running the
        # substitutions as successive str.replace calls re-escapes their own
        # output: "\u00b2" becomes "$^2$", and the later rule for "^" then turns
        # that into "$\\^{}2$".
        # Slide notes hard-wrap themselves to control line length under the axes;
        # a caption is set by LaTeX, so those breaks become spaces.
        out.append("".join(_CHAR.get(c, c) for c in chunk))
    return "".join(out)


_FIGNUM = re.compile(r"^fig(S?)(\d+)([a-z]*)$")


def _report_order(entry) -> tuple:
    """Sort key: main figures by number, then supplementary, then anything else.

    Figures are generated threshold-by-threshold, which interleaves main and
    supplementary; a caption file in that order has to be unpicked by hand before
    it can be pasted anywhere.
    """
    stem = entry[0].rsplit(".", 1)[0]
    head = stem.split("_", 1)[0]
    # A figure may carry a letter suffix where one number covers several figures
    # (fig1a/fig1b, fig5a/fig5b): sort those together, in letter order, under their
    # shared number rather than after everything else.
    match = _FIGNUM.match(head)
    if match:
        supplementary, number, suffix = match.groups()
        return (1 if supplementary else 0, int(number), suffix, stem)
    return (2, 0, "", stem)


def write_captions(path) -> None:
    """Write ready-to-paste `figure` environments for every figure rendered.

    The title becomes the caption's bold lead and the notes become its body, so the
    text that a slide carries inside the image is the text the paper carries under
    it -- no claim is dropped in the move between targets.
    """
    import pathlib

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Figure captions, generated by the make_*figure* scripts with "
        "--style paper.",
        "% Regenerate; do not hand-edit here -- edit the title/note at the call "
        "site so the",
        "% slide and the paper keep saying the same thing. Needs \\usepackage"
        "{graphicx}.",
        "",
    ]
    for filename, title, notes in sorted(_CAPTIONS, key=_report_order):
        stem = filename.rsplit(".", 1)[0]
        body = " ".join(_latex(n) for n in notes if n)
        # A caption's bold lead needs terminal punctuation, and the note that
        # follows it starts a new sentence: on a slide the title sits in its own
        # band and the note below it, so neither carries any.
        if body[:1].islower():
            body = body[0].upper() + body[1:]
        if title:
            lead = _latex(title.rstrip())
            if lead[-1:] not in (".", "?", "!", ":"):
                lead += "."
            caption = f"\\textbf{{{lead}}} {body}".strip()
        else:
            caption = body
        lines += [
            "\\begin{figure}[t]",
            "  \\centering",
            f"  \\includegraphics[width=\\linewidth]{{{{figures/{stem}}}{ext()}}}",
            f"  \\caption{{{caption}}}",
            f"  \\label{{fig:{stem}}}",
            "\\end{figure}",
            "",
        ]
    path.write_text("\n".join(lines))
    print(f"  wrote {path}")
