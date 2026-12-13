"""The figures: one module per figure, and here their shared loaders, style and command line.

A figure module has

    NAME                            its file name and the key of its print size in `SIZES`
    BLOCKS                          the blocks it reads
    load(results_dir) -> dict       the plotted values, computed from result documents
    draw(data) -> Figure            the figure at its print size

and `main` draws it: `--results DIR` (default `out/replay`) `--out DIR` writes
`<out>/figures/<NAME>.pdf` and `.png`; exit code 1 on missing or invalid input. A figure holds no
measured number of its own: a missing file, row or field is an error. An axis keeps the range it
was laid out for unless a value falls outside it (`fixed`). Rows are named by `(method,
variant)` and a budget; the figures and the table share the aggregations over a block's
documents (`rate`, `fewer_pct`, `delta_nll`, `delta_nll_ci`).

Sizes are print sizes in inches; a figure is saved at exactly its size (no tight
bounding box), so LaTeX includes it without scaling. The fonts are the two Lato files shipped in
`fonts/` (SIL Open Font License, `OFL.txt` beside them): Lato Light is the regular
weight and Lato Regular the bold one. A missing font file is an error.

Text: axis labels 35 pt, panel headers 32 pt, ticks, legends and value labels 30 pt. Marks:
3.5 pt lines, 12 pt markers. HiSparse and Bélády each have one dash pattern, used everywhere.

Nothing here changes matplotlib's global state: `styled` applies the style for the duration of
one call.
"""

import functools
import importlib
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator

from kvmiss import cli, results

FONTS = Path(__file__).resolve().parent / "fonts"
FONT_FILES = ("Lato-Light.ttf", "Lato-Regular.ttf")

# ---- size (inches) and text (pt) ---------------------------------------------------------------
SIZES = {
    "fig_1a_classic": (10.24, 9.4),
    "fig_1b_learned": (11.91, 8.0),
    "fig_2_layer_budgets": (11.91, 6.0),
    "fig_2_miss_reduction": (11.91, 10.36),
    "fig_3_skipping": (10.24, 11.73),
    "fig_4_sticky": (10.24, 9.4),
}
PNG_DPI = 110
LABEL = 35  # axis labels
TEXT = 30  # ticks, legends, value labels, direct labels (nothing smaller)
HEADER = 32  # panel headers
LW = 3.5  # data lines
MS = 12  # markers

REGULAR = 300  # Lato Light, the body face
BOLD = 400  # Lato Regular, the bold face

# ---- colours: one per method, Okabe-Ito ---------------------------------------------------------
HISPARSE = "#7A7A7A"
BELADY = "#000000"
CLASSIC = "#C47F00"  # 2Q, FIFO, LFU
LEARNED = "#009E73"  # learned eviction (solid) and + prefetch (hatched)
FIXED = "#0072B2"  # fixed split
POOL = "#D55E00"  # shared pool
SKIP = "#CC79A7"  # skipping by Quest score
STICKY = "#56B4E9"  # sticky selection
RANDOM = "#BBBBBB"  # random skipping (fill)
RANDOM_LINE = "#999999"  # random: line and marker edge
GRID = "#E3E3E3"
BAND = "#EDEDED"  # band behind the 4,096 anchor budget
INK = "#222222"
QUEST_TEXT = "#A8578A"  # Quest-score value labels: SKIP darkened for contrast on white
RANDOM_TEXT = "#8A8A8A"
NOTE_GRAY = "#5E5E5E"
CLASSIC_BAND = "#F2DDB5"  # envelope of the near-LRU classic policies

HISPARSE_DASH = (0, (5, 3))  # gray, long dashes
BELADY_DASH = (0, (2, 2))  # black, short dashes

BUDGET_LABEL = "Cache budget (tokens/layer)"
FEWER_LABEL = "Fewer misses than\nHiSparse (%)"
FETCHES_LABEL = "Fewer fetches than\nHiSparse (%)"
ANCHOR = 4096  # the headline budget: highlighted on a budget axis that has it, never assumed
BAND_IN = 0.33  # printed width of the 4,096 band, inches

RC = {
    "font.family": "Lato",
    "font.weight": REGULAR,
    "axes.labelweight": REGULAR,
    "font.size": TEXT,
    "axes.labelsize": LABEL,
    "axes.titlesize": HEADER,
    "axes.titleweight": REGULAR,
    "axes.titlepad": 8,
    "figure.titlesize": HEADER,
    "figure.titleweight": REGULAR,
    "figure.labelsize": LABEL,
    "figure.labelweight": REGULAR,
    "xtick.labelsize": TEXT,
    "ytick.labelsize": TEXT,
    "legend.fontsize": TEXT,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.5,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.pad": 5,
    "ytick.major.pad": 5,
    "axes.labelpad": 6,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 1.3,
    "axes.axisbelow": True,
    "lines.linewidth": LW,
    "lines.markersize": MS,
    "lines.markeredgewidth": 2.0,
    "hatch.linewidth": 2.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.4,
    "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42,
    "savefig.bbox": None,  # keep the exact figure size
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
}


def fonts() -> None:
    """Register the bundled Lato files; `FileNotFoundError` if one is missing or not the face
    matplotlib resolves, so a figure is never drawn in a substitute font."""
    known = {entry.fname for entry in font_manager.fontManager.ttflist}
    for name, weight in zip(FONT_FILES, (REGULAR, BOLD), strict=True):
        path = FONTS / name
        if not path.is_file():
            raise FileNotFoundError(f"font file {path} is missing")
        if str(path) not in known:
            font_manager.fontManager.addfont(str(path))
        found = font_manager.findfont(
            font_manager.FontProperties(family="Lato", weight=weight), fallback_to_default=False
        )
        if Path(found).name != name:
            raise FileNotFoundError(f"Lato weight {weight} resolves to {found}, not {path}")


def styled(fn):
    """Run `fn` with the fonts registered and the style applied."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        fonts()
        with matplotlib.rc_context(RC):
            return fn(*args, **kwargs)

    return wrapper


def new_figure(name: str) -> Figure:
    """An empty figure at its print size, on its own Agg canvas (no pyplot state)."""
    fig = Figure(figsize=SIZES[name])
    FigureCanvasAgg(fig)
    return fig


def figure(name: str, nrows: int = 1, ncols: int = 1, **kw):
    """A figure at its print size and its axes."""
    fig = new_figure(name)
    return fig, fig.subplots(nrows, ncols, **kw)


def fmt(n) -> str:
    return f"{n:,}"


def pct(v, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}%"


def signed(v, decimals: int = 0) -> str:
    return f"{v:+.{decimals}f}%".replace("-", "−")


def fixed(name: str, ax, axis: str, values, lo: float, hi: float, ticks, labels=None) -> None:
    """Give `axis` ("x" or "y") of `ax` the limits `(lo, hi)` and `ticks` (with `labels`) it was
    laid out for when every plotted value, error-bar ends included, lies inside them. Otherwise
    leave its limits and ticks to matplotlib and print a warning naming the figure and the axis;
    the annotations laid out for the fixed range are then drawn without layout guarantees."""
    if all(lo <= v <= hi for v in values):
        getattr(ax, f"set_{axis}lim")(lo, hi)
        getattr(ax, f"set_{axis}ticks")(ticks, labels)
    else:
        print(
            f"warning: {name}: {axis} axis autoscaled, a value is outside [{lo}, {hi}]",
            file=sys.stderr,
        )


def budget_axis(ax, ticks, lo=None, hi=None, label=BUDGET_LABEL):
    """Budget on a log2 axis with comma ticks; the headline budget, if it is a tick, is bold
    with a faint band behind it."""
    ax.set_xscale("log", base=2)
    ax.set_xlim(lo or ticks[0] / 1.08, hi or ticks[-1] * 1.08)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([fmt(t) for t in ticks])
    ax.set_xlabel(label)
    if ANCHOR not in ticks:
        return
    bold_tick(ax)
    ax.figure.canvas.draw()  # settle the layout so the axes width is known
    x0, x1 = ax.get_xlim()
    width_in = ax.get_window_extent().width / ax.figure.dpi
    octaves = math.log2(x1 / x0) * BAND_IN / 2 / width_in
    ax.axvspan(ANCHOR / 2**octaves, ANCHOR * 2**octaves, color=BAND, lw=0, zorder=0)


def category_axis(ax, budgets):
    """Budgets as bar groups; the headline budget's tick, if there is one, is bold."""
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([fmt(b) for b in budgets])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(budgets) - 0.45)
    bold_tick(ax)


def bold_tick(ax, value=ANCHOR, axis="x"):
    """Bold the tick labelled `value`, if the axis has one."""
    label = fmt(value)
    ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for t in ticks:
        if t.get_text() == label:
            t.set_fontweight(BOLD)


def note(ax, text, xy, offset=(0, 0), ha="center", va="bottom", **kw):
    """An in-plot label in Lato Regular, `offset` points away from the data point `xy`."""
    kw.setdefault("fontweight", BOLD)
    return ax.annotate(text, xy, xytext=offset, textcoords="offset points", ha=ha, va=va, **kw)


def legend(where, **kw):
    """The legend above the plots."""
    return where.legend(loc="outside upper center", **kw)


def hisparse_line(ax, y=0, **kw):
    return ax.axhline(y, color=HISPARSE, ls=HISPARSE_DASH, lw=LW, zorder=2, **kw)


@styled
def save(fig: Figure, name: str, out_dir: Path) -> Path:
    """Write `out_dir/<name>.pdf` and `.png` (overwriting); returns the PDF's path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=PNG_DPI)
    return out_dir / f"{name}.pdf"


# ---- result documents ----------------------------------------------------------------------------


def files(results_dir: Path, block: str) -> list[Path]:
    """The result files of a block, sorted by name: what `documents` reads."""
    return sorted((Path(results_dir) / block).glob("*.json"))


def documents(results_dir: Path, block: str) -> list[dict]:
    """Every result document of a block, sorted by file name. A block without files, a document
    of another block, or one whose file is not named after its request is an error."""
    folder = Path(results_dir) / block
    paths = files(results_dir, block)
    if not paths:
        raise FileNotFoundError(f"no result files in {folder}")
    docs = [results.read(path) for path in paths]
    if len({doc["unit"] for doc in docs}) != 1:
        raise ValueError(f"{folder}: documents in different units cannot be pooled")
    for path, doc in zip(paths, docs, strict=True):
        if doc["block"] != block or doc["request"] != path.stem:
            raise ValueError(f"{path} holds block {doc['block']!r}, request {doc['request']!r}")
    return docs


def row(doc: dict, method: tuple, budget: int, *fields: str) -> dict:
    """The row of `method`, `(method, variant)`, at `budget`; it must hold `fields`."""
    key = (method[0], budget, method[1])
    for r in doc["rows"]:
        if (r["method"], r["budget"], r["variant"]) == key:
            missing = [name for name in fields if name not in r]
            if missing:
                raise ValueError(f"row {key} has no field {missing[0]!r}")
            return r
    raise ValueError(f"{doc['block']}/{doc['request']}: no row {key}")


def budgets(docs: list[dict], method: tuple) -> list[int]:
    """The budgets at which every document has a row of `method`, `(method, variant)`,
    ascending; documents that disagree, or have none, are an error."""
    found = [
        sorted(r["budget"] for r in doc["rows"] if (r["method"], r["variant"]) == method)
        for doc in docs
    ]
    if not found[0] or any(other != found[0] for other in found):
        block = docs[0]["block"]
        raise ValueError(f"block {block}: no common budgets of {method}: {found}")
    return found[0]


def rate(docs: list[dict], name: str, method: tuple, budget: int) -> float:
    """A count pooled over the documents, per request: summed `name` over summed requests."""
    rows = [row(doc, method, budget, name, "requests") for doc in docs]
    return results.pool([r[name] for r in rows], [r["requests"] for r in rows])


def fewer_pct(docs: list[dict], name: str, method: tuple, baseline: tuple, budget: int) -> float:
    """Percent fewer `name` than the baseline, both pooled."""
    base = rate(docs, name, baseline, budget)
    return 100 * results.reduction(base, rate(docs, name, method, budget))


def _nll(docs: list[dict], method: tuple, baseline: tuple, budget: int) -> np.ndarray:
    """Per book: the mean NLL of `method` minus that of `baseline`."""
    pairs = [[row(doc, m, budget, "nll_sum", "steps") for m in (method, baseline)] for doc in docs]
    if any(a["steps"] != b["steps"] for a, b in pairs):
        raise ValueError("method and baseline were scored on different numbers of steps")
    return np.array([(a["nll_sum"] - b["nll_sum"]) / a["steps"] for a, b in pairs])


def delta_nll(docs: list[dict], method: tuple, baseline: tuple, budget: int) -> float:
    """Next-token NLL of `method` minus `baseline` in nats per decode step, averaged over books."""
    return float(_nll(docs, method, baseline, budget).mean())


def delta_nll_ci(docs: list[dict], method: tuple, baseline: tuple, budget: int) -> tuple:
    """95% book-bootstrap interval of `delta_nll` (`results.bootstrap_ci` defaults)."""
    deltas = _nll(docs, method, baseline, budget)
    return results.bootstrap_ci(deltas, lambda s: s[0] / len(deltas))


# ---- the command line ----------------------------------------------------------------------------


def _build(figure, results_dir: Path, out_dir: Path) -> None:
    data = figure.load(results_dir)
    print(save(figure.draw(data), figure.NAME, Path(out_dir) / "figures"))


def main(module: str, argv=None) -> int:
    """`kvmiss figures <name>` for the figure module `module`."""
    figure = importlib.import_module(module)
    args = cli.figure_parser(f"kvmiss figures ({figure.NAME})").parse_args(argv)
    return cli.exit_code(_build, figure, args.results, args.out)
