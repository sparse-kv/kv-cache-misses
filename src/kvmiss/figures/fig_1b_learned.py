"""Block 1b: learned eviction and + prefetch against HiSparse, with Bélády's
bound on eviction.

Reads every document of block `1b` (the held-out books), at every budget they have for LRU:

    ("lru", "default")       misses                 HiSparse, the baseline
    ("linear", "k0")         misses                 learned eviction
    ("linear", "k1")         misses, transfers      + prefetch of one page per step
    ("belady", "default")    misses

Solid bars: fewer misses with learned eviction. Hatched bars: fewer demand misses with prefetch;
above them the extra fetches (transfers against LRU's misses), then the value. Bélády bounds
eviction only, so its dashed cap sits over the eviction bar.
"""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from kvmiss import figures as S
from kvmiss import results

NAME = "fig_1b_learned"
BLOCK = "1b"
BLOCKS = (BLOCK,)
BASELINE = ("lru", "default")
LEARNED = ("linear", "k0")
PREFETCH = ("linear", "k1")
BELADY = ("belady", "default")
YLIM = (0, 45)

W = 0.44  # bar width (group spacing 1)
NOTE = 28  # "+X% fetches" note, pt
OFF = 6  # value-label offset above a bar or cap, points


def load(results_dir) -> dict:
    """`{"budgets": [...], "learned": [...], "prefetch": [...], "belady": [...],
    "extra_fetches": [...]}`, percent against LRU, one value per budget."""
    docs = S.documents(results_dir, BLOCK)
    budgets = S.budgets(docs, BASELINE)

    def fewer(method):
        return [S.fewer_pct(docs, "misses", method, BASELINE, b) for b in budgets]

    # LRU fetches what it misses; the prefetching policy also moves the pages it prefetches.
    extra = [
        -100
        * results.reduction(
            S.rate(docs, "misses", BASELINE, b), S.rate(docs, "transfers", PREFETCH, b)
        )
        for b in budgets
    ]
    return {
        "budgets": budgets,
        "learned": fewer(LEARNED),
        "prefetch": fewer(PREFETCH),
        "belady": fewer(BELADY),
        "extra_fetches": extra,
    }


@S.styled
def draw(data: dict):
    fig, ax = S.figure(NAME)
    groups = zip(
        data["learned"], data["prefetch"], data["extra_fetches"], data["belady"], strict=True
    )
    for i, (solid, hatched, extra, belady) in enumerate(groups):
        x0, x1 = i - W / 2 - 0.01, i + W / 2 + 0.01
        ax.bar(x0, solid, W, color=S.LEARNED, zorder=3)
        ax.bar(x1, hatched, W, color="white", edgecolor=S.LEARNED, hatch="//", lw=S.LW, zorder=3)
        cap = [x0 - W / 2, x0 + W / 2]
        ax.plot(cap, [belady, belady], color=S.BELADY, ls=S.BELADY_DASH, lw=S.LW, zorder=4)
        S.note(ax, S.pct(solid, 0), (x0, solid), (0, OFF), zorder=6)
        S.note(ax, S.pct(belady, 0), (x0, belady), (0, OFF), zorder=6)
        fetches = f"{S.signed(extra)} fetches"
        S.note(ax, fetches, (x1, hatched), (0, OFF), fontsize=NOTE, color=S.NOTE_GRAY, zorder=6)
        S.note(ax, S.pct(hatched, 0), (x1, hatched), (0, OFF + NOTE * 1.2 + 2), zorder=6)
    S.category_axis(ax, data["budgets"])
    ax.set_xlabel(S.BUDGET_LABEL)
    # HiSparse is the 0 baseline (named in the y label), no line drawn.
    marks = data["learned"] + data["prefetch"] + data["belady"]
    S.fixed(NAME, ax, "y", marks, *YLIM, [0, 10, 20, 30, 40])
    ax.set_title("Held-out books")
    ax.set_ylabel(S.FEWER_LABEL)
    dash = dict(color=S.BELADY, ls=S.BELADY_DASH, lw=S.LW)
    hatch = dict(fc="white", ec=S.LEARNED, hatch="//", lw=S.LW)
    handles = [
        Patch(fc=S.LEARNED, label="Learned eviction"),
        Line2D([], [], label="Bélády (eviction only)", **dash),
        Patch(label="+ prefetch (demand misses)", **hatch),
    ]
    # 2 + 1, filled column-major: row 1 is the two bars and Bélády sits below Learned.
    S.legend(fig, handles=handles, ncols=2, handleheight=0.9, labelspacing=0.3)
    return fig
