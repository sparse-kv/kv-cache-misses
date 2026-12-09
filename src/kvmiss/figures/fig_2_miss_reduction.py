"""Block 2: fewer misses than HiSparse for the fixed split and the shared pool.

Reads every document of block `2` (top: the held-out books) and `2-newdomain` (bottom: the
new-domain prompts), at every budget they have for the equal split (the same in both). A block
without documents leaves its panel out; with neither, the figure is an error:

    ("equal", "default")    misses, requests    HiSparse, the baseline
    ("fixed", "default")    misses, requests    the fixed split, fitted on the dev books
    ("pool", "default")     misses, requests    the shared pool

A value is the pooled miss rate's reduction against the equal split.
"""

from matplotlib.patches import Patch

from kvmiss import accounting
from kvmiss import figures as S
from kvmiss.replay import budgets

NAME = "fig_2_miss_reduction"
PANELS = (("2", "Held-out books"), ("2-newdomain", "New-domain prompts"))
BLOCKS = tuple(block for block, _ in PANELS)
BASELINE, FIXED, POOL = ((method, accounting.CANONICAL) for method in budgets.METHODS)
YLIM = (0, 32)

W = 0.475  # bars as wide as a 30 pt label
GAP = 0.012  # half the gap between a group's two bars
OFF = 4  # value-label offset, points
INSIDE_PT = 28  # inside-bar label size
INSIDE_MIN = 8  # a bar at least this tall (%) carries its shared-pool label inside its top


def load(results_dir) -> dict:
    """`{"budgets": [...], block: {"fixed": [...], "pool": [...]}}`, percent, per budget, for the
    blocks that have documents."""
    present = [block for block, _ in PANELS if S.files(results_dir, block)]
    data = {}
    for block in present or [BLOCKS[0]]:  # with none, `documents` says what is missing
        docs = S.documents(results_dir, block)
        shown = S.budgets(docs, BASELINE)
        if data.setdefault("budgets", shown) != shown:
            raise ValueError(f"block {block} has budgets {shown}, not {data['budgets']}")
        data[block] = {
            name: [S.fewer_pct(docs, "misses", method, BASELINE, b) for b in shown]
            for name, method in (("fixed", FIXED), ("pool", POOL))
        }
    return data


@S.styled
def draw(data: dict):
    budgets = data["budgets"]
    panels = [(block, title) for block, title in PANELS if block in data]
    fig, axes = S.figure(NAME, nrows=len(panels), sharex=True, sharey=True, squeeze=False)
    axes = axes[:, 0]
    # The fixed-split value sits above its bar; the shared-pool value sits inside the top of its
    # bar in white (above it if the bar is short), so neighbouring labels never touch.
    for ax, (block, title) in zip(axes, panels, strict=True):
        fixed, pool = data[block]["fixed"], data[block]["pool"]
        for i, (f, p) in enumerate(zip(fixed, pool, strict=True)):
            xf, xp = i - W / 2 - GAP, i + W / 2 + GAP
            ax.bar(xf, f, W, color=S.FIXED, zorder=3)
            ax.bar(xp, p, W, color=S.POOL, zorder=3)
            S.note(ax, S.pct(f, 1), (xf, f), (0, OFF), zorder=5)
            if p >= INSIDE_MIN:
                style = dict(va="top", color="white", fontsize=INSIDE_PT)
                S.note(ax, S.pct(p, 1), (xp, p), (0, -OFF - 12), zorder=5, **style)
            else:
                S.note(ax, S.pct(p, 1), (xp, p), (0, OFF), zorder=5)
        ax.set_title(title)
        S.category_axis(ax, budgets)
    values = [v for block, _ in panels for v in data[block]["fixed"] + data[block]["pool"]]
    S.fixed(NAME, axes[0], "y", values, *YLIM, [0, 10, 20, 30])  # shared by the panels
    axes[-1].set_xlabel(S.BUDGET_LABEL)
    fig.supylabel(S.FEWER_LABEL)
    handles = [Patch(fc=S.FIXED, label="Fixed split"), Patch(fc=S.POOL, label="Shared pool")]
    S.legend(fig, handles=handles, ncols=2, handlelength=1.3)
    fig.get_layout_engine().set(hspace=0.06)
    return fig
