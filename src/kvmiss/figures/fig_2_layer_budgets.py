"""Block 2: where the cache is, per layer, at one budget.

Reads every document of block `2` (the held-out books), at one budget that the documents
have (`budget`; the command line draws the headline budget, `figures.ANCHOR` = 4,096), the rows of
`budgets.METHODS` in the default variant:

    fixed split    layer_budgets    the fixed split; the same vector in every document
    shared pool    occupancy        the shared pool's mean occupancy per layer

Bars: the fixed split. Dots: the shared pool's occupancy, averaged over the books. The y axis
runs to twice the budget, or further when a layer holds more.
"""

import math

from kvmiss import accounting
from kvmiss import figures as S
from kvmiss.replay import budgets

NAME = "fig_2_layer_budgets"
BLOCK = "2"
BLOCKS = (BLOCK,)
_, FIXED, POOL = ((method, accounting.CANONICAL) for method in budgets.METHODS)
HEADROOM = 8900 / 8192  # the y axis ends this far above its last tick
STEPS = 4  # at most this many tick intervals fit beside the 30 pt labels


def load(results_dir, budget: int = S.ANCHOR) -> dict:
    """`{"budget": tokens per layer, "fixed": [tokens per layer], "pool": [mean tokens per
    layer]}` for the rows of one budget, which the documents must have."""
    docs = S.documents(results_dir, BLOCK)
    known = S.budgets(docs, FIXED)  # one grid in every document
    if budget not in known:
        raise ValueError(f"block {BLOCK} has no rows at {budget} tokens per layer, only {known}")

    def per_layer(method, name):
        return [S.row(d, method, budget, name)[name] for d in docs]

    splits = per_layer(FIXED, "layer_budgets")
    if any(split != splits[0] for split in splits):
        raise ValueError(f"block {BLOCK}: the fixed split differs between documents")
    if sum(splits[0]) != budget * len(splits[0]):
        raise ValueError(f"the fixed split holds {sum(splits[0])} tokens, not {budget} per layer")
    occupancy = per_layer(POOL, "occupancy")
    pool = [sum(layer) / len(layer) for layer in zip(*occupancy, strict=True)]
    return {"budget": budget, "fixed": splits[0], "pool": pool}


@S.styled
def draw(data: dict):
    budget, fixed, pool = data["budget"], data["fixed"], data["pool"]
    layers = len(fixed)
    # Ticks at multiples of half the budget (of the budget, or more, when that gives too many),
    # up to the first one that covers twice the budget and every layer.
    step = budget // 2 if budget % 2 == 0 else budget
    highest = max(2 * budget, *fixed, *pool)
    while math.ceil(highest / step) > STEPS:
        step *= 2
    ticks = [step * i for i in range(math.ceil(highest / step) + 1)]
    fig, ax = S.figure(NAME)
    ax.bar(range(layers), fixed, 0.78, color=S.FIXED, zorder=3, label="Fixed split")
    equal = f"HiSparse (equal split, {S.fmt(budget)})"
    ax.axhline(budget, color="white", lw=S.LW + 2, zorder=4)
    ax.axhline(budget, color=S.HISPARSE, ls=S.HISPARSE_DASH, lw=S.LW, zorder=4, label=equal)
    dots = dict(color=S.POOL, ms=S.MS, mec="white", mew=1.2, zorder=6)
    ax.plot(range(layers), pool, "o", label="Shared pool (mean occupancy)", **dots)
    ax.set_xlim(-0.8, layers - 0.2)
    ax.set_xticks([*range(0, layers - 1, 8), layers - 1])
    ax.set_xlabel("Layer", labelpad=10)
    ax.set_ylim(0, HEADROOM * ticks[-1])
    ax.set_yticks(ticks)
    ax.set_yticklabels([S.fmt(t) for t in ticks])
    S.bold_tick(ax, budget, axis="y")
    ax.set_ylabel("GPU-cache tokens\nper layer")
    ax.set_title(f"Held-out books · {S.fmt(budget)} tokens/layer")
    # Two rows, column-major: the two methods in row 1, the reference below.
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(x) for x in ("Fixed split", equal, "Shared pool (mean occupancy)")]
    handles = [handles[i] for i in order]
    S.legend(fig, handles=handles, ncols=2, handlelength=1.2, columnspacing=1.0, labelspacing=0.3)
    return fig
