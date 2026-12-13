"""Block 1a: fewer misses than HiSparse (LRU, equal split) against the budget, for the classic
policies and Bélády.

Reads every document of block `1a` (the held-out books): rows `(policy, budget, VARIANT)`
with `misses` and `requests` for LRU and the eight policies below, at every budget the
documents have for LRU. A value is
the pooled miss rate's reduction against LRU.

Drawn: Bélády, 2Q (11/16 protected), LFU, FIFO and random as lines, and one shaded min..max
envelope for CLOCK, SIEVE and ARC, which stay near LRU. Every series has a direct label; the
values at 4,096 are annotated when the documents have that budget.
"""

import math

import matplotlib.patheffects as pe

from kvmiss import accounting
from kvmiss import figures as S

NAME = "fig_1a_classic"
BLOCK = "1a"
BLOCKS = (BLOCK,)
VARIANT = accounting.variant(reserve_newest=False)  # the accounting the block was computed with
BASELINE = ("lru", VARIANT)
LINES = ("random", "fifo", "lfu", "2q_11of16", "belady")  # drawing order, back to front
GROUP = ("clock", "sieve", "arc")  # the near-LRU envelope
YLIM = (-60, 48)
ENVELOPE_X = 3500 / 3072  # where the envelope's label starts, in units of the second budget


def load(results_dir) -> dict:
    """`{"budgets": [...], "fewer_pct": {policy: [one value per budget]}}`."""
    docs = S.documents(results_dir, BLOCK)
    budgets = S.budgets(docs, BASELINE)
    fewer = {
        policy: [S.fewer_pct(docs, "misses", (policy, VARIANT), BASELINE, b) for b in budgets]
        for policy in LINES + GROUP
    }
    return {"budgets": budgets, "fewer_pct": fewer}


@S.styled
def draw(data: dict):
    budgets, y = data["budgets"], data["fewer_pct"]
    lo = [min(y[k][i] for k in GROUP) for i in range(len(budgets))]
    hi = [max(y[k][i] for k in GROUP) for i in range(len(budgets))]
    bound = math.ceil(max(abs(v) for v in lo + hi))  # stated in the label, as a whole percent
    # The y axis ends at 48 unless Bélády needs more; FIFO's label sits below its lowest point.
    top = max(YLIM[1], max(y["belady"]) + 9)

    fig, ax = S.figure(NAME)
    S.budget_axis(ax, ticks=budgets)
    # At 30 pt neighbouring tick labels collide: the second and fourth drop one line.
    ax.set_xticklabels([("\n" if i in (1, 3) else "") + S.fmt(b) for i, b in enumerate(budgets)])
    S.bold_tick(ax)
    S.hisparse_line(ax)
    halo = [pe.Stroke(linewidth=S.LW + 3, foreground="white"), pe.Normal()]
    text_halo = [pe.withStroke(linewidth=8, foreground="white")]

    ax.fill_between(budgets, lo, hi, color=S.CLASSIC_BAND, lw=0, zorder=1)
    style = {
        "random": dict(color=S.RANDOM_LINE, ls="-", marker="s", mfc=S.RANDOM, mec=S.RANDOM_LINE),
        "fifo": dict(color=S.CLASSIC, ls=(0, (7, 2.5, 1.5, 2.5)), marker="o", mfc=S.CLASSIC),
        "lfu": dict(color=S.CLASSIC, ls=(0, (1, 1.6)), marker="D", mfc="white"),
        "2q_11of16": dict(color=S.CLASSIC, ls="-", marker="s", mfc=S.CLASSIC, path_effects=halo),
        "belady": dict(color=S.BELADY, ls=S.BELADY_DASH, marker="o", mfc="white"),
    }
    for z, policy in enumerate(LINES):
        ax.plot(budgets, y[policy], zorder=3 + z, clip_on=False, label=policy, **style[policy])

    ticks = [-40, -20, 0, 20, 40]
    values = [v for k in LINES + GROUP for v in y[k]]
    S.fixed(NAME, ax, "y", values, YLIM[0], top, ticks, [str(t).replace("-", "−") for t in ticks])
    ax.set_ylabel(S.FEWER_LABEL)
    ax.set_title("Held-out books")

    def at(policy, budget):
        return y[policy][budgets.index(budget)]

    # Direct labels next to their lines, at the last budgets: text, policy, budget, offset in
    # points, alignment, colour, white halo. Then, where the documents have the headline budget,
    # the values there.
    last, before, third = budgets[-1], budgets[-2:][0], budgets[:3][-1]
    labels = [
        ("Bélády", "belady", before, (14, 4), "left", "bottom", S.BELADY, False),
        ("2Q", "2q_11of16", last, (0, 10), "right", "bottom", S.CLASSIC, True),
        ("LFU", "lfu", last, (-16, 0), "right", "center", S.CLASSIC, True),
        ("FIFO", "fifo", before, (14, -8), "left", "top", S.CLASSIC, True),
        ("Random", "random", third, (14, 12), "left", "bottom", S.RANDOM_TEXT, True),
    ]
    if S.ANCHOR in budgets:
        b = S.ANCHOR
        labels += [
            (S.signed(at("belady", b)), "belady", b, (0, 12), "center", "bottom", S.INK, False),
            (S.signed(at("2q_11of16", b), 1), "2q_11of16", b, (12, -12), "left", "top")
            + (S.CLASSIC, True),
            (S.signed(at("lfu", b)), "lfu", b, (12, -3), "left", "center", S.CLASSIC, True),
            (S.signed(at("fifo", b)), "fifo", b, (0, -12), "center", "top", S.CLASSIC, False),
        ]
    for text, policy, budget, offset, ha, va, color, haloed in labels:
        effects = text_halo if haloed else None
        xy = (budget, at(policy, budget))
        S.note(ax, text, xy, offset, ha, va, color=color, path_effects=effects, zorder=8)
    # The envelope: two lines above the band, between it and Bélády, right of the second budget.
    x = budgets[:2][-1] * ENVELOPE_X
    for j, text in enumerate((f"within ±{bound}% of LRU", "CLOCK, SIEVE, ARC:")):
        S.note(ax, text, (x, max(hi)), (0, 14 + 34 * j), "left", color=S.CLASSIC, zorder=8)
    # In-plot labels never resize the axes (the six tick labels need the full width).
    for t in ax.texts:
        t.set_in_layout(False)
    return fig
