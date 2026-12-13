"""Block 3: skipping the lowest-scoring half of the uncached selected pages (lossy).

Top ("Trace replay"), from every document of block `3`, at every budget they have for LRU:

    lru            fetched, requests    HiSparse, the baseline
    score_1of2     fetched, requests    skipping by Quest score
    random_1of2    fetched, requests    skipping at random, same rate

all in the variant `skipping.VARIANT`; the two skipping rows are the frozen rules
(`skipping.FROZEN`).

Bottom, from every document of block `3-model`, which hold one budget (the full model on its
own trajectory), the same three rows with `fetched`, `requests`, `nll_sum` and `steps`: ΔNLL
against LRU with its 95% book-bootstrap interval (`figures.delta_nll`, `figures.delta_nll_ci`)
on the left, fetches saved on the right. HiSparse has no row there (0 and 0 by definition).
Without `3-model` documents the figure is the top half alone.
"""

import numpy as np
from matplotlib.lines import Line2D

from kvmiss import figures as S
from kvmiss.replay import skipping

NAME = "fig_3_skipping"
BLOCKS = ("3", "3-model")  # trace replay, full model
VARIANT = skipping.VARIANT
BASELINE = ("lru", VARIANT)
ARMS = {arm: (skipping.FROZEN[f"{arm}_rule"], VARIANT) for arm in ("score", "random")}
YLIM = (-3, 48)
XPAD = (2900 / 3072, 8700 / 8192)  # room left and right of the first and last budget
NLL_MAX = 0.033
SAVED_MAX = 45


def load(results_dir) -> dict:
    """`{"budgets": [...], "trace": {arm: [% fewer fetches per budget]}}` for the arms `score` and
    `random`, and with `3-model` documents also `"model_budget": b, "model": {arm: {"delta_nll":
    x, "ci": (lo, hi), "saved": %}}`."""
    replay = S.documents(results_dir, BLOCKS[0])
    budgets = S.budgets(replay, BASELINE)
    data = {"budgets": budgets, "trace": {}}
    for arm, method in ARMS.items():
        data["trace"][arm] = [S.fewer_pct(replay, "fetched", method, BASELINE, b) for b in budgets]
    if not S.files(results_dir, BLOCKS[1]):
        return data
    model = S.documents(results_dir, BLOCKS[1])
    at = S.budgets(model, BASELINE)
    if len(at) != 1:
        raise ValueError(f"the full-model documents hold more than one budget: {at}")
    anchor = at[0]
    data |= {"model_budget": anchor, "model": {}}
    for arm, method in ARMS.items():
        data["model"][arm] = {
            "delta_nll": S.delta_nll(model, method, BASELINE, anchor),
            "ci": S.delta_nll_ci(model, method, BASELINE, anchor),
            "saved": S.fewer_pct(model, "fetched", method, BASELINE, anchor),
        }
    return data


GRAY = dict(color=S.RANDOM_LINE, marker="s", mfc=S.RANDOM, mec=S.RANDOM_LINE)
BAR = dict(lw=S.LW, capsize=8, capthick=S.LW)


@S.styled
def draw(data: dict):
    budgets, trace, model = data["budgets"], data["trace"], data.get("model")
    fig = S.new_figure(NAME)
    if model is None:
        top = fig
    else:
        top, bot = fig.subfigures(2, 1, height_ratios=[1.3, 1], hspace=0.02)
        fig.get_layout_engine().set(wspace=0.06)
    a = top.subplots()

    # Top: trace replay against the budget (lines and markers only; the intervals are smaller
    # than the markers, and the bottom panel carries the numbers).
    S.budget_axis(a, ticks=budgets, lo=budgets[0] * XPAD[0], hi=budgets[-1] * XPAD[1])
    S.hisparse_line(a)
    a.plot(budgets, trace["random"], zorder=3, label="random", **GRAY)
    a.plot(budgets, trace["score"], color=S.SKIP, marker="o", zorder=4, label="score")
    a.set_title("Trace replay", pad=14)
    S.fixed(f"{NAME} (trace replay)", a, "y", trace["score"] + trace["random"], *YLIM, [0, 20, 40])
    a.set_ylabel(S.FETCHES_LABEL)

    handles = [
        Line2D([], [], color=S.SKIP, marker="o", label="Quest score"),
        Line2D([], [], label="Random", **GRAY),
        Line2D([], [], color=S.HISPARSE, ls=S.HISPARSE_DASH, label="HiSparse"),
    ]
    if model is not None:
        handles.append(_full_model(bot, model, data["model_budget"]))
    S.legend(top, handles=handles, ncols=2, columnspacing=1.5, labelspacing=0.3)
    return fig


def _full_model(bot, model: dict, budget: int):
    """The bottom half: ΔNLL and fetches saved, two rows, Quest score on top. Returns the
    legend entry of the interval."""
    b, c = bot.subplots(1, 2, sharey=True, width_ratios=[1.45, 1])
    rows = {
        "score": ("Quest score", 1, S.SKIP, S.SKIP, "o", S.QUEST_TEXT),
        "random": ("Random", 0, S.RANDOM, S.RANDOM_LINE, "s", S.RANDOM_TEXT),
    }
    for arm, (_, r, fc, ec, marker, tc) in rows.items():
        dnll, saved = model[arm]["delta_nll"], model[arm]["saved"]
        lo, hi = model[arm]["ci"]
        xerr = [[dnll - lo], [hi - dnll]]
        b.errorbar([dnll], [r], xerr=xerr, fmt=marker, color=ec, mfc=fc, mec=ec, zorder=4, **BAR)
        S.note(b, f"{dnll:+.4f}", (dnll, r), (0, 14), color=tc)
        c.barh([r], [saved], 0.5, color=fc, edgecolor=ec, lw=1.5, zorder=3)
        S.note(c, S.pct(saved, 1), (saved, r), (-10, 0), "right", "center", color=S.INK)
    b.set_ylim(-0.6, 1.6)
    b.set_yticks([1, 0])
    b.set_yticklabels([rows["score"][0], rows["random"][0]])
    for t, arm in zip(b.get_yticklabels(), ("score", "random"), strict=True):
        t.set_color(rows[arm][5])
        t.set_fontweight(S.BOLD)
    b.tick_params(axis="y", length=0)
    for ax in (b, c):
        ax.grid(False)
        ax.grid(axis="x")
    nll = [v for m in model.values() for v in (*m["ci"], m["delta_nll"])]
    ticks = [0, 0.01, 0.02, 0.03]
    S.fixed(f"{NAME} (ΔNLL)", b, "x", nll, 0, NLL_MAX, ticks, ["0", "0.01", "0.02", "0.03"])
    # Two-line headers instead of x labels: the narrow fetches panel has no room for one.
    b.set_title("ΔNLL (nats/token),\nlower is better", pad=10)
    saved = [m["saved"] for m in model.values()]
    S.fixed(f"{NAME} (fetches saved)", c, "x", saved, 0, SAVED_MAX, [0, 20, 40])
    c.set_title(S.FETCHES_LABEL, pad=10, loc="right")
    c.tick_params(axis="y", length=0)
    bot.suptitle(f"Full model · {S.fmt(budget)} tokens/layer")
    # A whisker with caps at no data point, so only its legend entry shows.
    off = b.errorbar([np.nan], [np.nan], xerr=[[0.001]], fmt="none", color=S.INK, **BAR)
    off.set_label("95% CI (ΔNLL)")
    return off
