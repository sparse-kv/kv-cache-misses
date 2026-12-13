"""Block 4: sticky selection with the full model, against skipping and with learned eviction.

From every document of block `4` (the development books, one budget), the row `lru`
(HiSparse, the baseline) and the rows of `skipping.BLOCK_4`, in the variant `skipping.VARIANT`:
one series each for skipping by Quest score, sticky selection, and learned eviction (first
alone, then under the same bonuses), and the control.

Each point is fetches saved against LRU (`figures.fewer_pct` of `fetched`, x) and ΔNLL against
LRU (`figures.delta_nll`, y), lower right is better. The dotted line is the ΔNLL of the control,
a bonus that seldom moves a page: an empirical reference for how far a small change to the run
moves the NLL of the reference tokens, against which the arms are read besides zero.
"""

from matplotlib.lines import Line2D

from kvmiss import figures as S
from kvmiss.replay import skipping

NAME = "fig_4_sticky"
BLOCKS = ("4",)
VARIANT = skipping.VARIANT
BASELINE = ("lru", VARIANT)
(CONTROL,) = skipping.BLOCK_4["control"]
SERIES = {  # key of `skipping.BLOCK_4`: (legend, colour, marker, methods in the order drawn)
    key: (label, colour, marker, skipping.BLOCK_4[key])
    for key, label, colour, marker in (
        ("skipping", "Skipping", S.SKIP, "o"),
        ("sticky", "Sticky selection", S.STICKY, "D"),
        ("learned", "Sticky + learned eviction", S.LEARNED, "s"),
    )
}
SAVED_MAX = 70
NLL = (-0.002, 0.022, [0, 0.01, 0.02])


def load(results_dir) -> dict:
    """`{"budget": b, "books": n, "control": ΔNLL, "series": {key: {"saved": [%], "delta_nll":
    [...]}}}`, in the order of `SERIES`."""
    docs = S.documents(results_dir, BLOCKS[0])
    at = S.budgets(docs, BASELINE)
    if len(at) != 1:
        raise ValueError(f"the block 4 documents hold more than one budget: {at}")
    budget = at[0]

    def point(method):
        key = (method, VARIANT)
        return S.fewer_pct(docs, "fetched", key, BASELINE, budget), S.delta_nll(
            docs, key, BASELINE, budget
        )

    series = {}
    for key, (*_, methods) in SERIES.items():
        saved, nll = zip(*(point(m) for m in methods), strict=True)
        series[key] = {"saved": list(saved), "delta_nll": list(nll)}
    control = S.delta_nll(docs, (CONTROL, VARIANT), BASELINE, budget)
    return {"budget": budget, "books": len(docs), "control": control, "series": series}


@S.styled
def draw(data: dict):
    fig, ax = S.figure(NAME)
    ax.axhline(data["control"], color=S.NOTE_GRAY, ls=":", lw=S.LW, zorder=2)
    S.note(ax, "control", (SAVED_MAX, data["control"]), (-6, 6), "right", color=S.NOTE_GRAY)
    handles = []
    for key, (label, colour, marker, _) in SERIES.items():
        s = data["series"][key]
        ax.plot(s["saved"], s["delta_nll"], color=colour, marker=marker, zorder=3, label=key)
        handles.append(Line2D([], [], color=colour, marker=marker, label=label))
    saved = [v for s in data["series"].values() for v in s["saved"]]
    nll = [v for s in data["series"].values() for v in s["delta_nll"]] + [data["control"]]
    S.fixed(f"{NAME} (fetches saved)", ax, "x", saved, 0, SAVED_MAX, [0, 20, 40, 60])
    S.fixed(f"{NAME} (ΔNLL)", ax, "y", nll, *NLL[:2], NLL[2], ["0", "0.01", "0.02"])
    ax.grid(axis="x")
    ax.set_xlabel(S.FETCHES_LABEL.replace("\n", " "))
    ax.set_ylabel("ΔNLL (nats/token)")
    books = f"{data['books']} dev book{'s' if data['books'] != 1 else ''}"
    ax.set_title(f"Full model · {S.fmt(data['budget'])} tokens/layer · {books}")
    S.legend(fig, handles=handles, ncols=1, labelspacing=0.3)
    return fig
