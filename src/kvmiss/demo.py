"""Live replay of one held-out book: HiSparse's equal split against the shared pool.

Both sides get the same GPU memory and start with an empty cache. Top: the cache each layer
holds. Bottom: the total misses so far, with one bar per layer. The replays are computed
on this machine before the window opens (a few seconds; nothing is computed while it plays),
then loop.

    uv run kvmiss demo [TRACE_DIR] [--budget 4096]

TRACE_DIR is one trace directory (default `out/traces/pg19-test-06`). Keys:

    space        pause / resume; while paused one layer is picked out and labelled on both sides
    c            while paused: the layer the pool gave the most cache / the least
    right, left  more / less cache per layer (2,048 to 8,192 tokens), at the same decode step
    up, down     faster / slower
    r            restart
    f            full screen
    q            quit

`--frames N` draws N frames without a window and exits (smoke test); `--save PNG` keeps the last.
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

from kvmiss import accounting, traces
from kvmiss.replay import budgets

TRACE = Path("out/traces/pg19-test-06")
BUDGETS = (2048, 3072, 4096, 6144, 8192)  # tokens per layer
SELECTED = 2048  # tokens Quest selects per layer and step; every layer keeps room for them
SPEEDS = (1, 2, 4, 8, 16)  # decode steps per frame
HOLD_S = 6.0  # seconds on the result before the loop restarts
EQUAL, POOL, INK, NOTE, LINE = "#7A7A7A", "#D55E00", "#1A1A1A", "#666666", "#999999"
KEYS = "space  pause      c  other layer      ← →  cache per layer      ↑ ↓  speed      r  restart"
NOTHING = "At 2,048 each layer only has room for its own selection: nothing to share."


def replay(streams: traces.Streams, budget: int) -> dict:
    """Per side, `(tokens held, misses so far)`, each `[steps, layers]`, at `budget` per layer."""
    ps = streams.page_size
    equal = budgets.equal_split(streams, budget)
    # LRU evicts only when full, so a layer holds every page it has loaded, up to its slots.
    held = np.minimum(accounting.historical_slots(budget), np.cumsum(equal.cold, axis=0)) + 1
    sides = {"equal": (held * ps, np.cumsum(equal.misses, axis=0) * ps)}
    if budget > SELECTED:
        pool = budgets.shared_pool(streams, budget, floor_tokens=SELECTED)
        sides["pool"] = ((pool.occupancy + 1) * ps, np.cumsum(pool.misses, axis=0) * ps)
    else:  # no spare memory to move between layers
        sides["pool"] = sides["equal"]
    return sides


def fewer(sides: dict) -> float:
    """Percent fewer misses with the shared pool over the whole replay."""
    return 100 * (1 - sides["pool"][1][-1].sum() / sides["equal"][1][-1].sum())


class View:
    """The two-column picture of one budget, drawn into `fig`."""

    def __init__(self, fig, sides: dict, budget: int):
        self.sides, self.marks = sides, []
        steps, layers = sides["equal"][0].shape
        self.steps, self.layers = steps, layers
        x = np.arange(1, layers + 1)
        self.top = max(2 * budget, -(-int(sides["pool"][0].max()) // SELECTED) * SELECTED)
        self.miss_top = max(1, *(s[1][-1].max() for s in sides.values())) * 1.08
        fig.clf()
        title = f"Same GPU memory: {layers} layers × {budget:,} tokens"
        fig.text(0.065, 0.94, title, fontsize=44, va="center", color=INK)
        self.step = fig.text(0.935, 0.865, "", fontsize=30, ha="right", va="center", color=NOTE)
        self.art = {}
        columns = (
            ("equal", "HiSparse: equal split", EQUAL, 0.065),
            ("pool", "Shared pool", POOL, 0.555),
        )
        for key, name, color, left in columns:
            fig.text(left, 0.865, name, fontsize=36, color=color, va="center")
            ax = fig.add_axes([left, 0.50, 0.38, 0.27])
            bars = ax.bar(x, np.zeros(layers), width=0.82, color=color, lw=0)
            ax.axhline(budget, color=INK, ls="--", lw=2, zorder=3)
            ax.axhline(SELECTED, color=LINE, lw=2, zorder=3)
            ticks = sorted({SELECTED, budget, 2 * budget})
            ax.set(ylim=(0, self.top), xlim=(0.2, layers + 0.8), xticks=[])
            ax.set_yticks(ticks, [f"{v:,}" for v in ticks], fontsize=22)
            ax.set_title("Cache held by each layer (tokens)", fontsize=26, loc="left", pad=10)
            ax2 = fig.add_axes([left, 0.15, 0.38, 0.19])
            mbars = ax2.bar(x, np.zeros(layers), width=0.82, color=color, lw=0)
            ax2.set(ylim=(0, self.miss_top), xlim=(0.2, layers + 0.8), yticks=[])
            ticks = sorted({1, layers, *range(12, layers, 12)})
            ax2.set_xticks(ticks, [f"layer {v}" if v == 1 else str(v) for v in ticks], fontsize=22)
            # the titles sit well above the bars, so a label on the tallest bar stays below them
            ax2.set_title("Total misses so far", fontsize=26, loc="left", pad=33)
            count = ax2.set_title("", fontsize=34, color=color, loc="right", pad=33)
            for a in (ax, ax2):
                a.spines[["top", "right"]].set_visible(False)
            ax2.spines["left"].set_visible(False)
            self.art[key] = (ax, ax2, bars, mbars, count)
        self.keys = fig.text(0.065, 0.045, KEYS, fontsize=20, color=NOTE, va="center")
        result = (
            f"This request: {fewer(sides):.1f}% fewer misses with the same memory. Nothing tuned."
        )
        self.result = fig.text(
            0.5, 0.045, result if budget > SELECTED else NOTHING,
            fontsize=32, color=POOL, ha="center", va="center", visible=False,
        )  # fmt: skip

    def draw(self, t: int) -> None:
        self.step.set_text(f"decode step {t + 1:,}")
        for key, (_, _, bars, mbars, count) in self.art.items():
            held, missed = self.sides[key]
            for bar, h in zip(bars, held[t], strict=True):
                bar.set_height(h)
            for bar, h in zip(mbars, missed[t], strict=True):
                bar.set_height(h)
            count.set_text(f"{int(missed[t].sum()):,}")
        final = t >= self.steps - 1
        self.keys.set_visible(not final)
        self.result.set_visible(final)

    def label(self, t: int, most: bool) -> None:
        """Pick out the layer the pool has given the most (or the least) cache at step `t`: dim
        the others and write its cache and its misses on both sides. Nothing is labelled until
        that layer holds something else than under the equal split."""
        self.unlabel()
        held_pool = self.sides["pool"][0][t]
        layer = int(held_pool.argmax() if most else held_pool.argmin())
        # Early on both sides are still filling and hold the same: nothing has grown or shrunk.
        if held_pool[layer] == self.sides["equal"][0][t, layer] or np.ptp(held_pool) == 0:
            return
        ha = "right" if layer > self.layers * 0.6 else "left"
        box = dict(facecolor="white", edgecolor="none", alpha=0.92, pad=4)
        verbs = {"equal": ("stops at", "holds"), "pool": ("grows to", "shrinks to")}
        for key, (ax, ax2, bars, mbars, _) in self.art.items():
            for i, bar in enumerate((*bars, *mbars)):
                bar.set_alpha(1.0 if i % self.layers == layer else 0.3)
            held, missed = (int(a[t, layer]) for a in self.sides[key])
            worse = key == "pool" and missed > self.sides["equal"][1][t, layer]
            more = ": a few more here" if worse else ""
            texts = (
                (ax, held, 0.86 * self.top, f"layer {layer + 1}: {verbs[key][not most]} {held:,}"),
                (ax2, missed, 0.72 * self.miss_top, f"{missed:,} misses{more}"),
            )  # fmt: skip
            for a, value, y_min, text in texts:
                y = max(y_min, value + 0.03 * a.get_ylim()[1])
                x = layer + 1
                self.marks += a.plot([x, x], [value, y], color=INK, lw=1.5, zorder=5, clip_on=False)
                self.marks.append(
                    a.text(
                        x + (0.6 if ha == "right" else -0.6),
                        y,
                        text,
                        fontsize=26,
                        ha=ha,
                        va="bottom",
                        color=INK,
                        bbox=box,
                        zorder=6,
                        clip_on=False,
                    )  # fmt: skip
                )

    def unlabel(self) -> None:
        for mark in self.marks:
            mark.remove()
        self.marks = []
        for _, _, bars, mbars, _ in self.art.values():
            for bar in (*bars, *mbars):
                bar.set_alpha(1.0)


class Demo:
    """State of the live replay: budget, decode step, speed, pause."""

    def __init__(self, fig, streams: traces.Streams, budget: int, budgets_shown=BUDGETS):
        self.fig, self.budgets = fig, tuple(budgets_shown)
        self.b = self.budgets.index(budget)
        self.t, self.speed, self.paused, self.most, self.done_at = 0, 1, False, True, None
        self.replays = {}
        for b in self.budgets:  # everything up front, so that no key press waits for a replay
            start = time.time()
            self.replays[b] = sides = replay(streams, b)
            equal, pool = (int(sides[k][1][-1].sum()) for k in ("equal", "pool"))
            print(
                f"{b:>5,} tokens/layer: equal split {equal:>10,} misses, shared pool {pool:>10,}"
                f" ({fewer(sides):.1f}% fewer)  [{time.time() - start:.1f} s]"
            )
        self.rebuild()

    @property
    def budget(self) -> int:
        return self.budgets[self.b]

    def rebuild(self) -> None:
        self.view = View(self.fig, self.replays[self.budget], self.budget)
        self.show()

    def show(self) -> None:
        self.view.unlabel()
        self.view.draw(self.t)
        if self.paused and self.budget > SELECTED:
            self.view.label(self.t, self.most)
        self.fig.canvas.draw_idle()

    def tick(self, _=None) -> None:
        last = self.view.steps - 1
        if self.paused:
            return
        if self.t >= last:  # hold on the result, then loop
            self.done_at = self.done_at or time.time()
            if time.time() - self.done_at > HOLD_S:
                self.t, self.done_at = 0, None
                self.show()  # the loop restarts on decode step 1, like the first pass
            return
        self.t = min(last, self.t + SPEEDS[self.speed])
        self.show()

    def key(self, event) -> None:
        k = event.key
        if k == " ":
            self.paused = not self.paused
        elif k == "c" and self.paused:
            self.most = not self.most
        elif k in ("right", "left"):
            self.b = min(len(self.budgets) - 1, max(0, self.b + (1 if k == "right" else -1)))
            self.done_at = None
            return self.rebuild()
        elif k in ("up", "down"):
            self.speed = min(len(SPEEDS) - 1, max(0, self.speed + (1 if k == "up" else -1)))
        elif k == "r":
            self.t, self.done_at, self.paused = 0, None, False
        elif k == "q":
            import matplotlib.pyplot as plt

            plt.close(self.fig)
            sys.exit(0)  # closing the figure alone does not end every backend's window loop
        self.show()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kvmiss demo", description=__doc__.split("\n")[0])
    ap.add_argument("trace_dir", type=Path, nargs="?", default=TRACE)
    ap.add_argument("--budget", type=int, default=4096, choices=BUDGETS)
    ap.add_argument("--dpi", type=float, default=70, help="window is 19.2 x 10.8 in at this dpi")
    ap.add_argument("--frames", type=int, help="draw this many frames without a window, then exit")
    ap.add_argument("--save", type=Path, help="with --frames: write the last frame to this PNG")
    args = ap.parse_args(argv)
    if args.frames is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    try:
        streams = traces.load_streams(args.trace_dir)
    except traces.TraceError as e:
        print(
            f"demo: {e}\ndemo: run ./reproduce.sh first to fetch the traces, or pass a trace "
            "directory",
            file=sys.stderr,
        )
        return 2
    plt.rcParams["font.sans-serif"] = ["Lato", *plt.rcParams["font.sans-serif"]]
    for name in list(plt.rcParams):  # our keys must not trigger matplotlib's own shortcuts
        if name.startswith("keymap.") and name != "keymap.fullscreen":
            plt.rcParams[name] = []
    print(f"replaying {streams.meta['request_id']} ({streams.meta.get('title', '')}) ...")
    fig = plt.figure(figsize=(19.2, 10.8), dpi=args.dpi, facecolor="white")
    headless = args.frames is not None
    demo = Demo(fig, streams, args.budget, (args.budget,) if headless else BUDGETS)
    if headless:
        for _ in range(args.frames):
            demo.tick()
        fig.canvas.draw()
        if args.save:
            fig.savefig(args.save, dpi=100)
        print(f"drew {args.frames} frames, at decode step {demo.t + 1}")
        return 0
    fig.canvas.mpl_connect("key_press_event", demo.key)
    fig.canvas.manager.set_window_title("Shared pool: live replay")
    anim = FuncAnimation(fig, demo.tick, interval=33, cache_frame_data=False)  # noqa: F841
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
