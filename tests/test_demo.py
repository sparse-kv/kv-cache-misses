"""The demo replay: headless smoke test and the live mode's key handling."""

import importlib
import subprocess
import sys

import matplotlib
import pytest

from kvmiss.replay import budgets

pytestmark = pytest.mark.pool


@pytest.fixture(scope="module")
def replay():
    matplotlib.use("Agg")
    return importlib.import_module("kvmiss.demo")


def test_frames_smoke(mini_dir, tmp_path):
    png = tmp_path / "frame.png"
    demo = [sys.executable, "-m", "kvmiss.cli", "demo"]
    cmd = [*demo, str(mini_dir), "--frames", "3", "--budget", "3072"]
    run = subprocess.run([*cmd, "--save", str(png)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "11,472 misses" in run.stdout and "10,624" in run.stdout  # pinned in test_budgets
    assert "drew 3 frames, at decode step 7" in run.stdout
    assert png.stat().st_size > 10_000


def test_missing_trace_is_reported(replay, tmp_path, capsys):
    assert replay.main([str(tmp_path / "nowhere"), "--frames", "1"]) == 2
    err = capsys.readouterr().err
    assert "no `done` marker" in err and "run ./reproduce.sh first" in err


def test_replay_matches_budgets(replay, mini):
    sides = replay.replay(mini, 3072)
    equal, pool = budgets.equal_split(mini, 3072), budgets.shared_pool(mini, 3072)
    assert sides["equal"][1][-1].sum() == equal.totals()[1]
    assert sides["pool"][1][-1].sum() == pool.totals()[1]
    held = sides["equal"][0]
    assert held.shape == (mini.steps, mini.layers) and held.max() <= 3072
    assert (held[1:] >= held[:-1]).all()  # an equal-split layer only fills up
    # the pool moves memory between layers but never holds more than the equal split in total
    assert sides["pool"][0].sum(axis=1).max() <= 3072 * mini.layers
    assert sides["pool"][0].min() >= mini.page_size
    same = replay.replay(mini, 2048)  # room for the selection only: nothing to share
    assert same["pool"] is same["equal"]


def test_live_keys(replay, mini):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent

    fig = plt.figure(figsize=(19.2, 10.8), dpi=50)
    demo = replay.Demo(fig, mini, 3072)  # at this budget the pool has moved memory by step 11

    def press(key):
        demo.key(KeyEvent("key_press_event", fig.canvas, key))

    for _ in range(5):
        demo.tick()
    assert demo.t == 10  # two decode steps per frame by default
    press(" ")
    demo.tick()
    assert demo.t == 10 and demo.view.marks  # paused, one layer labelled
    labels = [m.get_text() for m in demo.view.marks if hasattr(m, "get_text")]
    assert any("grows to" in s for s in labels) and any("misses" in s for s in labels)
    press("c")
    assert any("shrinks to" in m.get_text() for m in demo.view.marks if hasattr(m, "get_text"))
    press(" ")
    assert not demo.view.marks
    press("up")
    demo.tick()
    assert demo.t == 14
    press("right")
    assert demo.budget == 4096 and demo.t == 14  # the budget changes, the step stays
    for _ in range(5):
        press("left")
    assert demo.budget == 2048  # clamps at the smallest budget
    press(" ")
    assert not demo.view.marks  # nothing to label when nothing is shared
    press("r")
    assert demo.t == 0 and not demo.paused
    while demo.t < mini.steps - 1:
        demo.tick()
    assert demo.view.result.get_visible() and "nothing to share" in demo.view.result.get_text()
    press("right")
    assert "fewer misses" in demo.view.result.get_text()
    fig.canvas.draw()
    plt.close(fig)


def test_loop_restarts_on_the_first_step(replay, mini, monkeypatch):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(19.2, 10.8), dpi=50)
    demo = replay.Demo(fig, mini, 4096, (4096,))
    while demo.t < mini.steps - 1:
        demo.tick()
    demo.tick()
    assert demo.t == mini.steps - 1 and demo.view.result.get_visible()  # holding on the result
    monkeypatch.setattr(replay, "HOLD_S", 0.0)
    demo.tick()  # the hold expires
    assert demo.t == 0 and demo.view.step.get_text() == "decode step 1"
    assert not demo.view.result.get_visible()
    demo.tick()
    assert demo.t == 2 and demo.view.step.get_text() == "decode step 3"
    plt.close(fig)


def test_no_label_before_the_pool_moves_memory(replay):
    import matplotlib.pyplot as plt
    import numpy as np

    # step 0: both sides still filling, the same on each; step 1: the pool has moved memory;
    # step 2: every layer holds the same
    equal = np.array([[1024, 2048, 1536], [4096, 4096, 4096], [4096, 4096, 4096]])
    pool = np.array([[1024, 2048, 1536], [4096, 6144, 2048], [4096, 4096, 4096]])
    missed = np.array([[16, 16, 16], [32, 48, 64], [48, 64, 80]])
    fig = plt.figure(figsize=(19.2, 10.8), dpi=50)
    view = replay.View(fig, {"equal": (equal, missed), "pool": (pool, missed)}, 4096)
    for t in (0, 2):
        for most in (True, False):
            view.label(t, most)
            assert not view.marks  # nothing has grown or shrunk
    view.label(1, True)
    texts = [m.get_text() for m in view.marks[1::2]]
    assert "layer 2: stops at 4,096" in texts and "layer 2: grows to 6,144" in texts
    view.label(1, False)
    texts = [m.get_text() for m in view.marks[1::2]]
    assert "layer 3: holds 4,096" in texts and "layer 3: shrinks to 2,048" in texts
    plt.close(fig)


def test_c_key_at_the_first_step(replay, mini):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent

    fig = plt.figure(figsize=(19.2, 10.8), dpi=50)
    demo = replay.Demo(fig, mini, 4096, (4096,))
    equal, pool = (demo.view.sides[k][0][0] for k in ("equal", "pool"))
    assert (equal == pool).all()  # at the first step both sides hold what they just loaded
    for key in (" ", "c", "c"):
        demo.key(KeyEvent("key_press_event", fig.canvas, key))
        assert demo.paused and not demo.view.marks
    plt.close(fig)


def test_miss_labels(replay, mini):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(19.2, 10.8), dpi=50)
    replay.Demo(fig, mini, 4096, (4096,))
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles.count("Total misses so far") == 2  # the big number is a total over layers
    assert not any("per layer" in title for title in titles)
    assert not [t for ax in fig.axes for t in ax.texts if "by layer" in t.get_text()]
    plt.close(fig)


def test_label_on_a_tall_left_bar_clears_the_total(replay):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.text import Text

    layers = 48
    equal = np.full((2, layers), 4096)
    pool = np.full((2, layers), 4016)
    pool[:, 0] = 4096 + 80 * (layers - 1)  # the first layer holds the most ...
    missed = np.full((2, layers), 1000)
    missed[:, 0] = 90_000  # ... and has by far the tallest miss bar
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    view = replay.View(fig, {"equal": (equal, missed), "pool": (pool, missed)}, 4096)
    view.draw(1)
    view.label(1, True)
    fig.canvas.draw()
    for ax, ax2, _, _, count in view.art.values():
        (label,) = [m for m in view.marks if isinstance(m, Text) and m.axes is ax2]
        assert "90,000 misses" in label.get_text()
        (title,) = [
            t for t in ax2.get_children() if isinstance(t, Text) and "Total" in t.get_text()
        ]
        for total in (title, count):  # the total's line stays above the layer label
            assert label.get_window_extent().y1 < total.get_window_extent().y0
        assert label.get_window_extent().y1 < ax.get_window_extent().y0  # and below the top chart
    plt.close(fig)
