"""The figures and the table: each builds from result documents alone, plots exactly the values
those documents give, and fails on missing input. The documents are small made-up counts,
written as valid result documents into a temporary directory.
"""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import make_trace
from matplotlib.colors import to_rgb

from kvmiss import figures, results
from kvmiss import figures as S
from kvmiss.figures import table
from kvmiss.replay import budgets, learned, policies

NAMES = (
    "fig_1a_classic",
    "fig_1b_learned",
    "fig_2_layer_budgets",
    "fig_2_miss_reduction",
    "fig_3_skipping",
    "fig_4_sticky",
)
TRACE = "0" * 64
SWEEP = (2048, 3072, 4096, 6144, 8192, 16384)
FOUR = (3072, 4096, 6144, 8192)
POLICIES_1A = ("lru", "random", "fifo", "lfu", "2q_11of16", "belady", "clock", "sieve", "arc")
LAYERS = 48
# The documents below use the names the replays write.
assert budgets.METHODS == ("equal", "fixed", "pool") and budgets.BUDGETS == FOUR
assert policies.BUDGETS == SWEEP and set(POLICIES_1A) <= set(policies.POLICIES)
V1A = "newest-extra"


def module(name):
    return importlib.import_module(f"kvmiss.figures.{name}")


def run(mod, results_dir: Path, out: Path) -> int:
    """The figure's command line: `kvmiss figures <name> --results DIR --out DIR`."""
    return figures.main(mod.__name__, ["--results", str(results_dir), "--out", str(out)])


def write(root: Path, block: str, request: str, rows: list[dict], unit: str = "tokens") -> None:
    doc = results.new(block, request, rows, unit=unit, trace_sha256=TRACE)
    results.write(results.path(root, block, request), doc)


def counts(method, budget, misses, requests=1_000_000, variant="default", **extra) -> dict:
    row = {"method": method, "budget": budget, "variant": variant}
    return row | {"requests": requests, "misses": misses, "cold": 0} | extra


def fewer(value, baseline) -> float:
    return 100 * (1 - value / baseline)


def learned_rows(budget, lru, k0, k1, moved, belady) -> list[dict]:
    """The rows the learned-eviction replay writes for one budget: `lru` and `belady` in the
    variants `default` and `split`, `linear` in `k<K>` and `k<K>+split`, each with
    `prefetched`, `transfers = misses + prefetched` and the trace's `compulsory` count.
    `moved` is what the one-page prefetch transfers. The split rows get other counts, so a
    figure that read them would show wrong values."""
    rows = []
    for tail, less in (("", 0), ("split", 7)):
        plain = tail or "default"
        plus = f"+{tail}" if tail else ""
        for method, variant, misses, transfers in (
            ("lru", plain, lru, lru),
            ("belady", plain, belady, belady),
            ("linear", f"k0{plus}", k0, k0),
            ("linear", f"k1{plus}", k1, moved),
        ):
            m, t = misses - less, transfers - less
            row = counts(method, budget, m, variant=variant, prefetched=t - m, transfers=t)
            row |= {"compulsory": 10, "cold": 10 if t == m else 5}
            rows.append(row)
    return rows


# ---- synthetic documents and the values each figure must plot from them ------------------------


def synthetic(root: Path) -> dict:
    expected = {}
    books = ("book-a", "book-b")

    # 1a: two books; the pooled reduction is over summed misses.
    misses = {
        p: {b: [(400 + i * (1 + 3 * j)) * (2_000_000 // b) for j in range(2)] for b in SWEEP}
        for i, p in enumerate(POLICIES_1A)
    }
    for p, scale in (("belady", 0.62), ("fifo", 1.4), ("lfu", 1.2), ("random", 1.1)):
        misses[p] = {
            b: [int((scale + 0.1 * j) * m) for j, m in enumerate(misses["lru"][b])] for b in SWEEP
        }
    for j, book in enumerate(books):
        rows = [counts(p, b, misses[p][b][j], variant=V1A) for p in POLICIES_1A for b in SWEEP]
        write(root, "1a", book, rows, unit="pages")
    expected["fig_1a_classic"] = {
        p: [fewer(sum(misses[p][b]), sum(misses["lru"][b])) for b in SWEEP] for p in POLICIES_1A[1:]
    }

    # 1b
    learned = {4096: (5000, 4400, 4100, 5300, 3200), 8192: (2000, 1700, 1500, 2300, 1300)}
    for j, book in enumerate(books):
        rows = []
        for b, (lru, k0, k1, moved, belady) in learned.items():
            rows += learned_rows(b, lru + j, k0, k1, moved, belady)
        write(root, "1b", book, rows)
    base = {b: 2 * v[0] + 1 for b, v in learned.items()}
    expected["fig_1b_learned"] = {
        "learned": [fewer(2 * learned[b][1], base[b]) for b in learned],
        "prefetch": [fewer(2 * learned[b][2], base[b]) for b in learned],
        "extra_fetches": [-fewer(2 * learned[b][3], base[b]) for b in learned],
        "belady": [fewer(2 * learned[b][4], base[b]) for b in learned],
    }

    # 2 and 2-newdomain
    split = [2096 + 4000 * (layer % 2) for layer in range(LAYERS)]
    occupancy = [[3000.0 + 20 * layer + 100 * j for layer in range(LAYERS)] for j in range(2)]
    rates = {b: (60_000_000 // b, 52_000_000 // b, 50_000_000 // b) for b in FOUR}
    for block, shift in (("2", 0), ("2-newdomain", 300)):
        for j, book in enumerate(books):
            rows = []
            for b, (equal, fit, pool) in rates.items():
                # As the replay writes them: a split and a mean occupancy at every budget.
                scale = b / 4096
                rows += [
                    counts("equal", b, equal + j, layer_budgets=[b] * LAYERS),
                    counts("fixed", b, fit - shift, layer_budgets=[int(v * scale) for v in split]),
                    counts(
                        "pool", b, pool - 2 * shift, occupancy=[v * scale for v in occupancy[j]]
                    ),
                ]
            write(root, block, book, rows, unit="pages")
    expected["fig_2_layer_budgets"] = {
        "fixed": split,
        "pool": [3050.0 + 20 * layer for layer in range(LAYERS)],
    }
    expected["fig_2_miss_reduction"] = {
        block: {
            "fixed": [fewer(2 * (rates[b][1] - shift), 2 * rates[b][0] + 1) for b in FOUR],
            "pool": [fewer(2 * (rates[b][2] - 2 * shift), 2 * rates[b][0] + 1) for b in FOUR],
        }
        for block, shift in (("2", 0), ("2-newdomain", 300))
    }

    # 3 and 3-model
    fetched = {b: (30_000_000 // b, 18_000_000 // b, 21_000_000 // b) for b in FOUR}
    nll = {"lru": (300.0, 140.0), "score_1of2": (310.24, 146.144), "random_1of2": (320.48, 150.24)}
    for j, book in enumerate(books):
        rows, model = [], []
        for b, (lru, skip, random) in fetched.items():
            for method, f in (("lru", lru), ("score_1of2", skip + j), ("random_1of2", random)):
                row = counts(method, b, lru, variant=V1A, omitted=lru - f, fetched=f)
                rows.append(row)
                if b == 4096:
                    model.append(row | {"nll_sum": nll[method][j], "steps": 1024 >> j})
        write(root, "3", book, rows)
        write(root, "3-model", book, model)
    saved = {
        "score": [fewer(2 * fetched[b][1] + 1, 2 * fetched[b][0]) for b in FOUR],
        "random": [fewer(2 * fetched[b][2], 2 * fetched[b][0]) for b in FOUR],
    }
    expected["fig_3_skipping"] = {
        "trace": saved,
        "delta_nll": {"score": 0.011, "random": 0.02},
        "saved": {arm: values[1] for arm, values in saved.items()},
    }

    # 4: per method, each book's fetches (LRU: 1,000,000 and 800,000) and extra NLL per step,
    # invented; the books differ in length, so pooled and per-book averages differ too
    sticky = {
        "sticky_0.001": ((990_000, 800_000), (0.002, 0.004)),
        "score_1of4": ((800_000, 600_000), (0.006, 0.01)),
        "score_1of2": ((600_000, 500_000), (0.01, 0.014)),
        "sticky_0.05": ((800_000, 700_000), (0.004, 0.008)),
        "sticky_0.1": ((600_000, 600_000), (0.006, 0.004)),
        "sticky_0.2": ((400_000, 400_000), (0.012, 0.016)),
        "learned": ((900_000, 600_000), (0.0, 0.0)),
        "sticky_0.05+learned": ((700_000, 600_000), (0.002, 0.006)),
        "sticky_0.1+learned": ((500_000, 500_000), (0.004, 0.008)),
        "sticky_0.2+learned": ((300_000, 400_000), (0.01, 0.012)),
    }
    lru_fetched, steps, lru_nll = (1_000_000, 800_000), (1000, 500), (300.0, 200.0)
    for j, book in enumerate(books):
        rows = []
        for method, (f, dnll) in {"lru": (lru_fetched, (0, 0)), **sticky}.items():
            omitted = lru_fetched[j] - f[j] if method.startswith("score") else 0
            row = counts(method, 4096, f[j] + omitted, 2_000_000, V1A, omitted=omitted)
            extra = {"fetched": f[j], "nll_sum": lru_nll[j] + dnll[j] * steps[j]}
            extra |= {"steps": steps[j], "top1_agree": 400, "swapped_pages": 0}
            rows.append(row | extra)
        write(root, "4", book, rows)
    expected["fig_4_sticky"] = {
        method: (fewer(sum(f), sum(lru_fetched)), sum(dnll) / 2)
        for method, (f, dnll) in sticky.items()
    }
    return expected


# ---- what a drawn figure shows ------------------------------------------------------------------


def line(ax, label):
    (found,) = [ln for ln in ax.lines if ln.get_label() == label]
    return list(found.get_ydata())


def heights(ax):
    return [patch.get_height() for patch in ax.patches]


def widths(ax):
    return [patch.get_width() for patch in ax.patches]


def plotted(name: str, fig) -> dict:
    axes = fig.axes
    if name == "fig_1a_classic":
        return {p: line(axes[0], p) for p in POLICIES_1A[1:6]}
    if name == "fig_1b_learned":
        bars = heights(axes[0])
        return {
            "learned": bars[0::2],
            "prefetch": bars[1::2],
            "belady": [ln.get_ydata()[0] for ln in axes[0].lines],
        }
    if name == "fig_2_layer_budgets":
        return {"fixed": heights(axes[0]), "pool": line(axes[0], "Shared pool (mean occupancy)")}
    if name == "fig_2_miss_reduction":
        return {
            block: {"fixed": heights(ax)[0::2], "pool": heights(ax)[1::2]}
            for block, ax in zip(("2", "2-newdomain"), axes, strict=True)
        }
    if name == "fig_4_sticky":
        (ax,) = axes
        series = {ln.get_label(): ln for ln in ax.lines if not ln.get_label().startswith("_")}
        return {
            "control": ax.lines[0].get_ydata()[0],
            "series": {
                k: {"saved": list(ln.get_xdata()), "delta_nll": list(ln.get_ydata())}
                for k, ln in series.items()
            },
        }
    if len(axes) == 1:
        return {"trace": {arm: line(axes[0], arm) for arm in ("score", "random")}}
    top, nll, saved = axes
    return {
        "trace": {arm: line(top, arm) for arm in ("score", "random")},
        "delta_nll": [c.lines[0].get_xdata()[0] for c in nll.containers[:2]],
        "saved": widths(saved),
    }


def texts(fig) -> set[str]:
    return {t.get_text() for ax in fig.axes for t in ax.texts}


def check(name: str, data: dict, fig, want: dict) -> None:
    """The loaded values are the expected ones, and the marks on the axes are the loaded values."""
    near = lambda a, b: a == pytest.approx(b, abs=1e-9)  # noqa: E731
    got = plotted(name, fig)
    if name == "fig_1a_classic":
        assert set(data["fewer_pct"]) == set(want)
        for policy, values in want.items():
            assert near(data["fewer_pct"][policy], values), policy
        assert got == {p: data["fewer_pct"][p] for p in got}
        i = SWEEP.index(4096)
        assert figures.signed(data["fewer_pct"]["2q_11of16"][i], 1) in texts(fig)
        lo, hi = fig.axes[0].collections[0].get_paths()[0].get_extents().intervaly
        group = [v for p in ("clock", "sieve", "arc") for v in data["fewer_pct"][p]]
        assert (lo, hi) == pytest.approx((min(group), max(group)))
    elif name == "fig_1b_learned":
        for key, values in want.items():
            assert near(data[key], values), key
        assert got == {k: data[k] for k in got}
        assert {f"{figures.signed(v)} fetches" for v in data["extra_fetches"]} <= texts(fig)
    elif name == "fig_2_layer_budgets":
        assert data["fixed"] == want["fixed"] and near(data["pool"], want["pool"])
        assert got == {k: data[k] for k in got} and data["budget"] == 4096
    elif name == "fig_2_miss_reduction":
        for block, series in want.items():
            for key, values in series.items():
                assert near(data[block][key], values), (block, key)
        assert got == {block: data[block] for block in got}
    elif name == "fig_4_sticky":
        fig_4 = module(name)
        assert data["budget"] == 4096 and data["books"] == 2
        drawn = {fig_4.CONTROL, *(m for *_, methods in fig_4.SERIES.values() for m in methods)}
        assert drawn == set(want)  # every arm of block 4 (`skipping.BLOCK_4`)
        assert data["control"] == pytest.approx(want["sticky_0.001"][1], abs=1e-9)
        for key, (*_, methods) in fig_4.SERIES.items():
            assert near(data["series"][key]["saved"], [want[m][0] for m in methods]), key
            nll = [want[m][1] for m in methods]
            assert data["series"][key]["delta_nll"] == pytest.approx(nll, abs=1e-9), key
        assert got == {"control": data["control"], "series": data["series"]}
    else:
        for arm in ("score", "random"):
            assert near(data["trace"][arm], want["trace"][arm]), arm
            assert near(data["model"][arm]["saved"], want["saved"][arm]), arm
            assert data["model"][arm]["delta_nll"] == pytest.approx(
                want["delta_nll"][arm], abs=1e-6
            )
            lo, hi = data["model"][arm]["ci"]
            assert lo <= data["model"][arm]["delta_nll"] <= hi
        assert got["trace"] == data["trace"]
        assert got["delta_nll"] == [data["model"][arm]["delta_nll"] for arm in ("score", "random")]
        assert got["saved"] == [data["model"][arm]["saved"] for arm in ("score", "random")]


def build(root: Path, out: Path, want: dict) -> None:
    for name in NAMES:
        mod = module(name)
        data = mod.load(root)
        check(name, data, mod.draw(data), want[name])
        assert run(mod, root, out) == 0
        for suffix, magic in ((".pdf", b"%PDF"), (".png", b"\x89PNG")):
            written = (out / "figures" / name).with_suffix(suffix)
            assert written.stat().st_size > 10_000 and written.read_bytes()[:4] == magic
            written.unlink()


@pytest.fixture(scope="module")
def synthetic_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    return root, synthetic(root)


def test_every_figure_builds_and_plots_its_documents(synthetic_results, tmp_path):
    root, want = synthetic_results
    build(root, tmp_path, want)


def test_figures_are_saved_at_their_print_size(synthetic_results):
    root, _ = synthetic_results
    for name in NAMES:
        mod = module(name)
        fig = mod.draw(mod.load(root))
        assert tuple(fig.get_size_inches()) == pytest.approx(figures.SIZES[name])
        families = {t.get_fontfamily()[0] for ax in fig.axes for t in ax.texts}
        assert families <= {"Lato"}


def test_fonts_are_bundled_with_their_licence(monkeypatch, tmp_path):
    for name in figures.FONT_FILES:
        assert (figures.FONTS / name).stat().st_size > 100_000
    licence = (figures.FONTS / "OFL.txt").read_text()
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence and 'Reserved Font Name "Lato"' in licence
    monkeypatch.setattr(figures, "FONTS", tmp_path)
    with pytest.raises(FileNotFoundError):
        figures.fonts()


NEEDED = {  # figure -> some of the rows (block, method, budget, variant) it cannot do without
    "fig_1a_classic": [("1a", "lru", 4096, V1A), ("1a", "arc", 16384, V1A)],
    "fig_1b_learned": [("1b", "linear", 8192, "k1"), ("1b", "belady", 4096, "default")],
    "fig_2_layer_budgets": [("2", "fixed", 4096, "default"), ("2", "pool", 4096, "default")],
    "fig_2_miss_reduction": [
        ("2", "equal", 3072, "default"),
        ("2-newdomain", "pool", 8192, "default"),
    ],
    "fig_3_skipping": [("3", "random_1of2", 6144, V1A), ("3-model", "score_1of2", 4096, V1A)],
    "fig_4_sticky": [("4", "sticky_0.001", 4096, V1A), ("4", "sticky_0.1+learned", 4096, V1A)],
}
# figure -> blocks it draws without: the panel or half that reads them is left out
OPTIONAL = {"fig_2_miss_reduction": {"2", "2-newdomain"}, "fig_3_skipping": {"3-model"}}


def copy(src: Path, dst: Path) -> Path:
    for path in src.glob("*/*.json"):
        (dst / path.parent.name).mkdir(parents=True, exist_ok=True)
        (dst / path.parent.name / path.name).write_bytes(path.read_bytes())
    return dst


@pytest.mark.parametrize("name", NAMES)
def test_missing_input_is_an_error(name, synthetic_results, tmp_path, capsys):
    root, _ = synthetic_results
    mod = module(name)
    with pytest.raises(FileNotFoundError):
        mod.load(tmp_path / "empty")
    out = tmp_path / "out"
    assert run(mod, tmp_path / "empty", out) == 1
    assert "error:" in capsys.readouterr().err and not out.exists()
    for i, (block, *key) in enumerate(NEEDED[name]):
        # Without the block's folder, and without one row in one of its documents.
        partial = copy(root, tmp_path / f"no-block-{i}")
        for path in (partial / block).glob("*.json"):
            path.unlink()
        if block in OPTIONAL.get(name, ()):
            assert run(mod, partial, tmp_path / f"drawn-{i}") == 0
        else:
            with pytest.raises(FileNotFoundError):
                mod.load(partial)
        partial = copy(root, tmp_path / f"no-row-{i}")
        path = sorted((partial / block).glob("*.json"))[-1]
        doc = json.loads(path.read_text())
        rows = [r for r in doc["rows"] if [r["method"], r["budget"], r["variant"]] != key]
        assert len(rows) == len(doc["rows"]) - 1
        path.write_text(json.dumps(doc | {"rows": rows}))
        with pytest.raises(ValueError):
            mod.load(partial)
        assert run(mod, partial, out) == 1 and not out.exists()


def test_invalid_documents_are_errors(synthetic_results, tmp_path):
    root, _ = synthetic_results
    copy(root, tmp_path)
    mod = module("fig_1a_classic")
    path = tmp_path / "1a" / "book-a.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps(doc | {"schema": 0}))
    with pytest.raises(ValueError):
        mod.load(tmp_path)
    path.write_text("{")
    with pytest.raises(ValueError):
        mod.load(tmp_path)
    # The fixed split is one vector: documents that disagree are refused.
    path = tmp_path / "2" / "book-b.json"
    doc = json.loads(path.read_text())
    for row in doc["rows"]:
        if (row["method"], row["budget"]) == ("fixed", 4096):
            row["layer_budgets"] = row["layer_budgets"][::-1]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        module("fig_2_layer_budgets").load(tmp_path)


def test_an_axis_keeps_its_layout_only_while_every_value_fits(synthetic_results, tmp_path, capsys):
    root, _ = synthetic_results
    mod = module("fig_1a_classic")
    data = mod.load(root)
    (ax,) = mod.draw(data).axes
    top = max(mod.YLIM[1], max(data["fewer_pct"]["belady"]) + 9)
    assert ax.get_ylim() == (mod.YLIM[0], top) and list(ax.get_yticks()) == [-40, -20, 0, 20, 40]
    assert capsys.readouterr().err == ""
    data["fewer_pct"]["fifo"][0] = -80.0
    fig = mod.draw(data)
    S.save(fig, mod.NAME, tmp_path)
    lo, hi = fig.axes[0].get_ylim()
    assert lo < -80.0 < hi and line(fig.axes[0], "fifo")[0] == -80.0
    assert "warning: fig_1a_classic: y axis autoscaled" in capsys.readouterr().err


def test_a_document_in_the_wrong_place_is_an_error(synthetic_results, tmp_path):
    root, _ = synthetic_results
    mod = module("fig_2_miss_reduction")
    stray = (root / "2-newdomain" / "book-a.json").read_bytes()
    for name in ("book-c.json", "book-a-copy.json"):
        # Another block's document, and a second file holding an existing request.
        broken = copy(root, tmp_path / name)
        source = stray if name == "book-c.json" else (root / "2" / "book-a.json").read_bytes()
        (broken / "2" / name).write_bytes(source)
        with pytest.raises(ValueError):
            mod.load(broken)


def test_what_a_figure_shows_follows_the_documents(tmp_path):
    """Budgets are read from the rows, not fixed in the code."""
    rows = [r for b in (3072, 6144, 16384) for r in learned_rows(b, 5000, 4400, 4100, 5300, 3200)]
    write(tmp_path, "1b", "book", rows)
    mod = module("fig_1b_learned")
    data = mod.load(tmp_path)
    assert data["budgets"] == [3072, 6144, 16384] and len(data["learned"]) == 3
    labels = [t.get_text() for t in mod.draw(data).axes[0].get_xticklabels()]
    assert labels == ["3,072", "6,144", "16,384"]


def test_books_with_different_budgets_are_an_error(synthetic_results, tmp_path):
    root, _ = synthetic_results
    broken = copy(root, tmp_path)
    path = broken / "1a" / "book-b.json"
    doc = json.loads(path.read_text())
    doc["rows"] = [r for r in doc["rows"] if r["budget"] != 16384]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        module("fig_1a_classic").load(broken)


def test_1b_rows_are_named_as_the_learned_replay_names_them():
    mod = module("fig_1b_learned")
    assert {m for m, _ in (mod.BASELINE, mod.LEARNED, mod.PREFETCH, mod.BELADY)} == set(
        learned.METHODS
    )
    assert {mod.LEARNED[1], mod.PREFETCH[1]} <= {f"k{k}" for k in learned.PAGES}


def test_1b_builds_from_documents_the_learned_replay_writes(tmp_path):
    """Two held-out books replayed by `learned.run` on synthetic traces: the figure plots the
    pooled reductions of the rows it wrote."""
    books, out, fit_file = tmp_path / "traces", tmp_path / "out", tmp_path / "linear.json"
    held_out = ("pg19-test-00", "pg19-test-01")
    for seed, name in enumerate(("pg19-dev-00", "pg19-dev-01", "pg19-dev-02", *held_out)):
        make_trace(seed, 200, 2, 40, books / name)
    learned.write_fit(fit_file, learned.fit(books, split=False))
    sizes = (128, 160)  # tokens; one step of these traces requests at most 127
    docs = [
        results.read(learned.run(r, out, traces_dir=books, fit_file=fit_file, budgets=sizes))
        for r in held_out
    ]

    def summed(field, key, budget):
        return sum(
            r[field]
            for doc in docs
            for r in doc["rows"]
            if (r["method"], r["variant"], r["budget"]) == (*key, budget)
        )

    mod = module("fig_1b_learned")
    lru = [summed("misses", mod.BASELINE, b) for b in sizes]
    want = {
        "learned": [
            fewer(summed("misses", mod.LEARNED, b), m) for b, m in zip(sizes, lru, strict=True)
        ],
        "prefetch": [
            fewer(summed("misses", mod.PREFETCH, b), m) for b, m in zip(sizes, lru, strict=True)
        ],
        "belady": [
            fewer(summed("misses", mod.BELADY, b), m) for b, m in zip(sizes, lru, strict=True)
        ],
        "extra_fetches": [
            -fewer(summed("transfers", mod.PREFETCH, b), m) for b, m in zip(sizes, lru, strict=True)
        ],
    }
    data = mod.load(out / "replay")
    assert data["budgets"] == list(sizes)
    fig = mod.draw(data)
    check("fig_1b_learned", data, fig, want)
    assert run(mod, out / "replay", tmp_path) == 0
    assert (tmp_path / "figures" / "fig_1b_learned.pdf").stat().st_size > 10_000


def anchored(ax) -> tuple[list[str], int]:
    """The bold x tick labels of an axis and the number of bands behind it."""
    bold = [t.get_text().strip() for t in ax.get_xticklabels() if t.get_fontweight() == S.BOLD]
    return bold, sum(p.get_facecolor()[:3] == to_rgb(S.BAND) for p in ax.patches)


@pytest.mark.parametrize("sweep", [(2048, 3072, 6144), (3072, 8192), (1024, 4096)])
def test_1a_marks_and_annotates_only_budgets_the_documents_have(sweep, tmp_path):
    for j, book in enumerate(("book-a", "book-b")):
        rows = [
            counts(p, b, (1000 + 40 * i + j) * (2_000_000 // b) // 1000, variant=V1A)
            for i, p in enumerate(POLICIES_1A)
            for b in sweep
        ]
        for row in rows:
            if row["method"] == "belady":
                row["misses"] = row["misses"] * 3 // 5
        write(tmp_path, "1a", book, rows, unit="pages")
    mod = module("fig_1a_classic")
    data = mod.load(tmp_path)
    assert data["budgets"] == list(sweep)
    ax = mod.draw(data).axes[0]
    here = S.ANCHOR in sweep
    assert anchored(ax) == ((["4,096"], 1) if here else ([], 0))
    # The four values at the headline budget are annotated only when it was measured.
    values = [t for t in ax.texts if t.get_text().endswith("%") and "LRU" not in t.get_text()]
    assert len(values) == (4 if here else 0)
    assert {"Bélády", "2Q", "LFU", "FIFO", "Random"} <= {t.get_text() for t in ax.texts}


def test_the_layer_budget_shown_is_one_the_documents_have(synthetic_results, tmp_path):
    root, _ = synthetic_results
    mod = module("fig_2_layer_budgets")
    assert mod.load(root)["budget"] == S.ANCHOR
    data = mod.load(root, budget=6144)
    fixed = results.read(root / "2" / "book-a.json")["rows"]
    (row,) = (r for r in fixed if (r["method"], r["budget"]) == (budgets.METHODS[1], 6144))
    assert data["fixed"] == row["layer_budgets"]
    ax = mod.draw(data).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels() if t.get_fontweight() == S.BOLD] == ["6,144"]
    with pytest.raises(ValueError, match="no rows at 5000"):
        mod.load(root, budget=5000)

    # Without the headline budget among the rows, the default is refused rather than drawn.
    other = copy(root, tmp_path / "other")
    for path in other.glob("2*/*.json"):
        doc = json.loads(path.read_text())
        doc["rows"] = [r for r in doc["rows"] if r["budget"] != S.ANCHOR]
        path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        mod.load(other)
    misses = module("fig_2_miss_reduction")
    for ax in misses.draw(misses.load(other)).axes:
        assert anchored(ax) == ([], 0)

    # Documents whose budget grids differ are refused, even at a budget every one of them has.
    uneven = copy(root, tmp_path / "uneven")
    path = sorted((uneven / "2").glob("*.json"))[-1]
    doc = json.loads(path.read_text())
    doc["rows"] = [r for r in doc["rows"] if r["budget"] != 6144]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no common budgets"):
        mod.load(uneven)


def test_the_layer_budgets_figure_draws_every_budget(synthetic_results):
    root, _ = synthetic_results
    mod = module("fig_2_layer_budgets")
    for budget in FOUR:
        data = mod.load(root, budget=budget)
        ax = mod.draw(data).axes[0]
        ticks = [int(t) for t in ax.get_yticks()]
        # Every bar and dot is inside the axis, whose ticks include the budget.
        assert max(data["fixed"] + data["pool"]) <= ticks[-1] < ax.get_ylim()[1]
        assert budget in ticks and ticks[0] == 0 and len(ticks) <= 5
        assert max(heights(ax)) == max(data["fixed"])


def test_a_figure_draws_the_part_whose_blocks_have_documents(synthetic_results, tmp_path):
    root, want = synthetic_results
    trace_only = copy(root, tmp_path / "trace-only")
    for path in (trace_only / "3-model").glob("*.json"):
        path.unlink()
    mod = module("fig_3_skipping")
    data = mod.load(trace_only)
    assert "model" not in data
    fig = mod.draw(data)
    assert len(fig.axes) == 1 and plotted("fig_3_skipping", fig)["trace"] == data["trace"]
    for arm, values in want["fig_3_skipping"]["trace"].items():
        assert data["trace"][arm] == pytest.approx(values, abs=1e-9), arm
    assert tuple(fig.get_size_inches()) == pytest.approx(figures.SIZES[mod.NAME])

    held_out = copy(root, tmp_path / "held-out")
    for path in (held_out / "2-newdomain").glob("*.json"):
        path.unlink()
    mod = module("fig_2_miss_reduction")
    data = mod.load(held_out)
    assert "2-newdomain" not in data
    (ax,) = mod.draw(data).axes
    assert ax.get_title() == "Held-out books"
    assert heights(ax)[0::2] == data["2"]["fixed"]
    assert data["2"]["fixed"] == pytest.approx(want["fig_2_miss_reduction"]["2"]["fixed"], abs=1e-9)


# ---- aggregations over a block's documents ------------------------------------------------------


def _books():
    """Two 1a books and twenty 3-model books, as the replays write them."""
    key = {"budget": 4096, "variant": "default"}
    books = []
    for book, (lru, fifo) in {"book-a": (10, 14), "book-b": (40, 46)}.items():
        rows = [
            key | {"method": "lru", "requests": 1000, "misses": lru, "cold": 5},
            key | {"method": "fifo", "requests": 1000, "misses": fifo, "cold": 5},
        ]
        rows += [r | {"variant": "other", "misses": 2 * r["misses"]} for r in rows]
        books.append(results.new("1a", book, rows, unit="pages", trace_sha256=TRACE))
    rng = np.random.default_rng(3)
    model = []
    for i in range(20):
        counts = key | {"requests": 100, "misses": 10, "cold": 1, "omitted": 0, "fetched": 10}
        counts |= {"steps": 1024 if i else 512}  # books weigh the same whatever their length
        base = float(rng.uniform(2000, 2200))
        rows = [
            counts | {"method": "lru", "nll_sum": base},
            counts
            | {"method": "skip", "nll_sum": base + float(rng.normal(10.24, 12))}
            | {"omitted": 4, "fetched": 6},
        ]
        model.append(
            results.new("3-model", f"book-{i:02d}", rows, unit="tokens", trace_sha256=TRACE)
        )
    return books, model


def test_rates_and_reductions_pool_over_books():
    books, model = _books()
    lru, fifo = ("lru", "default"), ("fifo", "default")
    # A pooled ratio: (60 / 2000) against (50 / 2000), not the mean of the per-book changes.
    assert S.rate(books, "misses", lru, 4096) == pytest.approx(0.025)
    assert S.fewer_pct(books, "misses", fifo, lru, 4096) == pytest.approx(-20.0)
    # Another variant for the method only, and another counted field.
    assert S.fewer_pct(books, "misses", ("fifo", "other"), lru, 4096) == pytest.approx(-140.0)
    skip = ("skip", "default")
    assert S.fewer_pct(model, "fetched", skip, lru, 4096) == pytest.approx(40.0)
    with pytest.raises(ValueError, match="no row"):
        S.fewer_pct(books, "misses", fifo, lru, 8192)


def test_delta_nll_and_its_book_bootstrap_interval():
    _, model = _books()
    args = (("skip", "default"), ("lru", "default"), 4096)
    point = S.delta_nll(model, *args)
    per_book = [
        (d["rows"][1]["nll_sum"] - d["rows"][0]["nll_sum"]) / d["rows"][0]["steps"] for d in model
    ]
    assert point == pytest.approx(np.mean(per_book))
    # Seeded book bootstrap: the same two numbers on every machine.
    lo, hi = S.delta_nll_ci(model, *args)
    assert lo < point < hi and (lo, hi) == S.delta_nll_ci(model, *args)
    uneven = [d | {"rows": [d["rows"][0], d["rows"][1] | {"steps": 7}]} for d in model]
    with pytest.raises(ValueError, match="different numbers of steps"):
        S.delta_nll(uneven, *args)


# ---- the table ---------------------------------------------------------------------------------


def test_the_table_is_computed_from_the_documents(synthetic_results, tmp_path, capsys):
    root, _ = synthetic_results
    docs = {block: S.documents(root, block) for block in table.BLOCKS if S.files(root, block)}
    assert set(docs) == {"1a", "1b", "2", "3", "3-model"}
    assert table.main(["--results", str(root), "--out", str(tmp_path)]) == 0
    text = (tmp_path / "table.md").read_text()
    assert capsys.readouterr().out == text
    cells = [line.split(" | ")[-1].rstrip(" |") for line in text.splitlines()[2:10]]

    def reduction(block, method, baseline, field="misses"):
        return S.fewer_pct(docs[block], field, method, baseline, 4096)

    twoq = reduction("1a", ("2q_11of16", V1A), ("lru", V1A))
    learned_k0 = reduction("1b", ("linear", "k0"), ("lru", "default"))
    fixed = reduction("2", ("fixed", "default"), ("equal", "default"))
    skip = {
        block: reduction(block, ("score_1of2", V1A), ("lru", V1A), "fetched")
        for block in ("3", "3-model")
    }
    assert cells[0] == f"{twoq:.1f}%".replace("-", "−")
    assert cells[1] == f"{learned_k0:.0f}%" and cells[3] == f"{fixed:.1f}%"
    assert cells[2].startswith("(demand) ")
    assert cells[6] == f"(fetches, lossy) {skip['3']:.1f}% (full model: {skip['3-model']:.1f}%)"
    nll = S.delta_nll(docs["3-model"], ("score_1of2", V1A), ("lru", V1A), 4096)
    transfers = [
        sum(S.row(doc, method, 4096)["transfers"] for doc in docs["1b"])
        for method in (("linear", "k1"), ("lru", "default"))
    ]
    fetches = 100 * (transfers[0] / transfers[1] - 1)
    notes = text.splitlines()[-1]
    assert f"*{fetches:+.0f}% fetches".replace("-", "−") in notes
    assert f"Full model: ΔNLL {nll:+.4f}".replace("-", "−") in notes
    assert notes.endswith("§Offline; equal split, no prefetch.")
    tex = (tmp_path / "table.tex").read_text()
    assert r"3 & Skipping (Quest score)\textsuperscript{\ddag} & " in tex
    assert r"{\scriptsize(fetches, lossy)}" in tex and "4{,}096 tokens/layer" in tex


def test_table_rows_whose_blocks_did_not_run(synthetic_results, tmp_path):
    root, _ = synthetic_results
    partial = copy(root, tmp_path / "partial")
    for block in ("1b", "3-model"):
        for path in (partial / block).glob("*.json"):
            path.unlink()
    rows = {r["method"]: r for r in table.rows(partial)}
    assert rows["Learned eviction"]["value"] == table.NOT_RUN
    assert rows["Learned eviction + prefetch"] == {
        "label": "1b",
        "method": "Learned eviction + prefetch",
        "counted": "",
        "value": table.NOT_RUN,
    }
    skipping = rows["Skipping (Quest score)"]
    assert "full model" not in skipping["value"] and "footnote" not in skipping
    assert [r["mark"] for r in rows.values() if "mark" in r] == [0]  # Bélády's note alone
    with pytest.raises(FileNotFoundError):
        table.rows(tmp_path / "empty")
    assert table.main(["--results", str(tmp_path / "empty"), "--out", str(tmp_path)]) == 1
    # A block that ran without the row a cell needs is an error, not "not run".
    path = sorted((partial / "2").glob("*.json"))[-1]
    doc = json.loads(path.read_text())
    doc["rows"] = [r for r in doc["rows"] if (r["method"], r["budget"]) != ("pool", 4096)]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no row"):
        table.rows(partial)
