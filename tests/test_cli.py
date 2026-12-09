"""The command line: a light start-up, the flags every experiment shares, and exit codes."""

import importlib
import subprocess
import sys
from pathlib import Path

from conftest import MINI_ID

import kvmiss
from kvmiss import cli, results, skip_live, traces


def test_cli_start_up_is_light():
    code = (
        "import sys; from kvmiss import cli; cli.main(['--version']); cli.main(['--help']);"
        "heavy = ('numba', 'numpy', 'matplotlib', 'torch');"
        "print([m for m in heavy if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[0] == f"kvmiss {kvmiss.__version__}"
    assert out.stdout.splitlines()[-1] == "[]"


def test_shared_flags_and_exit_codes(tmp_path, capsys):
    args = cli.experiment_parser("kvmiss replay 2", ("2", "2-newdomain")).parse_args(
        ["--block", "2"]
    )
    assert (args.traces, args.out, args.force, args.jobs) == (
        Path("out/traces"),
        Path("out"),
        False,
        1,
    )
    assert args.request is None
    args = cli.experiment_parser("kvmiss collect").parse_args(["--request", "a", "b", "--force"])
    assert args.request == ["a", "b"] and args.force
    assert cli.exit_code(traces.load_streams, tmp_path / "absent") == 1  # missing input
    assert "error:" in capsys.readouterr().err
    row = dict(method="lru", budget=4096, variant="default", requests=8192, misses=577, cold=523)
    doc = results.new("1a", "pg19-dev-00-mini", [row], unit="pages", trace_sha256=MINI_ID)
    path = results.write(tmp_path / "x.json", doc)
    assert cli.exit_code(results.write, path, doc) == 1  # refuses to overwrite
    assert cli.exit_code(results.write, path, doc, force=True) == 0


def test_every_cli_target_exposes_main():
    targets = [m for m, _ in cli.COMMANDS.values() if m] + [
        *cli.REPLAY.values(),
        cli.FIGURES["table"],
    ]
    assert set(cli.REPLAY) | set(skip_live.BLOCKS) == set(results.BLOCKS)  # and skip-eval
    for target in targets:
        assert callable(importlib.import_module(target).main), target
    for name, target in cli.FIGURES.items():  # a figure is drawn by `figures.main`
        figure = importlib.import_module(target)
        assert name == "table" or callable(figure.load) and callable(figure.draw), target


def test_dispatch(monkeypatch):
    seen = []

    class Module:
        @staticmethod
        def main(argv):
            seen.append(argv)
            return 3

    def draw(module, argv):  # the figures share one entry point
        seen.append(module)
        return Module.main(argv)

    monkeypatch.setattr("kvmiss.figures.main", draw)
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: seen.append(name) or Module)
    assert cli.main(["replay", "2-newdomain", "--force"]) == 3
    assert seen == ["kvmiss.replay.budgets", ["--block", "2-newdomain", "--force"]]
    seen.clear()
    assert cli.main(["figures", "2-misses", "--out", "x"]) == 3
    assert seen == ["kvmiss.figures.fig_2_miss_reduction", ["--out", "x"]]
    seen.clear()
    assert cli.main(["figures"]) == 3 and seen[::2] == list(cli.FIGURES.values())
    assert cli.main(["replay", "9"]) == 2 and cli.main(["nonsense"]) == 2 and cli.main([]) == 2


def test_skip_eval_runs_a_blocks_own_books_by_default(monkeypatch):
    from kvmiss import prompts

    ran = []
    monkeypatch.setattr(skip_live.collect, "load_model", lambda model: None)
    monkeypatch.setattr(
        skip_live, "run", lambda request, *a, block, **kw: ran.append((request, block))
    )
    for block, split in (("4", "validation"), ("3-model", "test"), ("4-heldout", "test")):
        ran.clear()
        assert skip_live.main(["--block", block]) == 0
        books = prompts.requests(split=split, workload="pg19")
        assert ran == [(book, block) for book in books] and books
    ran.clear()
    assert skip_live.main(["--block", "4", "--request", "pg19-test-00"]) == 0  # as asked
    assert ran == [("pg19-test-00", "4")]
