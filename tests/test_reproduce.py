"""The driver behind `./reproduce.sh`: downloads, checksums, unpacking, resuming and how stage
outcomes become an exit code."""

import argparse
import functools
import http.server
import shutil
import tarfile
import threading
from pathlib import Path

import pytest
from conftest import FIXTURE

from kvmiss import cli, figures, reproduce, results, traces
from kvmiss.replay import budgets, learned, policies

FILES = ("SHA256SUMS", "done", "meta.json", "quest.npy", "tokens.npy")


@pytest.fixture
def release(tmp_path):
    """A one-archive release of two copies of the fixture trace, with its manifest."""
    src, served, manifests = tmp_path / "src", tmp_path / "served", tmp_path / "manifests"
    served.mkdir()
    manifests.mkdir()
    lines = []
    for request in ("pg19-test-00", "pg19-test-01"):
        (src / request).mkdir(parents=True)
        for name in FILES:
            shutil.copy(FIXTURE / name, src / request / name)
            lines.append(f"{results.file_sha256(src / request / name)}  {request}/{name}")
    archive = served / "traces-pg19-test.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        for request in sorted(p.name for p in src.iterdir()):
            for name in FILES:
                tar.add(src / request / name, f"{request}/{name}")
    (manifests / "requests.csv").write_text(
        "request_id,split\npg19-dev-00,validation\npg19-test-00,test\npg19-test-01,test\n"
        "lb2-code-00,multidomain\nlongbench-0,sanity\n"
    )
    (manifests / "traces-data-v0.sha256").write_text(
        "\n".join([f"{results.file_sha256(archive)}  {archive.name}", *lines]) + "\n"
    )
    scores = served / "scores-pg19-test-00.tar.xz"
    with tarfile.open(scores, "w:xz") as tar:
        for name in ("SHA256SUMS", "quest_scores.npy"):
            tar.add(FIXTURE / name, f"pg19-test-00/{name}")
    (manifests / "scores-data-v0.sha256").write_text(
        f"{results.file_sha256(scores)}  {scores.name}\n"
        f"{results.file_sha256(FIXTURE / 'SHA256SUMS')}  pg19-test-00/SHA256SUMS\n"
        f"{results.file_sha256(FIXTURE / 'quest_scores.npy')}  pg19-test-00/quest_scores.npy\n"
    )
    return served, manifests


def test_scores_and_page_ids_share_a_trace_directory(release, tmp_path):
    served, manifests = release
    out = tmp_path / "out"
    trace = out / "traces/pg19-test-00"
    assert reproduce.fetch("traces", manifests, str(served), out) is None
    assert reproduce.fetch("traces", manifests, str(served), out) == "reused"
    assert reproduce.fetch("scores", manifests, str(served), out) is None
    assert traces.load_streams(trace).layers == 2 and traces.load_scores(trace).size
    assert reproduce.fetch("scores", manifests, str(served), out) == "reused"
    (trace / "quest.npy").write_bytes(b"damaged")
    assert reproduce.fetch("traces", manifests, str(served), out) is None
    assert traces.load_streams(trace).layers == 2 and traces.load_scores(trace).size
    assert not (out / "traces/.unpack").exists()


def test_no_work_is_never_a_pass(release, tmp_path, capsys, monkeypatch):
    served, manifests = release
    (manifests / "requests.csv").write_text("request_id,split\npg19-test-00,test\n")
    opts = reproduce.argparse.Namespace(
        out=tmp_path / "out", tier="full", force=False, jobs=1, smoke=False
    )
    for work in (
        lambda: reproduce.replay("1a", [], opts),
        lambda: reproduce.collect([], opts),
        lambda: reproduce.requests_of(manifests, "2-newdomain"),
        lambda: reproduce.manifest_path(tmp_path, "traces"),
    ):
        with pytest.raises(reproduce.Failed):
            work()
    monkeypatch.setattr("kvmiss.prompts.main", lambda argv: 0)  # no network, no model
    monkeypatch.setattr("kvmiss.collect.main", lambda argv: 0)
    for tier in ("--full", "--gpu"):
        code = reproduce.main([tier, *argv(release, tmp_path / tier)])
        out = capsys.readouterr().out
        assert code == 1 and "passed" not in out and "FAILED" in out


def argv(release, out, *more):
    served, manifests = release
    return ["--manifests", str(manifests), "--out", str(out), "--traces-from", str(served), *more]


def test_manifest_gives_release_archives_and_members(release):
    name, archives, members = reproduce.read_manifest(release[1] / "traces-data-v0.sha256")
    assert name == "data-v0" and list(archives) == ["traces-pg19-test.tar.xz"]
    assert sorted(members) == ["pg19-test-00", "pg19-test-01"]
    assert sorted(members["pg19-test-00"]) == sorted(FILES)
    assert reproduce.requests_of(release[1], "1a") == ["pg19-test-00", "pg19-test-01"]
    assert reproduce.requests_of(release[1], "1b-dev") == ["pg19-dev-00"]
    assert reproduce.requests_of(release[1], "2-newdomain") == ["lb2-code-00"]
    assert (
        "longbench-0" not in reproduce.requests_of(release[1])
        and len(reproduce.requests_of(release[1])) == 4
    )


def test_fetch_over_http_and_a_corrupt_download_is_not_kept(release, tmp_path):
    served, manifests = release
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        out = tmp_path / "out"
        assert reproduce.fetch("traces", manifests, url, out) is None
        assert (out / "downloads/traces-pg19-test.tar.xz").is_file()
        assert reproduce.fetch("traces", manifests, url, out) == "reused"

        archive = served / "traces-pg19-test.tar.xz"
        archive.write_bytes(archive.read_bytes()[:-1] + b"\0")
        with pytest.raises(reproduce.Failed, match="SHA-256 differs"):
            reproduce.fetch("traces", manifests, url, tmp_path / "other")
        assert not list((tmp_path / "other/downloads").iterdir())
        archive.unlink()
        with pytest.raises(reproduce.Failed, match="could not download"):
            reproduce.fetch("traces", manifests, url, tmp_path / "third")
    finally:
        server.shutdown()


def test_an_archive_member_outside_the_manifest_is_refused(release, tmp_path):
    served, manifests = release
    bad = tmp_path / "bad.tar.xz"
    with tarfile.open(bad, "w:xz") as tar:
        tar.add(FIXTURE / "done", "../escape")
    _, _, members = reproduce.read_manifest(manifests / "traces-data-v0.sha256")
    with pytest.raises(reproduce.Failed, match="not in the manifest"):
        reproduce.unpack(bad, "0" * 64, members, tmp_path / "traces")
    assert not (tmp_path / "escape").exists()


def test_a_missing_manifest_fails(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert reproduce.main(["--manifests", str(empty), "--out", str(tmp_path / "o")]) == 1
    out = capsys.readouterr().out
    assert "FAILED   fetch traces" in out and "skipped  table" in out and "passed" not in out


def test_a_cached_replay_is_reused_only_for_the_current_trace_and_fit(release, tmp_path, capsys):
    out = tmp_path / "out"
    opts = reproduce.argparse.Namespace(out=out, tier="default", force=False, jobs=1, smoke=False)
    reproduce.fetch("traces", release[1], str(release[0]), out)
    assert reproduce.replay("1a", ["pg19-test-00"], opts) is None
    path = out / "subset/replay/1a/pg19-test-00.json"
    doc = results.read(path)
    assert {r["budget"] for r in doc["rows"]} == set(policies.BUDGETS)  # every budget
    assert reproduce.replay("1a", ["pg19-test-00"], opts) == "reused"

    stale = doc | {"trace_sha256": "0" * 64}
    stale["rows"] = [r | {"misses": r["misses"] - 16} for r in doc["rows"][:1]]
    results.write(path, stale, force=True)
    assert reproduce.replay("1a", ["pg19-test-00"], opts) is None
    assert results.read(path) == doc

    results.write(path, doc | {"fit_sha256": "1" * 64}, force=True)
    assert reproduce.replay("1a", ["pg19-test-00"], opts) is None
    # a fit under the run's own replay/*/fit/ is current
    fit = out / "subset/replay/1b/fit/linear.json"
    fit.parent.mkdir(parents=True)
    fit.write_text("{}")
    results.write(path, doc | {"fit_sha256": results.file_sha256(fit)}, force=True)
    assert reproduce.replay("1a", ["pg19-test-00"], opts) == "reused"
    fit.unlink()

    # a sidecar left by an earlier run goes with its document, and a wrong one is not reused
    sidecar = results.arrays_path(path)
    sidecar.write_bytes(b"old")
    results.write(path, doc | {"arrays_sha256": "2" * 64}, force=True)
    assert reproduce.replay("1a", ["pg19-test-00"], opts) is None
    assert not sidecar.exists() and results.read(path) == doc
    sidecar.write_bytes(b"old")
    opts.force = True
    assert reproduce.replay("1a", ["pg19-test-00"], opts) is None and not sidecar.exists()
    # a full-model document must hold the block's rows, and one with learned arms its fit
    trace, rows = out / "traces/pg19-test-00", {(r["method"], r["budget"]) for r in doc["rows"]}
    assert reproduce._current(path, trace, set(), rows)
    assert not reproduce._current(path, trace, set(), [*rows, ("sticky_0.1", 4096)])
    assert not reproduce._current(path, trace, set(), [*rows, ("lru", 4095)])  # another budget
    assert not reproduce._current(path, trace, set(), rows, fitted=True)
    # block 2 replays the split shipped with the package
    assert reproduce.split_path(opts) == budgets.SPLIT and budgets.SPLIT.is_file()
    assert len(budgets.read_split(budgets.SPLIT)) == len(budgets.BUDGETS)


def test_each_tier_passes_its_own_arguments(release, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reproduce, "call", calls.append)
    out = tmp_path / "out"
    reproduce.fetch("traces", release[1], str(release[0]), out)
    default = reproduce.argparse.Namespace(
        out=out, tier="default", force=False, jobs=2, smoke=False
    )
    full = reproduce.argparse.Namespace(**vars(default) | {"tier": "full"})
    reproduce.replay("2", ["pg19-test-00"], default)
    reproduce.replay("1a", ["pg19-test-00"], default)
    reproduce.replay("1b-dev", ["pg19-test-00"], full)
    two, one, dev = calls
    assert two[:2] == ["replay", "2"] and two[two.index("--budgets") + 1] == "4096"
    assert "--split" not in two and str(out / "subset") in two
    assert "--budgets" not in one
    assert dev[dev.index("--compare") + 1 : dev.index("--steptime")] == [
        "logit",
        "gbt",
        "gbt_dist",
        "mlp",
    ]
    assert dev[dev.index("--steptime") + 1 :][:2] == ["score", "linear"]
    assert str(out) in dev and str(out / "subset") not in dev


def _documents(root: Path) -> None:
    """Block 2 documents of two books with two layers: what figure 2-budgets and the held-out
    panel of 2-misses read."""
    for j, book in enumerate(("book-a", "book-b")):
        rows = [
            {"method": method, "budget": 4096, "variant": "default", "requests": 10_000}
            | {"misses": misses + j, "cold": 0}
            | layers
            for method, misses, layers in (
                ("equal", 400, {"layer_budgets": [4096, 4096]}),
                ("fixed", 360, {"layer_budgets": [3072, 5120]}),
                ("pool", 350, {"occupancy": [3500.0, 4600.0]}),
            )
        ]
        doc = results.new("2", book, rows, unit="pages", trace_sha256="0" * 64)
        results.write(results.path(root, "2", book), doc)


def test_a_figure_whose_blocks_did_not_run_is_not_run_and_the_others_are_drawn(tmp_path):
    out = tmp_path / "out"
    _documents(out / "replay")
    opts = argparse.Namespace(out=out, tier="full", smoke=False)
    with pytest.raises(reproduce.NotRun, match="by this tier .*1a"):
        reproduce.draw("1a", opts)
    assert not (out / "figures").exists()
    reproduce.draw("2-misses", opts)  # the held-out panel alone
    reproduce.draw("2-budgets", opts)
    for name in ("fig_2_miss_reduction", "fig_2_layer_budgets"):
        assert (out / "figures" / f"{name}.pdf").stat().st_size > 0
    reproduce.draw("table", opts)
    table = (out / "table.md").read_text()
    assert "| 2 | Fixed split | 10.0% |" in table and "| 1a | 2Q | not run |" in table
    assert "| 3 | Skipping (Quest score) | not run |" in table
    # Called directly, a figure still refuses the empty block.
    direct = ["--results", str(out / "replay"), "--out", str(tmp_path / "direct")]
    assert figures.main(cli.FIGURES["1a"], direct) == 1
    assert not (tmp_path / "direct").exists()


def test_stage_outcomes_become_the_summary_and_the_exit_code(tmp_path, capsys, monkeypatch):
    def fail():
        raise reproduce.Failed("boom")

    def absent():
        raise reproduce.NotRun("by this tier (no documents of 1b)")

    plan = [
        reproduce.Stage("replay 1a", "", lambda: None),
        reproduce.Stage("replay 2", "", lambda: "reused"),
        reproduce.Stage("figure 1b", "", absent),
        reproduce.Stage("table", "", lambda: None),
    ]
    monkeypatch.setattr(reproduce, "stages", lambda opts: plan)
    out = ["--out", str(tmp_path / "out")]
    assert reproduce.main(out) == 0
    printed = capsys.readouterr().out
    assert "[figure 1b] not run" in printed and "not run  figure 1b" in printed
    assert "3 stages passed, 1 not run by this tier" in printed
    plan.insert(2, reproduce.Stage("figure 1a", "", fail))
    assert reproduce.main(out) == 1
    printed = capsys.readouterr().out
    assert "FAILED   figure 1a" in printed and "skipped  table" in printed
    assert "passed" not in printed


def test_figure_stages_read_and_write_the_tier_root(tmp_path, monkeypatch):
    seen = []

    def figure(module, argv):
        seen.append((module, argv))
        return 0

    monkeypatch.setattr("kvmiss.figures.main", figure)
    monkeypatch.setattr("kvmiss.figures.table.main", lambda argv: seen.append(argv) or 0)
    out = tmp_path / "out"
    for block in ("1a", "2", "3"):
        (out / "subset/replay" / block).mkdir(parents=True)
        (out / "subset/replay" / block / "request.json").write_text("{}")
    opts = argparse.Namespace(
        out=out, tier="default", smoke=False, manifests=tmp_path, traces_from=""
    )
    plan = {s.name: s.run for s in reproduce.stages(opts)}
    assert plan["figure 1a"]() is None and plan["table"]() is None
    module, argv = seen[0]
    assert module == cli.FIGURES["1a"]
    assert argv == ["--results", str(out / "subset/replay"), "--out", str(out / "subset")]
    assert seen[1] == argv
    with pytest.raises(reproduce.NotRun):
        plan["figure 1b"]()
    monkeypatch.setattr("kvmiss.figures.main", lambda m, argv: 1)
    with pytest.raises(reproduce.Failed):
        plan["figure 3"]()


def test_dry_run_lists_each_tier_and_runs_nothing(tmp_path, capsys):
    for flags, first in (
        ([], "fetch traces"),
        (["--full"], "fetch traces"),
        (["--gpu"], "prompts"),
    ):
        assert reproduce.main([*flags, "--dry-run", "--out", str(tmp_path / "out")]) == 0
        listed = capsys.readouterr().out
        assert listed.splitlines()[1].split("  ")[1].strip() == first
        assert "figure 3" in listed and "table" in listed and "fit 2" not in listed
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        reproduce.main(["--smoke"])
    with pytest.raises(SystemExit):
        reproduce.main(["--offline"])


def test_the_smoke_run_is_self_consistent(tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    assert reproduce.main(["--gpu", "--smoke", "--dry-run", "--out", str(out)]) == 0
    names = [line.split("  ")[1].strip() for line in capsys.readouterr().out.splitlines()[1:]]
    assert names == [
        "prompts", "collect", "replay 1a", "fit 2", "replay 2", "fit 1b", "skip-eval",
        "skip-eval 4", "skip-eval 4-heldout",
    ]  # fmt: skip

    calls = {}

    def record(name, code=0):
        def main(argv):
            calls[name] = argv
            return code

        return main

    for name in ("prompts", "collect", "skip_live"):
        monkeypatch.setattr(f"kvmiss.{name}.main", record(name, 1 if name == "collect" else 0))
    assert reproduce.main(["--gpu", "--smoke", "--out", str(out)]) == 1
    argv = calls["collect"]
    assert argv[argv.index("--model") + 1] == reproduce.SMOKE_MODEL
    assert str(out / "smoke" / "traces") in argv
    assert argv[argv.index("--request") + 1 :][:3] == [
        reproduce.SMOKE_REQUEST,
        *reproduce.SMOKE_DEV,
    ]

    # with a trace of two layers in place, the split is fitted for it and block 2 replays
    opts = reproduce.argparse.Namespace(
        out=out / "smoke",
        tier="gpu",
        force=False,
        jobs=1,
        smoke=True,
        manifests=tmp_path,
    )
    shutil.copytree(FIXTURE, out / "smoke/traces/pg19-test-00")
    plan = {s.name: s.run for s in reproduce.stages(opts)}
    assert plan["fit 2"]() is None and reproduce.split_path(opts).is_file()
    assert plan["replay 2"]() is None
    assert (
        len(results.read(out / "smoke/replay/2/pg19-test-00.json")["rows"][0]["layer_budgets"]) == 2
    )
    assert plan["skip-eval"]() is None
    argv = calls["skip_live"]
    assert argv[argv.index("--model") + 1] == reproduce.SMOKE_MODEL
    assert argv[argv.index("--block") + 1] == "3-model"
    # block 4 runs on the dev request
    dev = reproduce.SMOKE_DEV[0]
    with pytest.raises(reproduce.Failed, match=dev):
        plan["skip-eval 4"]()
    shutil.copytree(FIXTURE, out / "smoke/traces" / dev)
    assert plan["skip-eval 4"]() is None
    argv = calls["skip_live"]
    assert argv[argv.index("--block") + 1] == "4"
    assert argv[argv.index("--request") + 1] == dev
    # and its frozen arms on the held-out one
    assert plan["skip-eval 4-heldout"]() is None
    argv = calls["skip_live"]
    assert argv[argv.index("--block") + 1] == "4-heldout"
    assert argv[argv.index("--request") + 1] == reproduce.SMOKE_REQUEST
    monkeypatch.setattr("kvmiss.replay.learned.main", record("learned"))
    assert plan["fit 1b"]() is None
    assert calls["learned"][:3] == ["--block", "1b-dev", "--request"] and dev in calls["learned"]
    assert calls["learned"][calls["learned"].index("--jobs") + 1] == "1"
    # a valid fit on both dev traces as they are now, with the weights fitted without each, is
    # reused and redone when forced; a fit on one of them, or a malformed file, is redone
    books = reproduce.SMOKE_DEV
    shutil.copytree(FIXTURE, out / "smoke/traces" / books[1])
    ids = {
        b: (traces.trace_id(d), traces.scores_id(d))
        for b in books
        for d in [out / "smoke/traces" / b]
    }
    weights = [[0.0] * (len(learned.FEATURES) + 1)] * 2
    made = {"schema": learned.FIT_SCHEMA, "model": "linear", "features": list(learned.FEATURES)}
    made |= {"dev": list(books), "layers": 2, "weights": dict.fromkeys(["all", *books], weights)}
    made |= {
        "traces": {b: t for b, (t, _) in ids.items()},
        "scores": {b: s for b, (_, s) in ids.items()},
    }
    fit = learned.fit_path(out / "smoke")
    learned.write_fit(fit, made, force=True)
    assert plan["fit 1b"]() == "reused"
    one = made | {"dev": books[:1], "weights": {"all": weights}}
    one |= {"traces": {books[0]: ids[books[0]][0]}, "scores": {books[0]: ids[books[0]][1]}}
    for wrong in (one, {"traces": None}):
        results.write_json(fit, wrong, force=True)
        assert plan["fit 1b"]() is None and not fit.exists()
    learned.write_fit(fit, made)
    opts.force = True
    assert plan["fit 1b"]() is None and not fit.exists()
