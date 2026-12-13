"""The driver behind `./reproduce.sh`: one list of stages per tier, run in order.

    (default)   fetch, replays, figures, table   page-id traces by checksum; blocks 1a, 2 and 3
                                                 on two held-out books, under `out/subset/`
    --full      the same on every request, plus Quest scores and blocks 1b-dev (with the model
                comparison and the step-time grids), 1b and 2-newdomain
    --gpu       prompts, collection and the full-model arms (blocks 3-model, 4 and 4-heldout)
                instead of the download
    --gpu --smoke   that code path alone, on one held-out and two dev requests with a small
                model, under `out/smoke/`: blocks 1a and 2 (with a split fitted on the held-out
                trace), a learned-eviction fit on the dev traces and the model arms; no figures

A stage ends as `ok`, `reused` (its outputs were already there and belong to the current
inputs), `not run` (a figure, or the table, whose blocks the tier does not replay) or `FAILED`.
The run stops at the first failure and exits 1; rerunning continues from what is already on
disk. Figures and the table are drawn from the run's own documents (`<root>/replay/`) into
`<root>/figures/` and `<root>/table.md`, where the root is `out/subset/` for the default tier
and `out/` otherwise.

Other modules are run only through the `kvmiss` command line (`cli.main`).

The trace archives are Release assets of `REPOSITORY`; `manifests/traces-<release>.sha256` names
the release and holds the SHA-256 of every archive and of every file in it. A directory or base
URL given with `--traces-from` (or `KVMISS_TRACES_FROM`) replaces the Release.
"""

import argparse
import hashlib
import http.client
import importlib
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kvmiss import cli, figures, results, traces

REPOSITORY = "sparse-kv/kv-cache-misses"  # where the Release assets are published
SUBSET = ("pg19-test-00", "pg19-test-01")  # the default tier's requests
SUBSET_BLOCKS = ("1a", "2", "3")
SUBSET_ARGS = {"2": ["--budgets", "4096"]}
FULL_ARGS = {
    "1b-dev": ["--compare", "logit", "gbt", "gbt_dist", "mlp", "--steptime", "score", "linear"]
}
SPLITS = {"1b-dev": "validation", "2-newdomain": "multidomain", "4": "validation"}  # else "test"
FULL_BLOCKS = ("1a", "1b-dev", "1b", "2", "2-newdomain", "3")
SMOKE_REQUEST = "pg19-test-00"
SMOKE_DEV = ("pg19-dev-00", "pg19-dev-01")  # block 4 runs on the first, ranked by the second
SMOKE_MODEL = "qwen3-0.6b"  # a key of `collect.REGISTRY`
SMOKE_BLOCKS = ("1a", "2")  # block 3's frozen rule belongs to the full model
FIGURES = tuple(name for name in cli.FIGURES if name != "table")
CHUNK = 1 << 20


class Failed(Exception):
    """A stage could not do its work; the message says what to do about it."""


class NotRun(Exception):
    """A figure or the table whose blocks this tier did not replay."""


@dataclass
class Stage:
    name: str
    what: str
    run: Callable[[], str | None]  # returns "reused" or None


# ---------------------------------------------------------------- manifests and downloads


def manifest_path(manifests: Path, kind: str) -> Path:
    """The newest `<kind>-<release>.sha256`; `Failed` when there is none."""
    found = sorted(Path(manifests).glob(f"{kind}-*.sha256"))
    if not found:
        raise Failed(f"no {manifests}/{kind}-<release>.sha256 yet")
    return found[-1]


def read_manifest(path: Path) -> tuple[str, dict[str, str], dict[str, dict[str, str]]]:
    """`(release, {archive: sha256}, {request: {file: sha256}})` of a `sha256sum`-format file:
    names without a directory are archives, `request/file` names are their members."""
    path = Path(path)
    archives: dict[str, str] = {}
    members: dict[str, dict[str, str]] = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        digest, _, name = line.partition("  ")
        parts = name.split("/")
        bad = len(parts) > 2 or any(part in ("", ".", "..") for part in parts)
        if len(digest) != 64 or set(digest) - set("0123456789abcdef") or bad:
            raise Failed(f"{path}:{n}: not a 'sha256  name' line")
        if len(parts) == 1:
            archives[name] = digest
        else:
            members.setdefault(parts[0], {})[parts[1]] = digest
    if not archives:
        raise Failed(f"{path}: lists no archive")
    return path.stem.split("-", 1)[1], archives, members


def obtain(name: str, digest: str, source: str, release: str, downloads: Path) -> tuple[Path, bool]:
    """A verified copy of archive `name`: `(path, reused)`. `source` is a directory, a base URL,
    or empty for the Release. A file that fails its checksum is never left in `downloads`."""
    if source and "://" not in source:
        path = Path(source) / name
        if not path.is_file():
            raise Failed(f"{path} is missing (--traces-from {source})")
        if traces.sha256(path) != digest:
            raise Failed(f"{path}: SHA-256 differs from the manifest")
        return path, True
    path = Path(downloads) / name
    if path.is_file():
        if traces.sha256(path) == digest:
            return path, True
        path.unlink()
    base = source or f"https://github.com/{REPOSITORY}/releases/download/{release}"
    try:
        url = f"{base.rstrip('/')}/{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(name + ".part")
        h = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            while block := r.read(CHUNK):
                h.update(block)
                f.write(block)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
        path.with_name(name + ".part").unlink(missing_ok=True)
        raise Failed(
            f"could not download {url}: {e}. Check the network, or pass --traces-from DIR "
            "with a copy of the archives."
        ) from e
    if h.hexdigest() != digest:
        part.unlink()
        raise Failed(f"{name}: the download's SHA-256 differs from the manifest; nothing kept")
    part.replace(path)
    return path, False


def _intact(directory: Path, files: dict[str, str]) -> bool:
    return all(
        (directory / f).is_file() and traces.sha256(directory / f) == d for f, d in files.items()
    )


def unpack(
    archive: Path, digest: str, members: dict[str, dict[str, str]], traces_dir: Path
) -> list[str]:
    """Put the files of `archive` into their trace directories; returns the requests written.

    One pass: every file is hashed while it is extracted into a temporary directory, must be
    listed in the manifest and match its checksum, and an archive must carry every file the
    manifest lists for a request. Verified files are then moved in one by one, `done` last;
    nothing else in a trace directory is touched, so the page-id and the score archives of a
    request fill the same directory. A note of what an archive held lets a rerun skip it while
    those files are intact."""
    traces_dir = Path(traces_dir)
    note = traces_dir / ".unpacked" / f"{archive.name}.{digest[:16]}"
    if note.is_file():
        held = note.read_text().split()
        if held and all(r in members and _intact(traces_dir / r, members[r]) for r in held):
            return []
    tmp = traces_dir / ".unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    held: dict[str, set[str]] = {}
    try:
        with tarfile.open(archive, "r|*") as tar:
            for info in tar:
                if info.isdir():
                    continue
                request, _, file = info.name.partition("/")
                if not info.isfile() or file not in members.get(request, {}):
                    raise Failed(f"{archive.name}: {info.name!r} is not in the manifest")
                (tmp / request).mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                with tar.extractfile(info) as src, open(tmp / request / file, "wb") as dst:
                    while block := src.read(CHUNK):
                        h.update(block)
                        dst.write(block)
                if h.hexdigest() != members[request][file]:
                    raise Failed(f"{archive.name}: {info.name} does not match its checksum")
                held.setdefault(request, set()).add(file)
        for request, files in held.items():
            if files != set(members[request]):
                raise Failed(f"{archive.name}: {request} lacks files the manifest lists")
        for request, files in held.items():
            final = traces_dir / request
            final.mkdir(exist_ok=True)
            for file in sorted(files, key=lambda f: (f == traces.DONE, f)):
                (tmp / request / file).replace(final / file)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("\n".join(sorted(held)) + "\n")
    return sorted(held)


def fetch(kind: str, manifests: Path, source: str, out: Path) -> str | None:
    """Download and unpack every archive of the newest `<kind>` manifest into `out/traces`."""
    release, archives, members = read_manifest(manifest_path(manifests, kind))
    reused = True
    for name, digest in archives.items():
        path, cached = obtain(name, digest, source, release, out / "downloads")
        written = unpack(path, digest, members, out / "traces")
        print(f"  {name}: {'verified' if cached else 'downloaded'}, {len(written)} traces unpacked")
        reused &= cached and not written
    missing = [
        r for r in members if any(not (out / "traces" / r / f).is_file() for f in members[r])
    ]
    if missing:
        raise Failed(f"no archive of the {kind} manifest holds {missing[0]}")
    return "reused" if reused else None


def requests_of(manifests: Path, block: str | None = None) -> list[str]:
    """The requests of a block in `manifests/requests.csv`: held-out books, dev books for
    `1b-dev` and `4`, the new-domain prompts for `2-newdomain`. Without a block: every published
    one."""
    from kvmiss import prompts

    manifest = Path(manifests) / "requests.csv"
    if block is None:
        found = prompts.requests(exclude=("sanity",), manifest=manifest)
    else:
        found = prompts.requests(split=SPLITS.get(block, "test"), manifest=manifest)
    if not found:
        raise Failed(f"{manifests}/requests.csv lists no request for this stage")
    return found


# ---------------------------------------------------------------- calling the other modules


def call(argv: list[str]) -> None:
    """Run `kvmiss <argv>`. `Failed` on a non-zero exit."""
    try:
        code = cli.main(argv)
    except SystemExit as e:
        code = e.code
    if code:
        raise Failed(f"kvmiss {' '.join(argv)} exited with {code}")


def _current(path: Path, trace_dir: Path, fits: set[str], rows=(), fitted: bool = False) -> bool:
    """Whether `path` is a valid result of the trace (and scores) now in `trace_dir` and of a
    fit that is on disk, with a row of each `(method, budget)` of `rows` and, when `fitted`,
    made with a fit."""
    try:
        doc = results.read(path)
        if doc.get("trace_sha256") != traces.trace_id(trace_dir):
            return False
        if not set(rows) <= {(row["method"], row["budget"]) for row in doc["rows"]}:
            return False
        if "scores_sha256" in doc and doc["scores_sha256"] != traces.scores_id(trace_dir):
            return False
        if "arrays_sha256" in doc and doc["arrays_sha256"] != traces.sha256(
            results.arrays_path(path)
        ):
            return False
    except (OSError, ValueError):
        return False
    if "fit_sha256" not in doc:
        return not fitted
    return doc["fit_sha256"] in fits


def _fitted_on(fit_file: Path, traces_dir: Path, books) -> bool:
    """Whether `fit_file` is a valid fit of block 1b on exactly `books`, as their traces and
    scores now are in `traces_dir`, with the weights fitted without each of them."""
    from kvmiss.replay import learned

    try:
        fit = learned.read_fit(fit_file)
        made = {book: (fit["traces"][book], fit["scores"][book]) for book in fit["traces"]}
        now = {
            b: (traces.trace_id(traces_dir / b), traces.scores_id(traces_dir / b)) for b in books
        }
        return made == now and set(books) <= set(fit["weights"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def replay_root(opts) -> Path:
    """The default tier replays fewer rows, so its files are kept apart from a full run's."""
    return opts.out / "subset" if opts.tier == "default" else opts.out


def split_path(opts) -> Path:
    """The fixed split block 2 replays: the package's, or the smoke run's own."""
    if opts.smoke:
        return opts.out / "replay" / "2" / "fit" / "split.json"
    from kvmiss.replay import budgets

    return budgets.SPLIT


def replay(block: str, requests: list[str], opts, command: str = "replay") -> str | None:
    """Replay `requests` for `block` with `kvmiss <command>`, reusing outputs that belong to the
    current inputs: the trace, and any fit under the run's `replay/*/fit/` or the split."""
    root = replay_root(opts)
    extra = list(SUBSET_ARGS.get(block, [])) if opts.tier == "default" else []
    extra += FULL_ARGS.get(block, []) if opts.tier != "default" else []
    split = split_path(opts)
    if block in ("2", "2-newdomain"):
        if not split.is_file():
            raise Failed(f"{split} does not exist")
        extra += ["--split", str(split)] if opts.smoke else []
    rows, fitted = (), False
    if command != "replay":
        from kvmiss import skip_live
        from kvmiss.replay import skipping

        extra += ["--block", block] + (["--model", SMOKE_MODEL] if opts.smoke else [])
        arms = skip_live.default_arms(block)  # what a document of the block must hold
        rows = [(a, skipping.FROZEN["capacity"]) for a in ("lru", *arms)]  # at the frozen budget
        fitted = any(skipping.parse_rule(a).evict for a in arms)
    fits = {traces.sha256(f) for f in (root / "replay").glob("*/fit/*") if f.is_file()}
    fits |= {traces.sha256(split)} if split.is_file() else set()

    def current(request: str) -> bool:
        path = results.path(root / "replay", block, request)
        return _current(path, opts.out / "traces" / request, fits, rows, fitted)

    if not requests:
        raise Failed(f"no request for block {block}")
    absent = [r for r in requests if not traces.is_done(opts.out / "traces" / r)]
    if absent:
        raise Failed(f"no trace of {absent[0]} in {opts.out}/traces (the stage before did not run)")
    todo = [r for r in requests if opts.force or not current(r)]
    if not todo:
        return "reused"
    for request in todo:  # a sidecar of an earlier run would outlive a document without one
        results.arrays_path(results.path(root / "replay", block, request)).unlink(missing_ok=True)
    argv = ["--request", *todo, "--traces", str(opts.out / "traces"), "--out", str(root)]
    argv += ["--jobs", str(opts.jobs), "--force", *extra]  # what is there is stale or invalid
    call([command, *([block] if command == "replay" else []), *argv])
    return None


def draw(name: str, opts) -> None:
    """One figure, or the table, from the run's documents into its root. `NotRun` when none
    of the blocks it reads has documents: this tier did not replay them."""
    root = replay_root(opts)
    blocks = importlib.import_module(cli.FIGURES[name]).BLOCKS
    if not any(figures.files(root / "replay", block) for block in blocks):
        raise NotRun(f"by this tier (no documents of {', '.join(blocks)} in {root}/replay)")
    call(["figures", name, "--results", str(root / "replay"), "--out", str(root)])


def collect(requests: list[str], opts) -> str | None:
    """Collect the traces, with scores, that `out/traces` does not hold yet."""

    def collected(request: str) -> bool:
        trace = opts.out / "traces" / request
        return traces.is_done(trace) and (trace / "quest_scores.npy").is_file()

    if not requests:
        raise Failed("no request to collect")
    todo = [r for r in requests if opts.force or not collected(r)]
    if not todo:
        return "reused"
    argv = ["--request", *todo, "--traces", str(opts.out / "traces"), "--out", str(opts.out)]
    argv += ["--model", SMOKE_MODEL] if opts.smoke else []
    partial = any((opts.out / "traces" / r).exists() for r in todo)  # page ids without scores
    call(["collect", *argv, *(["--force"] if opts.force or partial else [])])
    return None


# ---------------------------------------------------------------- tiers


def stages(opts) -> list[Stage]:
    out: list[Stage] = []

    def add(name, what, run):
        out.append(Stage(name, what, run))

    if opts.tier in ("default", "full"):
        add(
            "fetch traces",
            "page-id traces, verified against manifests/",
            lambda: fetch("traces", opts.manifests, opts.traces_from, opts.out),
        )
    if opts.tier == "full":
        add(
            "fetch scores",
            "Quest scores for block 1b",
            lambda: fetch("scores", opts.manifests, opts.traces_from, opts.out),
        )
    if opts.tier == "gpu":

        def every():
            return [SMOKE_REQUEST, *SMOKE_DEV] if opts.smoke else requests_of(opts.manifests)

        verify = ["--verify", "--manifest", str(opts.manifests / "requests.csv")]
        verify += ["--request", SMOKE_REQUEST, *SMOKE_DEV] if opts.smoke else []
        add("prompts", "rebuild the prompts, check them", lambda: call(["prompts", *verify]))
        add("collect", "decode with Quest and record the traces", lambda: collect(every(), opts))

    def chosen(block: str) -> list[str]:
        if opts.tier == "default":
            return list(SUBSET)
        if opts.smoke:
            return [SMOKE_DEV[0] if block == "4" else SMOKE_REQUEST]
        return requests_of(opts.manifests, block)

    def fit():
        argv = ["replay", "2", "--fit", "--request", SMOKE_REQUEST, "--grid-step", "256"]
        argv += ["--traces", str(opts.out / "traces"), "--out", str(opts.out), "--force"]
        call(argv)

    tiers = {"default": SUBSET_BLOCKS, "full": FULL_BLOCKS}
    for block in SMOKE_BLOCKS if opts.smoke else tiers.get(opts.tier, FULL_BLOCKS):
        if opts.smoke and block == "2":
            add("fit 2", "a fixed split for the smoke model's layers", fit)
        add(
            f"replay {block}",
            f"block {block} from the traces",
            lambda block=block: replay(block, chosen(block), opts),
        )
    if opts.smoke:

        def fit_1b():  # the fit the GPU tier's replay of block 1b-dev makes
            from kvmiss.replay import learned

            fit_file = learned.fit_path(opts.out)
            if not opts.force and _fitted_on(fit_file, opts.out / "traces", SMOKE_DEV):
                return "reused"
            fit_file.unlink(missing_ok=True)  # the replay would keep it
            argv = ["replay", "1b-dev", "--request", SMOKE_DEV[0], "--methods", "linear"]
            argv += ["--pages", "0", "--budgets", "4096", "--no-split", "--jobs", str(opts.jobs)]
            call([*argv, "--force", "--traces", str(opts.out / "traces"), "--out", str(opts.out)])
            return None

        add("fit 1b", "a learned-eviction fit on the smoke model's dev traces", fit_1b)
    if opts.tier == "gpu":
        add(
            "skip-eval",
            "block 3 with the full model",
            lambda: replay("3-model", chosen("3"), opts, command="skip-eval"),
        )
        add(
            "skip-eval 4",
            "block 4, sticky selection with the full model",
            lambda: replay("4", chosen("4"), opts, command="skip-eval"),
        )
        add(
            "skip-eval 4-heldout",
            "block 4's frozen arms on the held-out books",
            lambda: replay("4-heldout", chosen("4-heldout"), opts, command="skip-eval"),
        )
    if opts.smoke:  # the figures belong to the full model's traces
        return out
    root = replay_root(opts)
    for name in FIGURES:
        add(f"figure {name}", f"{root}/figures/", lambda name=name: draw(name, opts))
    add("table", f"{root}/table.md", lambda: draw("table", opts))
    return out


def run(opts) -> int:
    plan = stages(opts)
    print(f"reproduce: tier {opts.tier}{' (smoke)' if opts.smoke else ''}, {len(plan)} stages")
    if opts.dry_run:
        for s in plan:
            print(f"  {s.name:<20} {s.what}")
        return 0
    done: list[tuple[str, str, str]] = []
    code = 0
    for s in plan:
        print(f"[{s.name}] {s.what}", flush=True)
        started = time.monotonic()
        try:
            state, detail = s.run() or "ok", ""
        except NotRun as e:
            state, detail = "not run", str(e)
        except Failed as e:
            state, detail = "FAILED", str(e)
        except (OSError, ValueError, tarfile.TarError) as e:
            state, detail = "FAILED", f"{type(e).__name__}: {e}"
        done.append((s.name, state, detail))
        print(f"[{s.name}] {state} ({time.monotonic() - started:.1f} s) {detail}", flush=True)
        if state == "FAILED":
            code = 1
            break
    print("\nSummary")
    for name, state, detail in done:
        print(f"  {state:<8} {name:<20} {detail.splitlines()[0] if detail else ''}")
    for s in plan[len(done) :]:
        print(f"  {'skipped':<8} {s.name}")
    if code:
        print(
            f"\nreproduce: FAILED at '{done[-1][0]}'. Fix the cause and rerun; "
            "finished work is reused."
        )
        return code
    skipped = sum(state == "not run" for _, state, _ in done)
    print(
        f"\nreproduce: {len(done) - skipped} stages passed"
        + (f", {skipped} not run by this tier" if skipped else "")
        + ("." if opts.smoke else f". Figures and table.md are in {replay_root(opts)}/")
    )
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="./reproduce.sh", description=__doc__.split("\n\n")[0])
    tier = p.add_mutually_exclusive_group()
    tier.add_argument(
        "--full", action="store_true", help="every request, budget and block (CPU-hours)"
    )
    tier.add_argument(
        "--gpu", action="store_true", help="collect the traces instead of downloading them"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="with --gpu: one held-out and two dev requests, small model",
    )
    p.add_argument("--jobs", type=int, default=1, help="parallel worker processes for the replays")
    p.add_argument("--force", action="store_true", help="redo replays whose outputs exist")
    p.add_argument("--dry-run", action="store_true", help="list the stages and exit")
    p.add_argument(
        "--traces-from",
        default=os.environ.get("KVMISS_TRACES_FROM", ""),
        metavar="DIR|URL",
        help="take the archives from a directory or base URL instead of the Release",
    )
    p.add_argument("--out", type=Path, default=Path("out"), help="output root (default: out)")
    p.add_argument("--manifests", type=Path, default=Path("manifests"), help=argparse.SUPPRESS)
    opts = p.parse_args(argv)
    if opts.smoke and not opts.gpu:
        p.error("--smoke needs --gpu")
    if opts.smoke:
        opts.out = opts.out / "smoke"
    opts.tier = "full" if opts.full else "gpu" if opts.gpu else "default"
    return run(opts)


if __name__ == "__main__":
    raise SystemExit(main())
