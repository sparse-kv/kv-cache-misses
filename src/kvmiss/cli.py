"""`kvmiss` command line: a static table from subcommand to module.

Every target module exposes `main(argv) -> int`. Modules are imported only when their command
runs, so `kvmiss --help` and the light commands never load numba, matplotlib or torch.
"""

import argparse
import importlib
import sys
from pathlib import Path

COMMANDS = {
    "prompts": (
        "kvmiss.prompts",
        "build the prompts from the datasets; --verify checks their hashes",
    ),
    "collect": ("kvmiss.collect", "decode one request with Quest and record its trace (GPU)"),
    "replay": (None, "replay traces for one block: " + "kvmiss replay <block>"),
    "learned-tables": (
        "kvmiss.replay.learned_tables",
        "fit and replay Tables 7 and 8 on held-out books",
    ),
    "learned-cost": ("kvmiss.replay.learned_cost", "time one learned policy call (GPU)"),
    "skip-eval": (
        "kvmiss.skip_live",
        "the full-model arms of blocks 3-model, 4 and 4-heldout (GPU)",
    ),
    "combine": ("kvmiss.replay.combine", "replay two levers combined on one request"),
    "figures": (None, "draw figures and the table from result documents: kvmiss figures [name]"),
    "demo": ("kvmiss.demo", "live replay of one book: the equal split against the shared pool"),
}
REPLAY = {
    "1a": "kvmiss.replay.policies",
    "1b": "kvmiss.replay.learned",
    "1b-dev": "kvmiss.replay.learned",
    "2": "kvmiss.replay.budgets",
    "2-newdomain": "kvmiss.replay.budgets",
    "3": "kvmiss.replay.skipping",
}
FIGURES = {
    "1a": "kvmiss.figures.fig_1a_classic",
    "1b": "kvmiss.figures.fig_1b_learned",
    "2-budgets": "kvmiss.figures.fig_2_layer_budgets",
    "2-misses": "kvmiss.figures.fig_2_miss_reduction",
    "3": "kvmiss.figures.fig_3_skipping",
    "4": "kvmiss.figures.fig_4_sticky",
    "table": "kvmiss.figures.table",
}


def experiment_parser(prog: str, blocks: tuple[str, ...] = ()) -> argparse.ArgumentParser:
    """The flags every experiment module shares. Output goes under `--out` only."""
    p = argparse.ArgumentParser(prog=prog)
    if blocks:
        p.add_argument("--block", choices=blocks, required=len(blocks) > 1, default=blocks[0])
    p.add_argument("--request", nargs="+", metavar="ID", help="request ids")
    p.add_argument(
        "--traces", type=Path, default=Path("out/traces"), help="directory of trace directories"
    )
    p.add_argument("--out", type=Path, default=Path("out"), help="output root")
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    p.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    return p


def figure_parser(prog: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument(
        "--results", type=Path, default=Path("out/replay"), help="directory of result documents"
    )
    p.add_argument("--out", type=Path, default=Path("out"))
    return p


def exit_code(run, *args, **kwargs) -> int:
    """Call `run`; turn missing, corrupt or already-present files into exit code 1."""
    try:
        run(*args, **kwargs)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _usage() -> str:
    lines = ["usage: kvmiss <command> [options]", ""]
    lines += [f"  {name:<10} {text}" for name, (_, text) in COMMANDS.items()]
    lines += [
        "",
        f"replay blocks: {', '.join(REPLAY)}",
        f"figures: {', '.join(FIGURES)} (default: all)",
    ]
    return "\n".join(lines)


def _call(module: str, argv: list[str]) -> int:
    return int(importlib.import_module(module).main(argv) or 0)


def _draw(name: str, argv: list[str]) -> int:
    """The table has its own command line; the figures share `figures.main`."""
    if name == "table":
        return _call(FIGURES[name], argv)
    from kvmiss import figures

    return figures.main(FIGURES[name], argv)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0 if argv else 2
    if argv[0] == "--version":
        import kvmiss

        print(f"kvmiss {kvmiss.__version__}")
        return 0
    command, rest = argv[0], argv[1:]
    if command == "replay":
        if not rest or rest[0] not in REPLAY:
            print(f"usage: kvmiss replay <{'|'.join(REPLAY)}> [options]", file=sys.stderr)
            return 2
        return _call(REPLAY[rest[0]], ["--block", rest[0], *rest[1:]])
    if command == "figures":
        if rest and not rest[0].startswith("-"):
            if rest[0] not in FIGURES:
                print(f"usage: kvmiss figures [{'|'.join(FIGURES)}] [options]", file=sys.stderr)
                return 2
            return _draw(rest[0], rest[1:])
        return max((_draw(name, rest) for name in FIGURES), default=0)
    if command not in COMMANDS:
        print(_usage(), file=sys.stderr)
        return 2
    return _call(COMMANDS[command][0], rest)


if __name__ == "__main__":
    raise SystemExit(main())
