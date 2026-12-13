"""Every command the README shows is executed.

Fenced `bash` and `python` blocks and inline `./reproduce.sh ...` / `uv ...` spans count as
shown. Tiers that need the network, hours or a GPU are run with `--dry-run`, which parses the
same flags and lists the stages. Commands in `NOT_RUN` are named with the reason.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.M | re.S)
SPAN = re.compile(r"`((?:\./reproduce\.sh|uv )[^`]*)`")
REAL = ("./reproduce.sh --help",)  # run as written
NOT_RUN = {
    "uv run --locked --extra gpu kvmiss learned-cost": "requires an idle CUDA GPU",
    "uv run --locked --group model-cpu kvmiss learned-tables --fetch --jobs 8": (
        "downloads 13 GB and fits 48 layers; tests/test_learned_tables.py runs small traces"
    ),
    "uv run --group model-cpu kvmiss prompts --verify": (
        "needs the network and the model's tokenizer"
    ),
    "uv run kvmiss demo": "opens a window; tests/test_demo.py draws its frames",
}


def blocks() -> list[tuple[str, str]]:
    return FENCE.findall(README.read_text())


def commands() -> list[str]:
    shown = [line for lang, body in blocks() if lang == "bash" for line in body.splitlines()]
    shown += SPAN.findall(FENCE.sub("", README.read_text()))
    return [c.strip() for c in dict.fromkeys(shown) if c.strip() and "<" not in c]


def test_the_docs_show_commands():
    shown = commands()
    assert "./reproduce.sh" in shown and "./reproduce.sh --full --jobs 16" in shown
    assert any(lang == "python" for lang, _ in blocks())


@pytest.mark.parametrize("command", commands())
def test_command(command):
    if command in NOT_RUN:
        pytest.skip(NOT_RUN[command])
    assert "pytest" not in command, "a doc command that runs the tests would run this test again"
    argv = command.split()
    if argv[0] == "./reproduce.sh" and command not in REAL:
        argv.append("--dry-run")
    done = subprocess.run(argv, cwd=README.parent, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "Traceback" not in done.stderr


def test_python_runs():
    for lang, code in blocks():
        if lang == "python":
            done = subprocess.run(
                [sys.executable, "-c", code],
                cwd=README.parent,
                capture_output=True,
                text=True,
                timeout=600,
            )
            assert done.returncode == 0, done.stderr[-2000:]
