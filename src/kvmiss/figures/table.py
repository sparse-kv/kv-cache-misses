"""The summary table (`out/table.md`, `out/table.tex`): fewer misses than the baseline at 4,096
tokens per layer for each lever, every cell computed from the result documents of a results
directory.

    kvmiss figures table [--results out/replay] [--out out]

A row's `Spec` names its block and the rows it compares: `method` against `baseline`, pooled
over the block's documents (`figures.fewer_pct`). A row whose block has no documents
shows "not run". Row 3 is the fixed-trace replay; with `3-model` documents it also shows the
full model's value and its ΔNLL.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from kvmiss import cli
from kvmiss import figures as S
from kvmiss.replay import skipping

NOT_RUN = "not run"


@dataclass(frozen=True)
class Spec:
    label: str  # the "#" column
    name: str  # the "Method" column
    block: str
    method: str
    baseline: str
    budget: int = S.ANCHOR
    variant: str = "default"
    baseline_variant: str | None = None
    field: str = "misses"
    counted: str = ""  # what is counted, when not misses
    decimals: int = 0
    fetches: bool = False  # footnote: the change in transfers against the baseline's
    note: str = ""  # a fixed footnote


SKIP = skipping.FROZEN["score_rule"]
ROWS = (
    Spec("1a", "2Q", "1a", "2q_11of16", "lru", variant=skipping.VARIANT, decimals=1),
    Spec("1b", "Learned eviction", "1b", "linear", "lru", variant="k0", baseline_variant="default"),
    Spec(
        "1b",
        "Learned eviction + prefetch",
        "1b",
        "linear",
        "lru",
        variant="k1",
        baseline_variant="default",
        counted="demand",
        fetches=True,
    ),
    Spec("2", "Fixed split", "2", "fixed", "equal", decimals=1),
    Spec("2", "Shared pool", "2", "pool", "equal", decimals=1),
    Spec(
        "1+2",
        "Learned eviction + prefetch + fixed split",
        "1b",
        "linear",
        "lru",
        variant="k1+split",
        baseline_variant="default",
        counted="demand",
        fetches=True,
    ),
    Spec(
        "3",
        "Skipping (Quest score)",
        "3",
        SKIP,
        "lru",
        variant=skipping.VARIANT,
        field="fetched",
        counted="fetches, lossy",
        decimals=1,
    ),
    Spec(
        "ref",
        "Bélády",
        "1a",
        "belady",
        "lru",
        variant=skipping.VARIANT,
        note="Offline; equal split, no prefetch.",
    ),
)
MODEL = "3-model"  # the full-model counterpart of block 3
BLOCKS = (*dict.fromkeys(spec.block for spec in ROWS), MODEL)  # what `rows` reads
CAPTION = (
    "Fewer total misses than HiSparse at 4,096 tokens/layer unless noted; "
    "separate runs (not additive)."
)
MARKS = ("*", "†", "‡", "§")
TEX_MARKS = ("*", r"\dag", r"\ddag", r"\S")


def _number(value: float, decimals: int, signed: bool = False, unit: str = "%") -> str:
    return f"{value:{'+' if signed else ''}.{decimals}f}{unit}".replace("-", "−")


def row(spec: Spec, docs: dict[str, list[dict]]) -> dict:
    """One row of the table from the documents of each block that has some."""
    out = {"label": spec.label, "method": spec.name, "counted": spec.counted}
    if spec.block not in docs:
        return out | {"counted": "", "value": NOT_RUN}
    method = (spec.method, spec.variant)
    baseline = (spec.baseline, spec.baseline_variant or spec.variant)
    value = S.fewer_pct(docs[spec.block], spec.field, method, baseline, spec.budget)
    out["value"] = _number(value, spec.decimals)
    footnote = spec.note
    if spec.fetches:
        moved = [
            sum(S.row(d, m, spec.budget, "transfers")["transfers"] for d in docs[spec.block])
            for m in (method, baseline)
        ]
        change = 100 * (moved[0] / moved[1] - 1)  # summed transfers against the baseline's
        footnote = f"{_number(change, 0, signed=True)} fetches"
    if spec.block == "3" and MODEL in docs:
        model = docs[MODEL]
        full = S.fewer_pct(model, spec.field, method, baseline, spec.budget)
        out["value"] += f" (full model: {_number(full, spec.decimals)})"
        nll = S.delta_nll(model, method, baseline, spec.budget)
        footnote = f"Full model: ΔNLL {_number(nll, 4, True, '')}"
    if footnote:
        out["footnote"] = footnote
    return out


def rows(results_dir: Path) -> list[dict]:
    """The table's rows; `FileNotFoundError` if no block it reads has documents, `ValueError`
    if a cell cannot be computed."""
    docs = {b: S.documents(results_dir, b) for b in BLOCKS if S.files(results_dir, b)}
    if not docs.keys() - {MODEL}:
        raise FileNotFoundError(f"no result documents for the table in {results_dir}")
    out, notes = [], 0
    for spec in ROWS:
        r = row(spec, docs)
        if "footnote" in r:
            r["mark"] = notes
            notes += 1
        out.append(r)
    return out


def markdown(table: list[dict]) -> str:
    lines = ["| # | Method | Fewer misses |", "| --- | --- | ---: |"]
    for r in table:
        mark = MARKS[r["mark"]] if "mark" in r else ""
        counted = f"({r['counted']}) " if r["counted"] else ""
        lines.append(f"| {r['label']} | {r['method']}{mark} | {counted}{r['value']} |")
    notes = " ".join(f"{MARKS[r['mark']]}{r['footnote']}" for r in table if "mark" in r)
    return "\n".join([*lines, "", f"{CAPTION} {notes}".rstrip()]) + "\n"


def latex(table: list[dict]) -> str:
    def tex(text: str) -> str:
        text = re.sub(r"(?<=\d),(?=\d)", "{,}", text)
        return text.replace("%", r"\%").replace("−", "$-$")

    lines = [
        r"\begin{tabular*}{\linewidth}{@{}l@{\hspace{0.6em}}l@{\extracolsep{\fill}}r@{}}",
        r"\toprule",
        r"\# & Method & Fewer misses \\",
        r"\midrule",
    ]
    for r in table:
        if r["label"] == "ref":
            lines.append(r"\midrule")
        mark = rf"\textsuperscript{{{TEX_MARKS[r['mark']]}}}" if "mark" in r else ""
        counted = rf"{{\scriptsize({r['counted']})}} " if r["counted"] else ""
        lines.append(rf"{r['label']} & {r['method']}{mark} & {counted}{tex(r['value'])} \\")
    lines += [r"\bottomrule", r"\end{tabular*}\\[0.4ex]"]
    notes = " ".join(
        rf"\textsuperscript{{{TEX_MARKS[r['mark']]}}}{tex(r['footnote'])}"
        for r in table
        if "mark" in r
    )
    lines.append(rf"{{\footnotesize\raggedright {tex(CAPTION)} {notes}\par}}")
    return "\n".join(lines) + "\n"


def run(results_dir: Path, out_dir: Path) -> Path:
    table = rows(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table.tex").write_text(latex(table))
    path = out_dir / "table.md"
    path.write_text(markdown(table))
    return path


def main(argv=None) -> int:
    args = cli.figure_parser("kvmiss figures table").parse_args(argv)
    try:
        path = run(args.results, args.out)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(path.read_text(), end="")
    return 0
