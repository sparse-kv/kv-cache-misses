"""Prompt construction for PG-19, LongBench-v2 and the synthetic RULER-style tasks; builds and
verifies `manifests/requests.csv` (prompt SHA-256 per request).

Prompt text is never stored. A manifest row names its source (a PG-19 book, a LongBench-v2 item
or a seeded synthetic task) and `request_prompt` rebuilds the token ids from the pinned dataset
and tokenizer revisions below. `kvmiss prompts --verify` does that for every row and compares
the hashes; `kvmiss prompts --build PATH` repeats the selection of the requests itself.
"""

import argparse
import csv
import functools
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from kvmiss import results

MANIFEST = Path("manifests/requests.csv")
COLUMNS = (
    "request_id",
    "workload",
    "split",
    "source",
    "title",
    "passage_tokens",
    "prompt_tokens",
    "decode_steps",
    "prompt_sha256",
)

# Hugging Face repositories and the commits every prompt is built from.
TOKENIZER = ("Qwen/Qwen3-30B-A3B-Thinking-2507", "144afc2f379b542fdd4e85a1fcd5e1f79112d95d")
PG19 = ("emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4")
LONGBENCH_V2 = ("zai-org/LongBench-v2", "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9")

DECODE_STEPS = 1024
PG19_INSTRUCTION = (
    "Read the following passage from a book carefully. Then write a detailed analysis of it: "
    "summarize what happens, discuss the main characters and how they develop, the themes, the "
    "setting and the style of the writing, and quote specific sentences from the passage to "
    "support each point."
)
LONGBENCH_TEMPLATE = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\nChoices:\n(A) {choice_A}\n"
    "(B) {choice_B}\n(C) {choice_C}\n(D) {choice_D}\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)
LONGBENCH_KEYS = ("context", "question", "choice_A", "choice_B", "choice_C", "choice_D")
LONGBENCH_SLUGS = {
    "Single-Document QA": "sdoc",
    "Multi-Document QA": "mdoc",
    "Long In-context Learning": "licl",
    "Long-dialogue History Understanding": "dial",
    "Code Repository Understanding": "code",
    "Long Structured Data Understanding": "sdat",
}
# Synthetic tasks: (request id, task, target prompt length in tokens, seed). A row's `source`
# is "<task>_seed<seed>".
RULER = (
    ("ruler-niah-64k", "mk_niah", 64_000, 1001),
    ("ruler-niah-96k", "mk_niah", 96_000, 1002),
    ("ruler-vt-64k", "var_track", 64_000, 1003),
    ("ruler-vt-96k", "var_track", 96_000, 1004),
    ("ruler-cwe-64k", "cwe_agg", 64_000, 1005),
    ("ruler-cwe-96k", "cwe_agg", 96_000, 1006),
)
PLACEHOLDER = "<<<PASSAGE>>>"

_LEGAL_END = re.compile(
    r"^.*(\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*|\*END\*?THE SMALL PRINT.*|"
    r"\*\*\*START\*\*THE SMALL PRINT.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_CREDIT = re.compile(
    r"\A\s*(?:[^\n]*\*\*\*\s*\n)?\s*((Produced|E-text prepared|Etext prepared|Transcribed|"
    r"Prepared|This (e-?text|ebook) was (produced|prepared))\b.*?)(\n\s*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def prompt_sha256(ids: list[int]) -> str:
    """The hash stored in the manifest: SHA-256 of the prompt's token ids as int32."""
    return hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


def read_manifest(path: Path = MANIFEST) -> list[dict]:
    """The manifest rows as dicts of strings (columns: `COLUMNS`)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def requests(
    *, split: str | None = None, workload: str | None = None, exclude=(), manifest: Path = MANIFEST
) -> list[str]:
    """The manifest's request ids in its order: of `split` and `workload` when given, without
    the splits in `exclude`. Empty when the manifest does not exist."""
    rows = read_manifest(manifest) if Path(manifest).is_file() else []
    return [
        r["request_id"]
        for r in rows
        if split in (None, r["split"])
        and (workload is None or r["workload"] == workload)
        and r["split"] not in exclude
    ]


def request_row(request: str, manifest: Path = MANIFEST) -> dict | None:
    """The request's manifest row, or `None` when the manifest does not list it (or does not
    exist)."""
    rows = read_manifest(manifest) if Path(manifest).is_file() else []
    return next((r for r in rows if r["request_id"] == request), None)


def write_manifest(rows: list[dict], path: Path, force: bool = False) -> None:
    with open(path, "w" if force else "x", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# --- datasets and tokenizer (network on first use, then the Hugging Face cache) -----------------


@functools.cache
def tokenizer():
    """The tokenizer of the traced model at its pinned revision: the one the manifest's prompt
    hashes were made with, whatever model then decodes the prompt."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])


@functools.cache
def pg19(split: str) -> dict[str, tuple[str, str]]:
    """PG-19 books of one split ("validation" or "test"): `{Gutenberg url: (title, text)}`."""
    import polars as pl
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        PG19[0], repo_type="dataset", revision=PG19[1], allow_patterns=[f"data/{split}-*"]
    )
    df = pl.read_parquet(sorted(Path(root).glob(f"data/{split}-*.parquet")))
    books = {}
    for url, title, text in df.select("url", "short_book_title", "text").iter_rows():
        books.setdefault(url, (title, text))
    return books


@functools.cache
def longbench_v2() -> dict[str, dict]:
    """LongBench-v2 items by `_id`."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        LONGBENCH_V2[0], "data.json", repo_type="dataset", revision=LONGBENCH_V2[1]
    )
    with open(path) as f:
        return {item["_id"]: item for item in json.load(f)}


# --- prompt construction ------------------------------------------------------------------------


def strip_gutenberg_header(text: str) -> str:
    """Drop a leftover Project Gutenberg legal preamble and the leading producer credit."""
    m = _LEGAL_END.search(text[:50_000])
    if m:
        text = text[m.end() :]
    m = _CREDIT.match(text)
    if m and len(m.group(1)) < 1_000:
        text = text[m.end() :]
    return text.strip()


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def _chat(tokenizer, content: str, tokenize: bool = True):
    """One user turn through the chat template, generation prompt added, thinking enabled."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=tokenize,
        add_generation_prompt=True,
        enable_thinking=True,
        **({"return_dict": False} if tokenize else {}),
    )


def book_ids(tokenizer, text: str) -> list[int]:
    return _encode(tokenizer, strip_gutenberg_header(text))


def pg19_prompt(tokenizer, text: str, passage_tokens: int) -> list[int]:
    """Instruction, then exactly the first `passage_tokens` tokens of the book, in a chat turn."""
    ids = book_ids(tokenizer, text)
    if len(ids) < passage_tokens:
        raise ValueError(f"book has {len(ids)} tokens, need {passage_tokens}")
    before, after = _chat(tokenizer, f"{PG19_INSTRUCTION}\n\n{PLACEHOLDER}", False).split(
        PLACEHOLDER
    )
    return _encode(tokenizer, before) + ids[:passage_tokens] + _encode(tokenizer, after)


def longbench_prompt(tokenizer, item: dict) -> list[int]:
    """The whole item as a multiple-choice question, in a chat turn."""
    return _chat(tokenizer, LONGBENCH_TEMPLATE.format(**{k: item[k] for k in LONGBENCH_KEYS}))


_SUBJECTS = (
    "The regional transit committee|An independent marine observatory|"
    "Several archival librarians|A consortium of civil engineers|"
    "The alpine meteorological station|Regional agricultural inspectors|"
    "A team of acoustic researchers|The municipal water authority|"
    "Two cartographic historians|The orbital telemetry group|"
    "A botanical preservation board|Coastal sediment analysts|"
    "The historic masonry guild|Subterranean hydrology surveyors|"
    "A cooperative forestry service|The maritime signal office"
).split("|")
_VERBS = (
    "cataloged|recalibrated|audited|documented|cross-checked|transcribed|monitored|restored|"
    "evaluated|archived|compiled|inspected|stabilized|verified|summarized"
).split("|")
_OBJECTS = (
    "seasonal barometer logs across twelve hillside depots|"
    "structural load reports from the northern timber viaduct|"
    "quarterly sediment samples collected along the eastern estuary|"
    "historical ledger entries covering three decades of port traffic|"
    "acoustic resonance measurements inside the limestone cavern|"
    "irrigation reservoir levels during the late autumn transition|"
    "copper-plate elevation maps stored in the annex vault|"
    "solar irradiance readings recorded above the plateau ridge|"
    "ferry timetable revisions submitted by harbor captains|"
    "glacial meltwater conductivity charts from five tributaries|"
    "botanical seed inventories preserved in the highland greenhouse|"
    "wind-turbine vibration profiles gathered after winter gales|"
    "telegraph relay logs recovered from the mountain pass|"
    "bridge expansion joint tolerances across thermal cycles|"
    "tidal gauge anomalies reported near the outer archipelago"
).split("|")
_TAILS = (
    "before submitting the quarterly bulletin to the regional archive.|"
    "noting only minor drift relative to the previous decade's baseline.|"
    "while standardizing unit conversions across older metric tables.|"
    "and appended detailed methodology notes for future field crews.|"
    "confirming that maintenance intervals remained within normal bounds.|"
    "after reconciling two conflicting transcripts from neighboring stations.|"
    "highlighting gradual seasonal shifts that warranted continued observation.|"
    "and scheduled a follow-up calibration visit for the next equinox."
).split("|")
_PROJECTS = "ALBATROSS|BERYLLIUM|COBALT|DOLOMITE|EUCLID|FALCON|GRANITE|HELIOS".split("|")
_TAGS = "amber|basalt|cedar|delta|ember|flint|grove|haven|ivory|jasper".split("|")


def ruler_content(tokenizer, task: str, target_tokens: int, seed: int) -> str:
    """The user message of a synthetic RULER-style task: an archive of numbered filler records
    sized for about `target_tokens` prompt tokens, with the task's needles planted in it, then
    the question. Deterministic in `(task, target_tokens, seed)` and the tokenizer; the order of
    the random draws is part of the definition."""
    rng = random.Random(seed)
    sentences = []
    for s in _SUBJECTS:
        for v in _VERBS:
            obj = rng.choice(_OBJECTS)
            sentences.append(f"{s} {v} {obj}, {rng.choice(_TAILS)}")
    rng.shuffle(sentences)

    def paragraph(i: int) -> str:
        chosen = [
            sentences[(i * 7 + j * 13 + rng.randint(0, 5)) % len(sentences)] for j in range(6)
        ]
        return f"[Record {i:04d}] " + " ".join(chosen)

    # Records per archive, from the token count of a 20-record sample.
    sample = "\n".join(paragraph(i) for i in range(20))
    per_record = len(_encode(tokenizer, sample)) / 20.0
    n = max(100, int((target_tokens - 600) / per_record))
    records = [paragraph(i) for i in range(n)]

    if task == "mk_niah":
        depths = [int(n * f) for f in (0.08, 0.19, 0.31, 0.43, 0.56, 0.68, 0.79, 0.91)]
        for project, at in zip(_PROJECTS, depths, strict=True):
            code = f"{rng.randint(100000, 999999)}-{rng.choice(['QX', 'KM', 'TR', 'VN', 'ZP'])}"
            records[at] = (
                f"{records[at]} IMPORTANT ARCHIVE KEY: The unique verification passkey for project "
                f"{project} is {code} (logged in section {at:04d})."
            )
        question = (
            "Search the entire archive above and extract the exact verification passkey and "
            "section number for each of these eight projects: ALBATROSS, BERYLLIUM, COBALT, "
            "DOLOMITE, EUCLID, FALCON, GRANITE, and HELIOS. For each project, quote the sentence "
            "containing its key, verify the six-digit prefix and two-letter suffix, sort the "
            "projects by numeric passkey value ascending, and compute the sum of all eight "
            "six-digit prefixes."
        )
    elif task == "var_track":
        # Four chains of five assignments, interleaved, hop order kept within each chain.
        chains, hops = ["ALPHA", "BETA", "GAMMA", "DELTA"], 5
        positions = sorted(rng.sample(range(int(n * 0.05), int(n * 0.95)), len(chains) * hops))
        values = [rng.randint(10000, 99999) for _ in chains]
        schedule = []
        for h in range(hops):
            order = list(range(len(chains)))
            rng.shuffle(order)
            schedule += [(c, h) for c in order]
        for (c, h), at in zip(schedule, positions, strict=True):
            value = values[c] if h == 0 else f"{chains[c]}_{h - 1}"
            records[at] = f"{records[at]} ASSIGNMENT LOG: Set variable {chains[c]}_{h} = {value}."
        question = (
            "The archive above contains variable assignment statements of the form "
            "'Set variable X = Y' or 'Set variable X = NUMBER'. Trace every assignment chain "
            "completely from start to end for the four target numeric values: "
            f"{', '.join(str(v) for v in values)}. For each target value, list every variable "
            "that resolves to it in exact hop order, cite its record number, and verify that no "
            "chain conflicts with another."
        )
    elif task == "cwe_agg":
        # Ten frequent tags (34, 32, ..., 16 mentions) among 80 rare ones (2 to 5 each).
        events = []
        for rank, word in enumerate(_TAGS):
            events += [f"sig_{word}"] * (34 - 2 * rank)
        for i in range(80):
            events += [f"tok_{i:03d}"] * rng.randint(2, 5)
        rng.shuffle(events)
        for i, tag in enumerate(events):
            at = int((i + 0.5) * n / len(events)) % n
            records[at] = f"{records[at]} [TAG:{tag}]"
        question = (
            "The archive above contains bracketed event tags of the form [TAG:name]. "
            "Identify the 10 most frequent tags across the entire archive, estimate their exact "
            "occurrence counts, rank them from most frequent to least frequent, contrast them "
            "against the rare distractor tags (tok_*), and summarize how the top tags are "
            "distributed across the beginning, middle, and end of the archive."
        )
    else:
        raise ValueError(f"unknown synthetic task {task!r}")
    return "<archive>\n" + "\n".join(records) + f"\n</archive>\n\n{question}"


def ruler_prompt(tokenizer, task: str, target_tokens: int, seed: int) -> list[int]:
    return _chat(tokenizer, ruler_content(tokenizer, task, target_tokens, seed))


def build_prompt(tokenizer, row: dict) -> list[int]:
    """The prompt of a manifest row as built from its source, not compared with the row's hash."""
    workload, source = row["workload"], row["source"]
    if workload == "pg19":
        books = pg19(row["split"])
        if source not in books:
            raise ValueError(f"{row['request_id']}: {source} is not in PG-19 {row['split']}")
        ids = pg19_prompt(tokenizer, books[source][1], int(row["passage_tokens"]))
    elif workload in ("longbench", "longbench_v2"):
        items = longbench_v2()
        if source not in items:
            raise ValueError(f"{row['request_id']}: {source} is not in LongBench-v2")
        ids = longbench_prompt(tokenizer, items[source])
    elif workload == "ruler_synth":
        specs = {f"{task}_seed{seed}": (task, target, seed) for _, task, target, seed in RULER}
        if source not in specs:
            raise ValueError(f"{row['request_id']}: unknown synthetic task {source}")
        ids = ruler_prompt(tokenizer, *specs[source])
    else:
        raise ValueError(f"{row['request_id']}: unknown workload {workload!r}")
    return [int(i) for i in ids]


def mismatch(ids: list[int], row: dict) -> str:
    """Why `ids` is not the prompt of manifest row `row`; empty if it is."""
    if len(ids) != int(row["prompt_tokens"]):
        return f"{len(ids)} tokens, manifest says {row['prompt_tokens']}"
    if prompt_sha256(ids) != row["prompt_sha256"]:
        return "token count matches, token ids differ"
    return ""


def request_prompt(tokenizer, row: dict) -> list[int]:
    """Rebuild the prompt token ids of one manifest row (a dict from `read_manifest`) from its
    dataset: a list of `int(row["prompt_tokens"])` ints whose
    `prompt_sha256` is `row["prompt_sha256"]`; `ValueError` if the hash differs. This is what
    collection and the full-model arms feed to the model, the last id being the first decode
    step's input."""
    ids = build_prompt(tokenizer, row)
    if problem := mismatch(ids, row):
        raise ValueError(f"{row['request_id']}: prompt does not match the manifest ({problem})")
    return ids


def verify(tokenizer, rows: list[dict], report=print) -> list[tuple[str, str]]:
    """Rebuild every row's prompt; returns `(request_id, problem)` for the ones that differ."""
    problems = []
    for row in rows:
        try:
            problem = mismatch(build_prompt(tokenizer, row), row)
        except ValueError as e:
            problem = str(e)
        if problem:
            problems.append((row["request_id"], problem))
        report(f"{'MISMATCH' if problem else 'ok':<9}{row['request_id']:<16}{problem}")
    return problems


# --- request selection ("kvmiss prompts --build") -----------------------------------------------


def sample(ids: list[str], n: int, seed: int = 0) -> list[str]:
    """Seeded sample of `n` ids, independent of input order."""
    ids = sorted(ids)
    return [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:n]]


def _row(request_id, workload, split, source, ids, title="", passage="") -> dict:
    values = (request_id, workload, split, source, title, passage, len(ids), DECODE_STEPS)
    return dict(zip(COLUMNS, (*map(str, values), prompt_sha256(ids)), strict=True))


def pg19_rows(tokenizer, passage_tokens: int = 100_000, seed: int = 0) -> list[dict]:
    """10 development books from `validation` and 20 held-out books from `test`: a seeded
    sample of the books with at least `passage_tokens` tokens."""
    rows = []
    for split, n, tag in (("validation", 10, "dev"), ("test", 20, "test")):
        books = pg19(split)
        long_enough = [
            url
            for url, (_, text) in books.items()
            if len(book_ids(tokenizer, text)) >= passage_tokens
        ]
        for i, url in enumerate(sample(long_enough, n, seed)):
            ids = pg19_prompt(tokenizer, books[url][1], passage_tokens)
            rows.append(
                _row(f"pg19-{tag}-{i:02d}", "pg19", split, url, ids, books[url][0], passage_tokens)
            )
    return rows


def longbench_rows(tokenizer) -> list[dict]:
    """3 sanity items of 90K to 130K prompt tokens (seed 0), then 30 new-domain items: 5 per
    domain, one drawn (seed 42) from each fifth of the domain's items of 40K to 155K prompt
    tokens, ordered by length. New-domain contexts are distinct and none is a sanity context."""
    items = [item for _, item in sorted(longbench_v2().items())]

    @functools.cache
    def prompt(i: int) -> list[int]:
        return longbench_prompt(tokenizer, items[i])

    # Sanity: character prefilter (about 3 to 5 characters per token) before exact tokenization.
    pool = [i for i, item in enumerate(items) if 180_000 <= len(item["context"]) <= 780_000]
    pool = [i for i in pool if 90_000 <= len(prompt(i)) <= 130_000]
    picks = sorted(np.random.default_rng(0).permutation(len(pool))[:3].tolist())
    sanity = [pool[j] for j in picks]
    rows = [
        _row(
            f"longbench-{k:02d}",
            "longbench",
            "sanity",
            items[i]["_id"],
            prompt(i),
            items[i]["domain"],
            0,
        )
        for k, i in enumerate(sanity)
    ]

    def digest(item):
        return hashlib.sha256(item["context"].encode()).hexdigest()

    seen = {digest(items[i]) for i in sanity}
    by_domain = {domain: [] for domain in LONGBENCH_SLUGS}
    for i, item in enumerate(items):
        if i in sanity or digest(item) in seen or not 80_000 <= len(item["context"]) <= 900_000:
            continue
        if 40_000 <= len(prompt(i)) <= 155_000:
            seen.add(digest(item))
            by_domain[item["domain"]].append((len(prompt(i)), item["_id"], i))
    rng = np.random.default_rng(42)
    for domain in sorted(LONGBENCH_SLUGS):
        candidates = sorted(by_domain[domain])
        for k, fifth in enumerate(np.array_split(np.arange(len(candidates)), 5)):
            _, source, i = candidates[int(rng.choice(fifth))]
            request_id = f"lb2-{LONGBENCH_SLUGS[domain]}-{k:02d}"
            rows.append(_row(request_id, "longbench_v2", "multidomain", source, prompt(i)))
    return rows


def ruler_rows(tokenizer) -> list[dict]:
    return [
        _row(
            rid,
            "ruler_synth",
            "multidomain",
            f"{task}_seed{seed}",
            ruler_prompt(tokenizer, task, target, seed),
        )
        for rid, task, target, seed in RULER
    ]


def build_manifest(tokenizer) -> list[dict]:
    """Select the requests from the datasets and build their rows, in manifest order."""
    return pg19_rows(tokenizer) + longbench_rows(tokenizer) + ruler_rows(tokenizer)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="kvmiss prompts",
        description="Rebuild the request prompts from the pinned datasets and tokenizer.",
    )
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--verify", action="store_true", help="rebuild each prompt and compare its hash"
    )
    action.add_argument(
        "--build", type=Path, metavar="PATH", help="select the requests again and write PATH"
    )
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--request", nargs="+", metavar="ID", help="verify only these requests")
    p.add_argument("--force", action="store_true", help="let --build overwrite PATH")
    args = p.parse_args(argv)
    start = time.perf_counter()
    try:
        for name, (repo, revision) in (
            ("tokenizer", TOKENIZER),
            ("PG-19", PG19),
            ("LongBench-v2", LONGBENCH_V2),
        ):
            print(f"{name}: {repo} @ {revision}")
        if args.build:
            results.check_absent(args.build, force=args.force)
            rows = build_manifest(tokenizer())
            write_manifest(rows, args.build, force=args.force)
            print(f"wrote {len(rows)} requests to {args.build}")
            return 0
        rows = read_manifest(args.manifest)
        if not rows:
            raise ValueError(f"{args.manifest} lists no requests; nothing to verify")
        if args.request:
            unknown = set(args.request) - {r["request_id"] for r in rows}
            if unknown:
                raise ValueError(f"not in {args.manifest}: {', '.join(sorted(unknown))}")
            rows = [r for r in rows if r["request_id"] in args.request]
        problems = verify(tokenizer(), rows)
    except ImportError as e:
        print(f"error: {e}; install with `uv sync --group model-cpu`", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    seconds = time.perf_counter() - start
    print(f"{len(rows) - len(problems)} of {len(rows)} prompt hashes match ({seconds:.0f} s)")
    return 1 if problems else 0
