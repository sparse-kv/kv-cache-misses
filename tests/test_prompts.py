"""Prompt construction and the request manifest, offline: a one-id-per-character tokenizer and
in-memory datasets stand in for the pinned ones. `kvmiss prompts --verify` is the network check."""

import hashlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from kvmiss import prompts

BOOK = (
    "The Project Gutenberg EBook of Nothing\n"
    "*** START OF THIS PROJECT GUTENBERG EBOOK NOTHING ***\n"
    "\nProduced by A. Volunteer and the Online Team\n\nCHAPTER I\n\n" + "It was a quiet day. " * 40
)
ITEM = {
    "_id": "item-1",
    "domain": "Single-Document QA",
    "context": "A long report.",
    "question": "What is it?",
    "choice_A": "a report",
    "choice_B": "a poem",
    "choice_C": "a map",
    "choice_D": "a song",
}


class CharTokenizer:
    """One id per character; the chat template has the shape of the real one."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, enable_thinking, return_dict=None
    ):
        assert add_generation_prompt and enable_thinking and len(messages) == 1
        text = f"<user>\n{messages[0]['content']}</user>\n<assistant>\n"
        return self(text).input_ids if tokenize else text


def text_of(ids):
    return "".join(map(chr, ids))


@pytest.fixture
def tok():
    return CharTokenizer()


@pytest.fixture
def offline(monkeypatch, tok):
    """The module's tokenizer and datasets replaced by the tiny in-memory ones."""
    books = {"validation": {"book-1": ("Nothing", BOOK)}, "test": {}}
    monkeypatch.setattr(prompts, "tokenizer", lambda: tok)
    monkeypatch.setattr(prompts, "pg19", lambda split: books[split])
    monkeypatch.setattr(prompts, "longbench_v2", lambda: {ITEM["_id"]: ITEM})


def rows_for(tok):
    return [
        prompts._row(
            "pg19-dev-00",
            "pg19",
            "validation",
            "book-1",
            prompts.pg19_prompt(tok, BOOK, 100),
            "Nothing",
            100,
        ),
        prompts._row(
            "lb2-sdoc-00",
            "longbench_v2",
            "multidomain",
            "item-1",
            prompts.longbench_prompt(tok, ITEM),
        ),
        prompts._row(
            "ruler-vt-64k",
            "ruler_synth",
            "multidomain",
            "var_track_seed1003",
            prompts.ruler_prompt(tok, "var_track", 64_000, 1003),
        ),
    ]


# --- the committed manifest ---------------------------------------------------------------------


def test_manifest_lists_the_69_requests():
    rows = prompts.read_manifest(prompts.MANIFEST)
    assert prompts.COLUMNS == (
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
    assert all(tuple(r) == prompts.COLUMNS for r in rows)
    assert Counter((r["workload"], r["split"]) for r in rows) == {
        ("pg19", "validation"): 10,
        ("pg19", "test"): 20,
        ("longbench", "sanity"): 3,
        ("longbench_v2", "multidomain"): 30,
        ("ruler_synth", "multidomain"): 6,
    }
    assert len({r["request_id"] for r in rows}) == len({r["prompt_sha256"] for r in rows}) == 69
    assert len({r["source"] for r in rows}) == 69
    for r in rows:
        assert r["decode_steps"] == "1024" and int(r["prompt_tokens"]) > 40_000
        assert len(r["prompt_sha256"]) == 64 and int(r["prompt_sha256"], 16) >= 0
        if r["workload"] == "pg19":
            assert (r["passage_tokens"], r["prompt_tokens"]) == ("100000", "100064")
            assert r["request_id"].startswith(("pg19-dev-", "pg19-test-")) and r["title"]
    synthetic = [(r["request_id"], r["source"]) for r in rows if r["workload"] == "ruler_synth"]
    assert synthetic == [(rid, f"{task}_seed{seed}") for rid, task, _, seed in prompts.RULER]


def test_manifest_round_trip_and_no_overwrite(tmp_path, tok):
    rows, path = rows_for(tok), tmp_path / "requests.csv"
    prompts.write_manifest(rows, path)
    assert prompts.read_manifest(path) == rows
    assert path.read_text().splitlines()[0] == ",".join(prompts.COLUMNS)
    with pytest.raises(FileExistsError):
        prompts.write_manifest(rows, path)
    prompts.write_manifest(rows[:1], path, force=True)
    assert prompts.read_manifest(path) == rows[:1]


# --- construction -------------------------------------------------------------------------------


def test_gutenberg_header_and_credit_are_dropped():
    assert prompts.strip_gutenberg_header(BOOK).startswith("CHAPTER I\n\nIt was a quiet day.")
    assert prompts.strip_gutenberg_header("  Plain text.\n\nMore.  ") == "Plain text.\n\nMore."
    late = "x" * 60_000 + "\n*** START OF THIS PROJECT GUTENBERG EBOOK ***\nBody"
    assert prompts.strip_gutenberg_header(late) == late  # only the first 50,000 characters count


def test_pg19_prompt_is_the_instruction_and_an_exact_passage(tok):
    ids = prompts.pg19_prompt(tok, BOOK, 100)
    passage = prompts.strip_gutenberg_header(BOOK)[:100]
    assert text_of(ids) == f"<user>\n{prompts.PG19_INSTRUCTION}\n\n{passage}</user>\n<assistant>\n"
    assert ids == prompts.pg19_prompt(tok, BOOK, 100) and all(type(i) is int for i in ids)
    with pytest.raises(ValueError, match="need 100000"):
        prompts.pg19_prompt(tok, BOOK, 100_000)


def test_longbench_prompt_is_the_whole_item_as_a_question(tok):
    text = text_of(prompts.longbench_prompt(tok, ITEM))
    assert text.startswith("<user>\nPlease read the following text and answer the question below.")
    assert "<text>\nA long report.\n</text>" in text
    assert (
        "question: What is it?\nChoices:\n(A) a report\n(B) a poem\n(C) a map\n(D) a song" in text
    )
    assert text.endswith('"The correct answer is (insert answer here)".</user>\n<assistant>\n')


@pytest.mark.parametrize(
    ("task", "seed", "digest"),
    [
        ("mk_niah", 1001, "6df37fa5671a1636"),
        ("var_track", 1003, "3e5bd06485389316"),
        ("cwe_agg", 1005, "59103eee56f7bfaa"),
    ],
)
def test_synthetic_tasks_are_deterministic(tok, task, seed, digest):
    content = prompts.ruler_content(tok, task, 300_000, seed)
    assert content == prompts.ruler_content(tok, task, 300_000, seed)
    assert content != prompts.ruler_content(tok, task, 300_000, seed + 1)
    # The order of the random draws is part of the definition: a golden hash pins it.
    assert hashlib.sha256(content.encode()).hexdigest()[:16] == digest
    records = content.split("\n</archive>")[0].splitlines()[1:]
    assert content.startswith("<archive>\n[Record 0000] ") and len(records) > 100
    assert [r[:13] for r in records] == [f"[Record {i:04d}]" for i in range(len(records))]
    assert abs(len(content) - 300_000) < 15_000  # sized from the tokenizer, one id per character
    if task == "mk_niah":
        assert content.count("IMPORTANT ARCHIVE KEY") == 8
    elif task == "var_track":
        assert content.count("ASSIGNMENT LOG: Set variable") == 20
        assert all(f"Set variable {c}_4 = {c}_3." in content for c in ("ALPHA", "DELTA"))
    else:
        counts = [content.count(f"[TAG:sig_{w}]") for w in prompts._TAGS]
        assert counts == list(range(34, 14, -2))
    with pytest.raises(ValueError, match="unknown synthetic task"):
        prompts.ruler_content(tok, "other", 300_000, seed)


# --- a row's prompt and its hash ----------------------------------------------------------------


def test_request_prompt_rebuilds_what_the_manifest_row_names(offline, tok):
    for row in rows_for(tok):
        ids = prompts.request_prompt(tok, row)
        assert ids == prompts.request_prompt(tok, row)
        assert prompts.mismatch(ids, row) == ""


def test_hash_mismatch_is_detected(offline, tok):
    ids = [5, 6, 7, 8, 9]  # the hash is over the ids as int32
    digest = hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()
    assert prompts.prompt_sha256(ids) == digest
    pg, lb, synthetic = rows_for(tok)
    with pytest.raises(ValueError, match="token ids differ"):
        prompts.request_prompt(tok, pg | {"prompt_sha256": "0" * 64})
    with pytest.raises(ValueError, match="manifest says 7"):
        prompts.request_prompt(tok, lb | {"prompt_tokens": "7"})
    with pytest.raises(ValueError, match="token ids differ"):  # another seed, same length
        prompts.request_prompt(tok, lb | {"prompt_sha256": pg["prompt_sha256"]})
    for bad, message in (
        (pg | {"source": "book-2"}, "not in PG-19"),
        (lb | {"source": "item-2"}, "not in LongBench-v2"),
        (synthetic | {"source": "var_track_seed9"}, "unknown synthetic task"),
        (pg | {"workload": "other"}, "unknown workload"),
    ):
        with pytest.raises(ValueError, match=message):
            prompts.request_prompt(tok, bad)


def test_verify_reports_every_mismatch_with_its_cause(offline, tok):
    pg, lb, synthetic = rows_for(tok)
    lines = []
    assert prompts.verify(tok, [pg, lb, synthetic], lines.append) == []
    assert [line.split()[0] for line in lines] == ["ok"] * 3
    rows = [pg | {"prompt_sha256": "0" * 64}, lb, synthetic | {"source": "cwe_agg_seed1005"}]
    problems = prompts.verify(tok, rows, lines.append)
    assert [rid for rid, _ in problems] == ["pg19-dev-00", "ruler-vt-64k"]
    assert problems[0][1] == "token count matches, token ids differ"
    assert problems[1][1].endswith(f"tokens, manifest says {synthetic['prompt_tokens']}")
    assert lines[-3].startswith("MISMATCH") and lines[-2].startswith("ok")


def test_cli_verify(offline, tok, tmp_path, capsys):
    rows, path = rows_for(tok), tmp_path / "requests.csv"
    prompts.write_manifest(rows, path)
    assert prompts.main(["--verify", "--manifest", str(path)]) == 0
    out = capsys.readouterr().out
    assert "3 of 3 prompt hashes match" in out
    assert all(revision in out for _, revision in (prompts.TOKENIZER, prompts.PG19))
    rows[1]["prompt_sha256"] = "f" * 64
    prompts.write_manifest(rows, path, force=True)
    assert prompts.main(["--verify", "--manifest", str(path)]) == 1
    assert "2 of 3 prompt hashes match" in capsys.readouterr().out
    assert prompts.main(["--verify", "--manifest", str(path), "--request", "pg19-dev-00"]) == 0
    assert prompts.main(["--verify", "--manifest", str(path), "--request", "nope"]) == 1
    assert prompts.main(["--verify", "--manifest", str(tmp_path / "missing.csv")]) == 1
    capsys.readouterr()
    prompts.write_manifest([], path, force=True)  # header only: not a vacuous pass
    assert prompts.main(["--verify", "--manifest", str(path)]) == 1
    captured = capsys.readouterr()
    assert "lists no requests" in captured.err and "prompt hashes match" not in captured.out
    with pytest.raises(SystemExit):
        prompts.main([])


# --- selection ----------------------------------------------------------------------------------


def test_sample_is_seeded_and_ignores_input_order():
    ids = [f"book-{i}" for i in range(30)]
    assert prompts.sample(ids, 5) == prompts.sample(ids[::-1], 5)
    assert prompts.sample(ids, 5) != prompts.sample(ids, 5, seed=1)
    assert len(set(prompts.sample(ids, 30))) == 30


def test_pg19_selection(monkeypatch, tok):
    def books(n):
        return {f"book-{i:02d}": (f"Title {i}", f"Book {i}. " * (4 + i)) for i in range(n)}

    splits = {"validation": books(16), "test": books(30)}
    monkeypatch.setattr(prompts, "pg19", lambda split: splits[split])
    rows = prompts.pg19_rows(tok, passage_tokens=60)
    assert rows == prompts.pg19_rows(tok, passage_tokens=60)
    assert [r["request_id"] for r in rows] == [f"pg19-dev-{i:02d}" for i in range(10)] + [
        f"pg19-test-{i:02d}" for i in range(20)
    ]
    for split in splits:
        sources = [r["source"] for r in rows if r["split"] == split]
        assert len(set(sources)) == len(sources)
        assert all(len(prompts.book_ids(tok, splits[split][s][1])) >= 60 for s in sources)
    assert all(r["passage_tokens"] == "60" and r["title"].startswith("Title") for r in rows)
    for row in rows[:3]:
        prompts.request_prompt(tok, row)  # raises unless the row's length and hash match


def test_new_domain_selection(monkeypatch, tok):
    items = {}
    for d, domain in enumerate(prompts.LONGBENCH_SLUGS):
        for k in range(8):
            context = chr(ord("a") + d) * (80_000 + 5_000 * k)
            items[f"{d}{k}"] = ITEM | {"_id": f"{d}{k}", "domain": domain, "context": context}
    items["99"] = items["00"] | {"_id": "99"}  # a repeated context is used once
    items["98"] = items["00"] | {"_id": "98", "context": "z" * 200_000}  # too long
    monkeypatch.setattr(prompts, "longbench_v2", lambda: items)
    rows = prompts.longbench_rows(tok)
    assert rows == prompts.longbench_rows(tok)
    assert len(rows) == 30 and {r["split"] for r in rows} == {"multidomain"}  # no sanity item fits
    slugs = [prompts.LONGBENCH_SLUGS[d] for d in sorted(prompts.LONGBENCH_SLUGS)]
    assert [r["request_id"] for r in rows] == [f"lb2-{s}-{k:02d}" for s in slugs for k in range(5)]
    assert len({items[r["source"]]["context"] for r in rows}) == 30
    assert not {"98", "99"} & {r["source"] for r in rows}
    for start in range(0, 30, 5):  # one per fifth of the domain, shortest first
        lengths = [int(r["prompt_tokens"]) for r in rows[start : start + 5]]
        assert lengths == sorted(lengths) and len(set(lengths)) == 5
