import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import MINI_ID, payload_equal, write_trace

from kvmiss import traces


def _arrays(d):
    return {n: np.load(d / f"{n}.npy") for n in ("quest", "tokens", "quest_scores")}


def test_fixture_round_trips_through_writer_and_loader(mini_dir, tmp_path):
    meta = json.loads((mini_dir / "meta.json").read_text())
    copy = write_trace(tmp_path / "copy", meta, _arrays(mini_dir))
    assert payload_equal(mini_dir, copy)
    assert (copy / "SHA256SUMS").read_text() == (mini_dir / "SHA256SUMS").read_text()
    a, b = traces.load_streams(mini_dir), traces.load_streams(copy)
    assert a.trace_id == b.trace_id and dict(a.meta) == dict(b.meta)
    for x, y in zip(a.ids + a.offsets, b.ids + b.offsets, strict=True):
        assert np.array_equal(x, y)


def test_unfinished_writer_leaves_no_trace(tmp_path):
    w = traces.Writer(tmp_path / "t")
    w.array("tokens", (4,))
    assert not (tmp_path / "t").exists() and w.tmp.parent == tmp_path
    with pytest.raises(traces.TraceError, match="done"):
        traces.load_streams(tmp_path / "t")


def test_writer_rejects_invalid_traces(tmp_path, mini_dir):
    meta = json.loads((mini_dir / "meta.json").read_text())
    arrays = _arrays(mini_dir)
    with pytest.raises(traces.TraceError, match="unknown trace array"):
        write_trace(tmp_path / "a", meta, arrays | {"oracle": arrays["quest"]})
    with pytest.raises(traces.TraceError, match="needs quest and tokens"):
        write_trace(tmp_path / "b", meta, {"quest": arrays["quest"]})
    with pytest.raises(traces.TraceError, match="tokens"):
        write_trace(tmp_path / "c", meta, arrays | {"tokens": arrays["tokens"][:5]})
    with pytest.raises(traces.TraceError, match="lacks"):
        write_trace(tmp_path / "d", {"prompt_len": 5}, arrays)


def test_token_view_matches_page_expansion(synthetic_dir):
    pages = traces.load_streams(synthetic_dir)
    tokens = pages.tokens([1])
    assert (
        tokens.unit == "tokens"
        and tokens.layers == 1
        and tokens.n_ids == pages.prompt_len + pages.steps
    )
    for t in range(pages.steps):
        kv_len = pages.prompt_len + t
        expect = [p * 16 + j for p in pages.step(1, t) for j in range(16) if p * 16 + j < kv_len]
        assert tokens.step(0, t).tolist() == expect
        assert tokens.newest[t] == kv_len - 1 == expect[-1]
    with pytest.raises(ValueError):
        tokens.tokens()


def test_streams_layout(mini, mini_dir):
    assert (mini.steps, mini.layers, mini.unit, mini.page_size) == (32, 2, "pages", 16)
    assert mini.prompt_len == mini.meta["prompt_len"] == 100064
    assert len(mini.ids) == len(mini.offsets) == 2
    for ids, offsets in zip(mini.ids, mini.offsets, strict=True):
        assert ids.dtype == np.int32 and ids.ndim == 1 and not ids.flags.writeable
        assert offsets.dtype == np.int64 and offsets.shape == (33,)
        assert offsets[0] == 0 and offsets[-1] == len(ids)
    assert mini.newest.dtype == np.int32 and mini.newest.shape == (32,)
    assert mini.newest.tolist() == [(100064 + t - 1) // 16 for t in range(32)]
    assert mini.n_ids == mini.newest[-1] + 1
    # Rank order as recorded, padding stripped, newest page last, no repeats, ids in bounds.
    quest = np.load(mini_dir / "quest.npy")
    for layer in range(2):
        for t in range(32):
            step = mini.step(layer, t)
            assert step.tolist() == [p for p in quest[t, layer, 0] if p >= 0]
            assert step[-1] == mini.newest[t] and len(set(step.tolist())) == len(step)
            assert step.min() >= 0 and step.max() <= mini.newest[t]


def test_trace_id_covers_quest_and_tokens_only(mini, mini_dir, tmp_path):
    payload = (mini_dir / "quest.npy").read_bytes() + (mini_dir / "tokens.npy").read_bytes()
    assert mini.trace_id == hashlib.sha256(payload).hexdigest() == MINI_ID
    bare = tmp_path / "bare"
    shutil.copytree(mini_dir, bare)
    (bare / "quest_scores.npy").unlink()
    assert traces.load_streams(bare).trace_id == MINI_ID
    with pytest.raises(traces.MissingScores):
        traces.load_scores(bare)
    assert (
        traces.scores_id(mini_dir)
        == hashlib.sha256((mini_dir / "quest_scores.npy").read_bytes()).hexdigest()
    )


def test_scores(mini, mini_dir):
    scores = traces.load_scores(mini_dir)
    assert (
        scores.dtype == np.float16 and scores.shape[:2] == (32, 2) and scores.shape[2] >= mini.n_ids
    )
    for t in (0, 31):
        assert np.isfinite(scores[t, :, : mini.newest[t] + 1]).all()
        assert np.isneginf(scores[t, :, mini.newest[t] + 1 :]).all()
    assert traces.load_tokens(mini_dir).dtype == np.int32 and traces.load_tokens(
        mini_dir
    ).shape == (32,)


def test_incomplete_or_corrupt_traces_are_rejected(mini_dir, tmp_path):
    for missing in ("done", "SHA256SUMS", "meta.json", "quest.npy", "tokens.npy"):
        bad = tmp_path / missing
        shutil.copytree(mini_dir, bad)
        (bad / missing).unlink()
        with pytest.raises(traces.TraceError):
            traces.load_streams(bad)
    bad = tmp_path / "corrupt-meta"
    shutil.copytree(mini_dir, bad)
    (bad / "meta.json").write_text("{")  # unreadable, also without verification
    with pytest.raises(traces.TraceError):
        traces.load_streams(bad, verify=False)
    with pytest.raises(traces.TraceError):
        traces.load_streams(tmp_path / "absent")


@pytest.mark.parametrize("loader", [traces.load_streams, traces.load_tokens, traces.load_scores])
def test_every_loader_validates_the_complete_trace(mini_dir, tmp_path, loader):
    def copy(name):
        return Path(shutil.copytree(mini_dir, tmp_path / name))

    loader(mini_dir)
    for name in ("meta.json", "quest.npy", "tokens.npy", "quest_scores.npy"):
        bad = copy(f"flip-{name}")
        data = bytearray((bad / name).read_bytes())
        data[-1] ^= 1
        if name == "meta.json":  # still JSON, another request
            data = (bad / name).read_bytes().replace(b"pg19-dev-00", b"pg19-dev-01")
        (bad / name).write_bytes(bytes(data))
        with pytest.raises(traces.TraceError, match="does not match"):
            loader(bad)
    bad = copy("no-done")
    (bad / traces.DONE).unlink()
    with pytest.raises(traces.TraceError, match="done"):
        loader(bad)
    bad = copy("no-tokens")
    (bad / "tokens.npy").unlink()
    with pytest.raises(traces.TraceError, match="tokens.npy"):
        loader(bad)
    # Structure is checked even with verify=False: one token per step, well-formed streams,
    # scores covering every page.
    bad = copy("short-tokens")
    np.save(bad / "tokens.npy", np.zeros(31, np.int32))
    with pytest.raises(traces.TraceError, match="steps"):
        loader(bad, verify=False)
    bad = copy("bad-stream")
    quest = np.load(bad / "quest.npy")
    quest[5, 0, 0, 0] = quest[5, 0, 0, 1]  # a duplicate page id within a step
    np.save(bad / "quest.npy", quest)
    with pytest.raises(traces.TraceError, match="duplicate"):
        loader(bad, verify=False)
    bad = copy("short-scores")
    np.save(bad / "quest_scores.npy", np.load(bad / "quest_scores.npy")[:, :, :-1])
    with pytest.raises(traces.TraceError, match="quest_scores"):
        loader(bad, verify=False)
    # A page-id-only copy (scores left out) is complete for the streams and the tokens.
    bare = copy("bare")
    (bare / "quest_scores.npy").unlink()
    if loader is traces.load_scores:
        with pytest.raises(traces.MissingScores):
            loader(bare)
    else:
        loader(bare)


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda q, m: q.__setitem__((1, 0, 0, 1), -1), "trailing -1"),
        (lambda q, m: q.__setitem__((1, 0, 0, 0), -2), "trailing -1"),
        (
            lambda q, m: q.__setitem__((1, 0, 0), q[1, 0, 0, ::-1].copy()),
            "newest page must be the last",
        ),
        (lambda q, m: q.__setitem__((1, 0, 0, 0), q[1, 0, 0, 1]), "duplicate"),
        (lambda q, m: q.__setitem__((1, 0, 0, 0), 10**6), "beyond the KV length"),
        (lambda q, m: m.__setitem__("page_size", 32), "page_size"),
        (lambda q, m: m.__setitem__("num_layers", 3), "layers"),
        (lambda q, m: m.pop("prompt_len"), "lacks"),
    ],
)
def test_validation(mini_dir, edit, message):
    meta = json.loads((mini_dir / "meta.json").read_text())
    quest = np.load(mini_dir / "quest.npy")
    traces.build_streams(meta, quest)
    edit(quest, meta)
    with pytest.raises(traces.TraceError, match=message):
        traces.build_streams(meta, quest)


def test_writers_do_not_interfere_and_do_not_overwrite(mini_dir, tmp_path):
    meta = json.loads((mini_dir / "meta.json").read_text())
    arrays = {n: np.load(mini_dir / f"{n}.npy") for n in ("quest", "tokens")}
    first, second = traces.Writer(tmp_path / "t"), traces.Writer(tmp_path / "t")
    assert first.tmp != second.tmp
    for w in (first, second):
        for name, a in arrays.items():
            w.array(name, a.shape)[...] = a
    first.close(meta)
    with pytest.raises(FileExistsError):
        second.close(meta)
    with pytest.raises(FileExistsError):
        write_trace(tmp_path / "t", meta, arrays)
    write_trace(tmp_path / "t", meta, arrays, force=True)


def test_scores_are_finite_exactly_on_existing_pages(mini_dir, tmp_path):
    meta = json.loads((mini_dir / "meta.json").read_text())
    arrays = {n: np.load(mini_dir / f"{n}.npy") for n in ("quest", "tokens", "quest_scores")}
    future = arrays | {"quest_scores": arrays["quest_scores"].copy()}
    future["quest_scores"][0, 0, -1] = 0.5  # a page that does not exist yet at step 0
    short = arrays | {"quest_scores": arrays["quest_scores"][:, :, :-1]}
    for bad in (future, short):
        with pytest.raises(traces.TraceError, match="quest_scores"):
            write_trace(tmp_path / "bad", meta, bad)


def test_recollection_compares_payload_not_meta(mini_dir, tmp_path):
    meta = json.loads((mini_dir / "meta.json").read_text()) | {"timings": {"decode_s": 1.5}}
    arrays = {n: np.load(mini_dir / f"{n}.npy") for n in ("quest", "tokens", "quest_scores")}
    again = write_trace(tmp_path / "again", meta, arrays)
    assert payload_equal(mini_dir, again)
    arrays["tokens"][0] += 1
    assert not payload_equal(mini_dir, write_trace(tmp_path / "other", meta, arrays))


def test_fixture_is_a_small_real_trace_in_production_format(mini_dir, mini):
    files = {p.name: p.stat().st_size for p in mini_dir.iterdir()}
    assert set(files) == {
        "meta.json",
        "quest.npy",
        "tokens.npy",
        "quest_scores.npy",
        "SHA256SUMS",
        "done",
    }
    assert sum(files.values()) <= 1 << 20
    assert np.load(mini_dir / "quest.npy").shape == (32, 2, 1, 128)
    meta = json.loads((mini_dir / "meta.json").read_text())
    assert meta["fixture"] == {"request_id": "pg19-dev-00", "layers": [0, 24], "steps": 32}
