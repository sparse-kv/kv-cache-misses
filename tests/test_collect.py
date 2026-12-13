"""Collection on the tiny random model (CPU): valid, reproducible traces and the CLI path."""

import json
import re

import numpy as np
import pytest
from conftest import check_record, payload_equal

from kvmiss import collect, prompts, quest, traces

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytestmark = pytest.mark.model

ROW = {"request_id": "tiny-00", "workload": "pg19", "decode_steps": "12"}


@pytest.fixture
def tiny(tiny_model, tiny_tokenizer, tiny_spec):
    return tiny_model(), tiny_tokenizer, tiny_spec


def test_collected_trace_loads_verified(tiny, tiny_prompt, tmp_path):
    prompt = tiny_prompt(100)
    path = collect.collect(*tiny, ROW, prompt, 12, tmp_path / "tiny-00", budget=64)
    streams = traces.load_streams(path, verify=True)
    assert (streams.steps, streams.layers, streams.prompt_len) == (12, 2, 100)
    assert sorted(p.name for p in path.iterdir()) == [
        "SHA256SUMS",
        "done",
        "meta.json",
        "quest.npy",
        "quest_scores.npy",
        "tokens.npy",
    ]
    tokens = traces.load_tokens(path)
    assert tokens.min() >= 0 and tiny[1].eos_token_id not in tokens
    scores = traces.load_scores(path)
    assert scores.shape == (12, 2, 7)  # one score per page of the longest cache, no more
    quest_ids = np.load(path / "quest.npy")
    for t in range(12):  # the stored ids are the best-scoring earlier pages, then the newest
        for layer in range(2):
            n = -(-(100 + t) // 16)
            stored = torch.from_numpy(np.asarray(scores[t, layer, :n], np.float32))
            best = quest.top_with_newest(stored, 4)[:-1].tolist()
            ids = quest_ids[t, layer, 0]
            assert ids[-1] == n - 1
            assert sorted(stored[ids[:-1]].tolist()) == sorted(stored[best].tolist())
            payload = {"quest": ids[None].astype(np.int64), "quest_scores": stored.numpy()}
            check_record(payload, kv_len=100 + t, n_pages=4)  # a valid recorder payload
    # The collector decodes with `decode`; a selector that keeps every page is dense decoding.
    model, tokenizer, _ = tiny
    sparse, timings = collect.decode(model, tokenizer, prompt, 12, quest.Quest(64, 16))
    assert sparse == tokens.tolist() and set(timings) >= {"prefill_s", "decode_s"}
    seen = []
    dense, _ = collect.decode(model, tokenizer, prompt, 12, None, on_step=seen.append)
    full, _ = collect.decode(model, tokenizer, prompt, 12, quest.Quest(2048, 16))
    assert dense == full and seen == list(range(12)) and all(type(i) is int for i in dense)
    meta = json.loads((path / "meta.json").read_text())
    assert meta["request_id"] == "tiny-00" and meta["workload"] == "pg19"
    assert (meta["budget"], meta["decode_steps"], meta["dtype"]) == (64, 12, "float32")
    assert meta["decoding"] == "quest" and set(meta["timings"]) == {"prefill_s", "decode_s"}
    assert set(meta["environment"]) <= {"torch", "transformers", "cuda", "gpus", "sdpa_backends"}


def test_two_collections_have_identical_payloads(tiny_model, tiny_tokenizer, tiny_spec, tmp_path):
    generator = torch.Generator().manual_seed(7)
    prompt = torch.randint(4, 97, (150,), generator=generator).tolist()
    paths = [
        collect.collect(tiny_model(), tiny_tokenizer, tiny_spec, ROW, prompt, 12, tmp_path / name)
        for name in ("a", "b")
    ]  # budget 2048: every page fits, the trace lists them all
    assert payload_equal(*paths)
    for name in ("quest.npy", "tokens.npy", "quest_scores.npy"):
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
    assert traces.load_streams(paths[0]).trace_id == traces.load_streams(paths[1]).trace_id
    model = tiny_model()
    sparse = [
        collect.collect(model, tiny_tokenizer, tiny_spec, ROW, prompt, 12, tmp_path / name, 64)
        for name in ("c", "d")
    ]  # the same model object twice: no state survives a collection
    assert payload_equal(*sparse) and not payload_equal(paths[0], sparse[0])
    assert np.load(sparse[0] / "quest.npy").shape == (12, 2, 1, 4)


def test_prefill_chunking_does_not_change_the_trace(tiny, tiny_prompt, tmp_path):
    prompt = tiny_prompt(100)
    whole = collect.collect(*tiny, ROW, prompt, 6, tmp_path / "whole", budget=64)
    chunked = collect.collect(*tiny, ROW, prompt, 6, tmp_path / "chunked", 64, 16, 33)
    assert np.array_equal(np.load(whole / "quest.npy"), np.load(chunked / "quest.npy"))
    assert np.array_equal(traces.load_tokens(whole), traces.load_tokens(chunked))


def test_a_finished_trace_is_not_overwritten(tiny, tiny_prompt, tmp_path):
    prompt = tiny_prompt(40)
    collect.collect(*tiny, ROW, prompt, 2, tmp_path / "t", budget=64)
    with pytest.raises(FileExistsError):
        collect.collect(*tiny, ROW, prompt, 2, tmp_path / "t", budget=64)


def test_run_and_cli(tiny, tiny_prompt, tmp_path, monkeypatch, capsys):
    """`kvmiss collect` from manifest row to trace, with the model and the prompt stubbed."""
    prompt = tiny_prompt(40)
    row = dict(ROW, prompt_tokens="40", prompt_sha256=prompts.prompt_sha256(prompt))
    loaded = []
    monkeypatch.setattr(prompts, "read_manifest", lambda path=None: [row])
    monkeypatch.setattr(
        prompts, "request_row", lambda r, path=None: row if r == row["request_id"] else None
    )
    # The prompt is built with the manifest's tokenizer, not with the decoding model's.
    monkeypatch.setattr(prompts, "tokenizer", lambda: "manifest")

    def built(tok, r):
        assert tok == "manifest"  # the manifest's tokenizer, not the decoding model's
        return prompt

    monkeypatch.setattr(prompts, "request_prompt", built)
    monkeypatch.setattr(collect, "load_model", lambda name: loaded.append(name) or tiny)
    out = tmp_path / "traces"
    path = collect.run("tiny-00", traces_dir=out, steps=3)
    assert path == out / "tiny-00" and traces.load_streams(path).steps == 3
    assert loaded == [collect.DEFAULT]
    with pytest.raises(ValueError, match="not in"):
        collect.run("missing", traces_dir=out)
    with pytest.raises(FileExistsError):
        collect.run("tiny-00", traces_dir=out)
    assert traces.load_streams(collect.run("tiny-00", traces_dir=out, force=True)).steps == 12

    argv = ["--traces", str(out), "--model", "qwen3-0.6b"]
    assert collect.main(argv) == 0  # every manifest row; the finished one is skipped
    assert "already collected" in capsys.readouterr().err
    assert collect.main([*argv, "--request", "tiny-00", "--steps", "2", "--force"]) == 0
    assert capsys.readouterr().out.strip() == str(out / "tiny-00")
    assert traces.load_streams(out / "tiny-00").steps == 2 and loaded[-1] == "qwen3-0.6b"
    assert collect.main([*argv, "--request", "missing"]) == 1


def test_registry_is_pinned(tiny_model):
    assert next(iter(collect.REGISTRY)) == collect.DEFAULT == "qwen3-30b-a3b"
    for hf_id, revision in collect.REGISTRY.values():
        assert hf_id.startswith("Qwen/Qwen3-") and re.fullmatch(r"[0-9a-f]{40}", revision)
    spec = collect.spec_from_config("qwen3-0.6b", tiny_model().config)
    assert (spec.num_layers, spec.num_kv_heads, spec.head_dim) == (2, 2, 16)
    assert spec.revision == collect.REGISTRY["qwen3-0.6b"][1]
    with pytest.raises(ValueError, match="unknown model"):
        collect.load_model("gpt-2")


def test_determinism_settings():
    assert collect.set_determinism() == {
        "allow_tf32": False,
        "float32_matmul_precision": "highest",
    }
    assert torch.get_float32_matmul_precision() == "highest"
    assert [b.name for b in collect.sdpa_backends(torch.device("cpu"))] == ["MATH"]
    assert [b.name for b in collect.sdpa_backends(torch.device("cuda"))] == ["EFFICIENT_ATTENTION"]
