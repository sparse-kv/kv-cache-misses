"""The Quest hook against dense reference computations, on the tiny random model (CPU)."""

import math

import numpy as np
import pytest
from conftest import check_record, check_selection

from kvmiss import collect, quest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytestmark = pytest.mark.model

BUDGET, PAGE = 64, 16


class Spy(quest.Quest):
    """Quest that keeps every call's inputs and selection."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def select(self, layer_idx, query, key):
        tokens = super().select(layer_idx, query, key)
        self.calls.append((layer_idx, query.clone(), key.clone(), tokens))
        return tokens


class Keep:
    def __init__(self):
        self.records = []

    def record(self, layer_idx, **tensors):
        self.records.append((layer_idx, tensors))


def reference_scores(query, key, page_size=PAGE):
    """Page scores straight from the definition, in float64 and without any caching: for every
    query head and page, `sum_d max(q_d * max_page k_d, q_d * min_page k_d)` over the keys of
    the head's KV group, summed over heads."""
    q = query[0, :, 0].double().numpy()
    k = key[0].double().numpy()
    group = len(q) // len(k)
    pages = -(-k.shape[1] // page_size)
    scores = np.zeros(pages)
    for head in range(len(q)):
        for page in range(pages):
            keys = k[head // group, page * page_size : (page + 1) * page_size]
            scores[page] += np.maximum(q[head] * keys.max(0), q[head] * keys.min(0)).sum()
    return scores


def test_selection_equals_a_dense_reference(tiny_model, tiny_tokenizer, tiny_prompt):
    model, steps = tiny_model(), 24
    keep = Keep()
    spy = Spy(BUDGET, PAGE, keep)
    collect.decode(model, tiny_tokenizer, tiny_prompt(100), steps, spy)
    assert [c[0] for c in spy.calls] == [0, 1] * steps  # once per layer and decode step
    assert len(keep.records) == len(spy.calls)
    for call, ((layer, query, key, tokens), (_, payload)) in enumerate(
        zip(spy.calls, keep.records, strict=True)
    ):
        kv_len = 100 + call // 2
        assert layer == call % 2
        assert query.shape == (1, 8, 1, 16) and key.shape == (1, 2, kv_len, 16)
        check_selection(tokens, kv_len=kv_len, n_pages=BUDGET // PAGE)
        check_record(payload, kv_len=kv_len, n_pages=BUDGET // PAGE)
        pages = payload["quest"][0]
        assert torch.equal(tokens, quest.pages_to_tokens(pages, PAGE, kv_len))
        ref = reference_scores(query, key)
        np.testing.assert_allclose(
            payload["quest_scores"].numpy() * 8 * math.sqrt(16), ref, rtol=1e-4, atol=1e-4
        )
        chosen, newest = pages[:-1].numpy(), len(ref) - 1
        assert pages[-1] == newest and len(chosen) == BUDGET // PAGE - 1
        left_out = np.setdiff1d(np.arange(newest), chosen)
        tol = 1e-4 * np.abs(ref).max()
        assert ref[chosen].min() >= ref[left_out].max() - tol  # the best earlier pages
        assert (np.diff(ref[chosen]) <= tol).all()  # best first


def test_cached_bounds_equal_fresh_bounds():
    generator = torch.Generator().manual_seed(3)
    query = torch.randn(1, 8, 1, 16, generator=generator)
    key = torch.randn(1, 2, 150, 16, generator=generator)
    cached = quest.Quest(BUDGET, PAGE)
    for kv_len in (97, 111, 112, 113, 150):  # growing cache, as during a decode
        tokens = cached.select(0, query, key[:, :, :kv_len])
        assert torch.equal(tokens, quest.Quest(BUDGET, PAGE).select(0, query, key[:, :, :kv_len]))
    cached.reset()
    assert cached.bounds == {}
    # Recording changes nothing, and a cache that fits is decoded densely.
    recorded = quest.Quest(BUDGET, PAGE, Keep())
    assert torch.equal(recorded.select(0, query, key), cached.select(0, query, key))
    assert quest.Quest(BUDGET, PAGE).select(0, query, key[:, :, :BUDGET]) is None


def test_sparse_attention_is_exact_attention_over_the_selection():
    generator = torch.Generator().manual_seed(4)
    query = torch.randn(1, 8, 1, 16, generator=generator)
    key, value = torch.randn(2, 1, 2, 120, 16, generator=generator)
    selected = quest.pages_to_tokens(torch.tensor([5, 0, 2, 7]), PAGE, 120)
    out = quest.sparse_attention(query, key, value, 16**-0.5, selected)
    mask = torch.zeros(120, dtype=torch.bool)
    mask[selected] = True
    dense = torch.nn.functional.scaled_dot_product_attention(
        query,
        key.repeat_interleave(4, 1),
        value.repeat_interleave(4, 1),
        attn_mask=mask[None, None, None],
    )  # [1, heads, 1, head_dim]
    assert out.shape == (1, 1, 8, 16)
    assert torch.allclose(out, dense.transpose(1, 2), atol=1e-5)


def test_hook_changes_decode_steps_only(tiny_model, tiny_tokenizer, tiny_prompt):
    model, prompt = tiny_model(), tiny_prompt(100)
    with torch.no_grad():
        native = model(torch.tensor([prompt])).logits  # transformers' own attention
    spy = Spy(BUDGET, PAGE)
    quest.install(model, spy)
    with torch.no_grad():
        prefill = model(torch.tensor([prompt])).logits
        assert spy.calls == []  # more than one query position: dense
        assert torch.allclose(prefill, native, atol=1e-4)
        quest.install(model, None)
        assert torch.equal(prefill, model(torch.tensor([prompt])).logits)
    sparse, _ = collect.decode(model, tiny_tokenizer, prompt, 24, quest.Quest(BUDGET, PAGE))
    dense, _ = collect.decode(model, tiny_tokenizer, prompt, 24, None)
    assert sparse != dense  # on this model the selection matters


def test_helpers():
    scores = torch.tensor([[0.1, 0.9, 0.9, 0.3, 0.0], [0.5, 0.4, 0.3, 0.2, 9.0]])
    assert quest.top_with_newest(scores, 3).tolist() == [[1, 2, 4], [0, 1, 4]]
    assert quest.top_with_newest(scores[0], 7).tolist() == [1, 2, 3, 0, 4, -1, -1]
    assert quest.top_with_newest(scores, 3).dtype == torch.int64
    assert quest.pages_to_tokens(torch.tensor([1, 0, -1]), 4, 6).tolist() == [4, 5, 0, 1, 2, 3]
    q = torch.tensor([[1.0, -2.0]])
    kmax, kmin = torch.tensor([[3.0, 5.0]]), torch.tensor([[-1.0, 4.0]])
    assert quest.quest_bounds(q, kmax, kmin).tolist() == [[3.0 - 8.0]]
