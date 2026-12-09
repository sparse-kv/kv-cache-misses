"""The Quest page selector and the attention hook that applies it inside transformers.

The hook is a custom attention function. Per layer and forward pass it receives the query after
normalisation and position encoding, `[1, heads, q_len, head_dim]`, and every cached key and
value, `[1, kv_heads, kv_len, head_dim]`. A single-token decode step (`q_len == 1`) goes through
the installed selector; prefill is always dense. Batch size is 1.

The collector and the full-model arms of blocks 3-model, 4 and 4-heldout build on these names and
shapes. torch and transformers are imported only when the functions run.
"""

import math

ATTN_NAME = "kvmiss"

_selector = None


def top_with_newest(scores, n: int):
    """Indices of the `n - 1` best of `scores[..., :-1]` (best first, ties to the lower index)
    followed by the last index; padded with -1 to length `n`. int64 `[..., n]`."""
    import torch

    order = torch.sort(scores[..., :-1], dim=-1, descending=True, stable=True).indices[..., : n - 1]
    lead = scores.shape[:-1]
    newest = order.new_full((*lead, 1), scores.shape[-1] - 1)
    padding = order.new_full((*lead, n - order.shape[-1] - 1), -1)
    return torch.cat([order, newest, padding], dim=-1)


def pages_to_tokens(pages, page_size: int, kv_len: int):
    """Page ids `[n]` (-1 padded) to their token indices below `kv_len`, int64: page order
    kept, ascending inside a page."""
    import torch

    pages = pages[pages >= 0]
    tokens = (pages[:, None] * page_size + torch.arange(page_size, device=pages.device)).flatten()
    return tokens[tokens < kv_len]


def quest_bounds(q, kmax, kmin):
    """The Quest upper bound on a head's attention logits inside a page,
    `sum_d max(q_d * kmax_d, q_d * kmin_d)`: `q` `[..., G, D]` and the elementwise key
    maximum and minimum per page `[..., P, D]` give `[..., G, P]`."""
    return q.clamp(min=0) @ kmax.transpose(-1, -2) + q.clamp(max=0) @ kmin.transpose(-1, -2)


class Quest:
    """Selects, per layer and decode step, the `n_pages - 1` best-scoring earlier pages plus the
    page of the newest token (`n_pages = budget // page_size`). A page's score is the sum over
    query heads of the per-head Quest bound on its keys.

    Attributes `budget`, `page_size`, `n_pages`, `recorder`. `recorder`, if given, has a
    method `record(layer_idx, quest=..., quest_scores=..., ...)`, called once per layer and step
    with `quest` (int64 `[1, n_pages]`: the selected pages best first, the newest page, then `-1`)
    and `quest_scores` (the score of every page in the cache); it never changes the selection.
    Subclasses may override `select` and call the parent's."""

    def __init__(self, budget: int = 2048, page_size: int = 16, recorder=None):
        self.budget = budget
        self.page_size = page_size
        self.n_pages = budget // page_size
        self.recorder = recorder
        self.bounds = {}  # layer -> (kmax, kmin) of its full pages

    def reset(self) -> None:
        """Forget the cached per-page key bounds; call before decoding a new request."""
        self.bounds.clear()

    def page_bounds(self, layer_idx: int, key):
        """Elementwise maximum and minimum of the keys of every page, float32
        `[kv_heads, pages, head_dim]` each. Full pages are computed once and cached (the cache
        only grows during a decode); the partial last page is recomputed."""
        import torch

        ps = self.page_size
        k = key[0]
        kv_len = k.shape[1]
        n_full = kv_len // ps
        empty = k.new_empty(k.shape[0], 0, k.shape[2]).float()
        kmax, kmin = self.bounds.get(layer_idx, (empty, empty))
        done = kmax.shape[1]
        if n_full > done:
            block = k[:, done * ps : n_full * ps].float().unflatten(1, (n_full - done, ps))
            kmax = torch.cat([kmax, block.amax(2)], 1)
            kmin = torch.cat([kmin, block.amin(2)], 1)
            self.bounds[layer_idx] = (kmax, kmin)
        if kv_len % ps:
            tail = k[:, n_full * ps :].float()
            kmax = torch.cat([kmax, tail.amax(1, keepdim=True)], 1)
            kmin = torch.cat([kmin, tail.amin(1, keepdim=True)], 1)
        return kmax, kmin

    def select(self, layer_idx: int, query, key):
        """Called by the attention hook once per layer and decode step: `query` is
        `[1, heads, 1, head_dim]`, `key` is `[1, kv_heads, kv_len, head_dim]`. Returns the
        selected pages' token indices (int64 `[n]`: whole pages, the newest page last), or `None`
        for dense attention when the cache has no more than `n_pages` pages."""
        kv_heads, kv_len = key.shape[1], key.shape[2]
        q = query[0, :, 0].float().unflatten(0, (kv_heads, -1))  # [kv_heads, group, head_dim]
        kmax, kmin = self.page_bounds(layer_idx, key)
        score = quest_bounds(q, kmax, kmin).sum((0, 1))  # [pages]
        pages = top_with_newest(score, self.n_pages)
        if self.recorder is not None:
            # Stored scores are per query head and on the scale of attention logits.
            scale = q.shape[0] * q.shape[1] * math.sqrt(q.shape[2])
            self.recorder.record(layer_idx, quest=pages[None], quest_scores=score / scale)
        if len(score) <= self.n_pages:
            return None  # every page is selected: the same as dense attention
        return pages_to_tokens(pages, self.page_size, kv_len)


def sparse_attention(query, key, value, scaling: float, selected):
    """Exact softmax attention of one query position over the tokens `selected` `[n]`, the same
    for every head, in float32. Returns `[1, 1, heads, head_dim]` in the query's dtype."""
    import torch

    kv_heads = key.shape[1]
    q = query[0, :, 0].float().unflatten(0, (kv_heads, -1))
    k = key[0][:, selected].float()
    v = value[0][:, selected].float()
    attn = torch.softmax((q @ k.transpose(-1, -2)) * scaling, -1)
    return (attn @ v).flatten(0, 1)[None, None].to(query.dtype)


def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """The attention function registered with transformers under `ATTN_NAME`."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    selected = None
    if _selector is not None and query.shape[2] == 1:
        selected = _selector.select(module.layer_idx, query, key)
    if selected is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    return sparse_attention(query, key, value, scaling, selected), None


def install(model, selector) -> None:
    """Route the model's single-token decode steps through `selector.select`, with exact
    softmax attention over the tokens it returns; prefill (more than one query position) is
    always dense. `None` restores dense attention. One selector is installed per process."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    global _selector
    _selector = selector
    AttentionInterface.register(ATTN_NAME, attention)
    AttentionMaskInterface.register(ATTN_NAME, sdpa_mask)
    model.set_attn_implementation(ATTN_NAME)
