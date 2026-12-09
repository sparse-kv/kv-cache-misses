"""The full-model arms: teacher-forced, with the change in next-token NLL.

Block `3-model` is skipping (block 3) with the full model, on the held-out books. Block `4` is
sticky selection, also called cache-aware selection, on the development books, where its bonus
was chosen; it holds skipping arms and arms that evict by block 1b's learned priority of the same
runs for comparison, and an arm may combine all three. Block `4-heldout` runs the arms frozen
from it (`skipping.FROZEN_STICKY`) on the held-out books, with block 1b's weights fitted on
every dev book.

The reference is the unmodified arm's own greedy continuation, decoded in the same run. The
unmodified arm (Quest, no skipping, no bonus) decodes greedily from the prompt; every other arm
is fed the prompt and those tokens. Teacher forcing fixes the input tokens only; each arm has its
own queries, hidden states, Quest selections, key and value suffix, page bounds, virtual cache
and quota.

The selection is `quest.Quest.select`. With no skipping and no bonus the model attends to what
Quest returned, so the unmodified arm is the collector's decode step. With skipping, the tokens
of the skipped pages are left out before the softmax, which renormalises attention over the
tokens that remain.

Sticky selection changes the selection itself: before Quest's best `n_pages - 1` earlier pages
are taken, every page that is entirely in the arm's cache gets a bonus on its score, `bonus`
times the standard deviation of the step's scores of the earlier pages (of all of them: the
population standard deviation). A cached page that scores nearly as well as a missing one is
then selected in its place, and nothing is fetched for it; only cached pages enter. The model
still attends to a full selection. The pages Quest chose that stay selected keep Quest's order,
the pages that entered follow by score, the newest page is last: when no page enters, the arm
attends to exactly what Quest returned.

Learned eviction ranks a layer's cache before each step by block 1b's priority
(`learned.Features` of the arm's own scores and selections, the weights fitted without the book):
the lowest priority goes first, as in block 1b's replay. It changes which pages stay cached,
never what the model attends to, so an arm that only evicts this way must reproduce the
unmodified arm's output exactly; `evaluate` checks that.

The model keeps its whole KV cache on the GPU. The cache of `skipping.State` is a model of
what a host-offloaded cache would have fetched: traffic here is modelled, not measured.

`kvmiss skip-eval [--block 4|4-heldout]` (by default on the held-out books, and on the dev books
for `4`) writes `out/replay/<block>/<request>.json` (one row per arm with `nll_sum`, `steps` and
the modelled traffic; blocks 4 and 4-heldout add `top1_agree`, the steps whose greedy token is
the reference, and `swapped_pages`, the pages the bonus put in place of Quest's), its sidecar,
and `<request>.steps.npz` with the per-step NLL, greedy token and swapped pages of every arm.
"""

import time
from pathlib import Path

import numpy as np

from kvmiss import accounting, cli, collect, prompts, quest, results, traces
from kvmiss.replay import learned, skipping

DEVELOPMENT = "validation"  # the manifest's `split` of the dev requests
BLOCKS = ("3-model", "4", "4-heldout")
SPLITS = {"3-model": "test", "4": DEVELOPMENT, "4-heldout": "test"}  # a block's default books


def default_arms(block: str, config: dict = skipping.FROZEN) -> list[str]:
    """A block's arms besides `lru`: the frozen pair for `3-model`, `skipping.BLOCK_4` for `4`,
    `skipping.FROZEN_STICKY` for `4-heldout`."""
    if block == "3-model":
        return [config["score_rule"], config["random_rule"]]
    if block == "4-heldout":
        return list(skipping.FROZEN_STICKY)
    return [name for names in skipping.BLOCK_4.values() for name in names]


class _Last:
    """The recorder of an arm's `Quest`: keeps the pages and page scores of the last selection
    and nothing else. It is a separate object, not the selector: a selector that referred to
    itself would keep its page bounds and the model's KV cache alive until Python's cycle
    collector ran, and the next request's prefill would not fit beside them."""

    pages = scores = None

    def record(self, layer_idx: int, **tensors) -> None:
        self.pages, self.scores = tensors["quest"][0], tensors["quest_scores"]


class SkipQuest:
    """A selector with the signature of `quest.Quest.select`: Quest, with the rule's bonus for
    cached pages, whose selection passes through a `skipping.State` before attention.

    The bonus and the skip decision are taken from the ordered pages and the scores Quest reports
    to its recorder, the state's residency before service and its quota: neither keys nor values
    of the selected tokens are read by them; so is the learned priority, from those scores and
    the arm's own selections, with `weights` `[layers, F + 1]` (block 1b's fit). `selected[step,
    layer]` keeps this arm's own selections, `swapped[step, layer]` the number of pages the bonus
    put in.
    """

    def __init__(
        self,
        state: skipping.State,
        budget: int = skipping.QUEST_BUDGET,
        page_size: int = traces.PAGE_SIZE,
        steps: int = 0,
        weights: np.ndarray | None = None,
    ):
        if state.rule.evict and np.shape(weights) != (state.layers, len(learned.FEATURES) + 1):
            raise ValueError(f"{state.rule.name}: needs learned weights for {state.layers} layers")
        self.weights = weights
        self.features = [learned.Features() for _ in range(state.layers)]
        self._last = _Last()
        self.quest = quest.Quest(budget, page_size, self._last)
        self.state, self.page_size, self.n_pages = state, page_size, budget // page_size
        self.step_index = 0
        self.selected = np.full((steps, state.layers, self.n_pages), -1, np.int32)
        self.swapped = np.zeros((steps, state.layers), np.int32)

    def reset(self) -> None:
        """Drop every tensor this selector holds: Quest's page bounds and the last selection."""
        self.quest.reset()
        self._last.pages = self._last.scores = None

    def sticky(self, layer_idx: int, own):
        """Quest's selection `own` (`n_pages` pages, the newest last) under the rule's bonus,
        and the number of pages that entered it. A page is cached when none of its tokens is
        missing from this layer's cache, so selecting it fetches nothing; only cached pages
        enter."""
        import torch

        score, ps = self._last.scores, self.page_size
        earlier = score[:-1]
        slots = self.state.tok2slot[layer_idx, : len(earlier) * ps]
        cached = torch.from_numpy((slots.reshape(-1, ps) >= 0).all(1)).to(score.device)
        if not cached.any():
            return own, 0
        # The candidates are Quest's own pages and the cached ones. The recorded scores are
        # Quest's divided by a scale, which can tie pages Quest told apart: a missing page outside
        # Quest's selection is no candidate, so a tie cannot bring it in.
        bonus = self.state.rule.bonus * float(earlier.std(correction=0))
        if not bonus:  # every score is the same
            return own, 0
        lifted = torch.full_like(score, -torch.inf, dtype=torch.float64)  # keeps every lead
        lifted[own] = score[own].double()
        lifted[:-1] = torch.where(cached, earlier.double() + bonus, lifted[:-1])
        chosen = quest.top_with_newest(lifted, self.n_pages)[:-1]
        new = chosen[~torch.isin(chosen, own)]
        if not len(new):
            return own, 0
        new = new.sort().values  # then by score, best first, ties to the lower page
        new = new[torch.sort(earlier[new], descending=True, stable=True).indices]
        kept = own[:-1][torch.isin(own[:-1], chosen)]
        return torch.cat([kept, new, own[-1:]]), len(new)

    def evict(self, layer_idx: int, pages: np.ndarray) -> None:
        """Rank the layer's cache by the learned priority of this step, from the scores rounded
        as a trace stores them, then take the step's selection `pages` into the features."""
        scores = self._last.scores.cpu().numpy().astype(traces.ARRAYS["quest_scores"])
        feats = self.features[layer_idx].step(scores)
        exists = np.ones(len(scores), bool)
        self.state.rank(layer_idx, learned.priority(feats, exists, self.weights[layer_idx]))
        self.features[layer_idx].selected(pages)

    def select(self, layer_idx: int, query, key):
        """The tokens of the selection under the bonus, without those of the skipped pages;
        what Quest returned (`None` when every page fits) when the bonus moved no page and
        nothing is skipped."""
        import torch

        tokens = self.quest.select(layer_idx, query, key)
        kv_len, step = key.shape[2], self.step_index
        valid, moved = torch.as_tensor(self._last.pages), 0
        if self.state.rule.bonus and tokens is not None:  # `None`: every page is selected
            valid, moved = self.sticky(layer_idx, valid)
        valid = valid[valid >= 0]
        pages = valid.cpu().numpy().astype(np.int32)
        if self.state.rule.evict:
            self.evict(layer_idx, pages)
        omit = self.state.step(layer_idx, step, pages, kv_len)
        if step < len(self.selected):
            self.selected[step, layer_idx, : len(pages)] = pages
            self.swapped[step, layer_idx] = moved
        if moved or omit.any():
            keep = torch.from_numpy(~omit).to(valid.device)
            tokens = quest.pages_to_tokens(valid[keep], self.page_size, kv_len)
        return tokens


def prefix_checksum(cache) -> list[int]:
    """An exact integer checksum of every layer's cached keys and values (their bytes read as
    int16), to show that no arm changed the prefix the arms share."""
    import torch

    sums = []
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            words = tensor.contiguous().view(torch.int16)
            sums.append(int(words.sum(dtype=torch.int64).item()) ^ (int(tensor.shape[-2]) << 48))
    return sums


def run_arm(
    model,
    tokenizer,
    cache,
    prompt_ids: list[int],
    steps: int,
    selector: SkipQuest,
    reference: np.ndarray | None = None,
) -> dict:
    """Decode `steps` tokens with `selector` installed, on top of a cache that holds
    `prompt_ids[:-1]`: feed `prompt_ids[-1]`, then at each step the reference token, or with no
    `reference` the arm's own greedy token. The greedy token (`top1`) is the argmax after the
    collector's end-of-sequence suppression; `nll` is that of the reference token (without
    `reference`: of `top1`) from raw logits. The cache is cropped back to its prefix before
    returning."""
    import torch

    device = model.get_input_embeddings().weight.device
    banned = collect.eos_ids(model, tokenizer)
    prefix = cache.get_seq_length()
    if prefix != len(prompt_ids) - 1:
        raise ValueError(f"the cache holds {prefix} tokens, the prompt needs {len(prompt_ids) - 1}")
    selector.reset()
    selector.step_index = 0
    quest.install(model, selector)
    nll = np.zeros(steps, np.float64)
    top1 = np.zeros(steps, np.int32)
    token = prompt_ids[-1]
    start = time.time()
    try:
        with torch.no_grad(), torch.nn.attention.sdpa_kernel(collect.sdpa_backends(device)):
            for step in range(steps):
                logits = model(
                    input_ids=torch.tensor([[token]], device=device),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[0, -1]
                logp = torch.log_softmax(logits.float(), -1)  # raw logits, before suppression
                logits[banned] = -torch.inf
                top1[step] = logits.argmax().item()
                token = int(top1[step] if reference is None else reference[step])
                nll[step] = -logp[token].item()
                selector.step_index += 1
    finally:
        quest.install(model, None)
        selector.reset()
        if cache.get_seq_length() > prefix:
            cache.crop(prefix - cache.get_seq_length())  # negative: tokens to remove
    return {
        "nll": nll,
        "top1": top1,
        "counts": selector.state.counts.copy(),
        "selected": selector.selected,
        "swapped": selector.swapped,
        "decode_s": time.time() - start,
    }


def evaluate(
    model,
    tokenizer,
    prompt_ids: list[int],
    steps: int,
    rules: list[skipping.Rule],
    *,
    layers: int,
    budget: int = skipping.FROZEN["capacity"],
    quest_budget: int = skipping.QUEST_BUDGET,
    page_size: int = traces.PAGE_SIZE,
    prefill_chunk: int = 4096,
    weights: np.ndarray | None = None,
) -> list[dict]:
    """Prefill once, decode `steps` greedy tokens with the first rule, the unmodified arm, and
    feed them to every other rule's arm; `weights` are the learned eviction's. Returns one
    `run_arm` result per rule, each with its `rule`. `ValueError` if there is no rule, the first
    one is not the unmodified arm, an arm changes the prefix of keys and values the arms share,
    or an arm that only evicts by the learned priority changes the model's output."""
    if not rules or rules[0] != skipping.Rule():
        raise ValueError(f"the first arm decodes the reference and skips nothing, not {rules[:1]}")
    capacity = accounting.historical_slots(budget, unit="tokens")
    width = quest_budget // page_size
    cache = collect.prefill(model, prompt_ids, prefill_chunk)
    checksum = prefix_checksum(cache)
    out = []
    for rule in rules:
        state = skipping.State(
            layers, capacity, len(prompt_ids) + steps, steps, rule, page_size, width
        )
        selector = SkipQuest(state, quest_budget, page_size, steps, weights)
        reference = out[0]["top1"] if out else None
        arm = run_arm(model, tokenizer, cache, prompt_ids, steps, selector, reference)
        if prefix_checksum(cache) != checksum:
            raise ValueError(f"{rule.name}: the shared prefix of keys and values changed")
        if rule.evict and rule.mode == "none" and not rule.bonus:
            if any(not np.array_equal(arm[k], out[0][k]) for k in ("nll", "top1", "selected")):
                raise ValueError(f"{rule.name}: eviction alone changed the model's output")
        out.append(arm | {"rule": rule})
    return out


def selections(streams: traces.Streams, width: int | None = None) -> np.ndarray:
    """The recorded page selections as int32 `[steps, layers, width]`, `-1` padded."""
    most = skipping.widest(streams)
    out = np.full((streams.steps, streams.layers, max(most, width or 0)), -1, np.int32)
    for layer in range(streams.layers):
        n = np.diff(streams.offsets[layer])
        out[:, layer][np.arange(out.shape[2]) < n[:, None]] = streams.ids[layer]
    return out


def reproduces(arm: dict, streams: traces.Streams, recorded: np.ndarray) -> dict:
    """What the unmodified arm reproduces of the recorded run: greedy tokens and ordered
    selections. Recorded with the result, not enforced: an arm run on other hardware than the
    trace can differ, and the arms are compared with each other, on the same reference."""
    pages = selections(streams, arm["selected"].shape[2])
    token_diff = np.flatnonzero(arm["top1"] != recorded)
    select_diff = np.argwhere((arm["selected"] != pages).any(-1))
    return {
        "greedy_tokens_differ": int(len(token_diff)),
        "first_token_step": int(token_diff[0]) if len(token_diff) else None,
        "selections_differ": int(len(select_diff)),
        "selections_total": int(pages.shape[0] * pages.shape[1]),
        "first_selection_step": int(select_diff[0, 0]) if len(select_diff) else None,
    }


def check_model(streams: traces.Streams, model, spec) -> None:
    """`ValueError` unless the loaded model is the one the trace was recorded with, as far as
    both sides say: layers, KV heads, head size, and the revision when both name one."""
    meta, config = streams.meta, model.config
    facts = {
        "num_layers": (int(meta["num_layers"]), config.num_hidden_layers, spec.num_layers),
        "num_kv_heads": (int(meta["num_kv_heads"]), config.num_key_value_heads, spec.num_kv_heads),
        "head_dim": (int(meta["head_dim"]), spec.head_dim),
    }
    if getattr(spec, "revision", None) and meta.get("model_revision"):
        facts["model_revision"] = (meta["model_revision"], spec.revision)
    problems = [f"{name}: {values}" for name, values in facts.items() if len(set(values)) > 1]
    if problems:
        raise ValueError(f"the model is not the trace's (trace, model): {problems}")


def check_trace(streams: traces.Streams, row: dict, ids: list[int], quest_budget: int) -> None:
    """`ValueError` unless the trace was decoded with Quest at `quest_budget` from the manifest's
    prompt `ids` for the manifest's number of steps."""
    meta = streams.meta
    facts = {
        "prompt length": (streams.prompt_len, len(ids)),
        "prompt hash": (meta.get("prompt_sha256"), row["prompt_sha256"]),
        "decode steps": (streams.steps, int(row["decode_steps"])),
        "Quest budget": (int(meta.get("budget", quest_budget)), quest_budget),
        "decoding": (meta.get("decoding", "quest"), "quest"),
    }
    problems = [f"{name}: {values}" for name, values in facts.items() if len(set(values)) > 1]
    if skipping.widest(streams) > quest_budget // streams.page_size:
        problems.append(f"selects more than {quest_budget // streams.page_size} pages per step")
    if problems:
        raise ValueError(f"the trace is not the manifest's request (trace, manifest): {problems}")


def plan(
    row: dict, config: dict, arms: list[str] | None, budget: int | None, block: str = "3-model"
) -> tuple[list[skipping.Rule], int]:
    """The rules (`lru` first) and the budget of a run, at the frozen capacity by default.

    Block `3-model`: by default the frozen pair, and a request the manifest holds out (one it
    does not list, or lists with any split but the dev one) runs nothing else; dev requests may
    run other skipping arms and budgets. Block `4`: dev requests only, `default_arms("4")` by
    default. Block `4-heldout`: held-out requests only, its frozen arms and nothing else.
    `ValueError` before anything runs if two arms are the same rule."""
    if block not in BLOCKS:
        raise ValueError(f"the full-model blocks are {BLOCKS}, not {block!r}")
    frozen = default_arms(block, config)
    names = frozen if arms is None else [n for n in arms if n != "lru"]
    budget = config["capacity"] if budget is None else budget
    held_out = row is None or row["split"] != DEVELOPMENT
    if held_out and block == "4":
        raise ValueError("block 4 runs on the development books, where its bonus was chosen")
    if not held_out and block == "4-heldout":
        raise ValueError("block 4-heldout runs on the held-out books; the dev books are block 4")
    if held_out and (sorted(names) != sorted(frozen) or budget != config["capacity"]):
        raise ValueError(
            f"held-out requests run the frozen arms {frozen} at {config['capacity']} token "
            f"slots; got {names} at {budget}"
        )
    rules = [skipping.Rule(), *(skipping.parse_rule(n, config["seed"]) for n in names)]
    if len({rule.name for rule in rules}) != len(rules):
        raise ValueError(f"duplicate arms: {names}")
    if block == "3-model" and any(rule.bonus or rule.evict for rule in rules):
        raise ValueError("sticky selection and learned eviction are block 4's; 3-model is skipping")
    return rules, budget


def run(
    request: str,
    out_dir: Path = Path("out"),
    *,
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    model: str = "qwen3-30b-a3b",
    arms: list[str] | None = None,
    budget: int | None = None,
    quest_budget: int = skipping.QUEST_BUDGET,
    manifest: Path = prompts.MANIFEST,
    loaded: tuple | None = None,
    block: str = "3-model",
    fit_file: Path | None = None,
) -> Path:
    """Run the arms of one request and write `out_dir/replay/<block>/<request>.json`; returns
    that path. See `plan` for `arms`, `budget` and `block`. Learned eviction ranks with the
    weights of block 1b's fit `fit_file` (default `learned.fit_path(out_dir)`): without this book
    for block 4, on every dev book for block 4-heldout, as block 1b does.
    `loaded` is `(model, tokenizer, spec)` when the caller keeps the model in memory across
    requests; otherwise `collect.load_model(model)`."""
    target = results.path(Path(out_dir) / "replay", block, request)
    extra = target.with_suffix(".steps.npz")
    results.check_absent(target, results.arrays_path(target), extra, force=force)
    row = prompts.request_row(request, manifest)
    if row is None:
        raise ValueError(f"{request} is not in the manifest {manifest}")
    rules, budget = plan(row, skipping.FROZEN, arms, budget, block)
    trace_dir = Path(traces_dir) / request
    streams = traces.load_streams(trace_dir)
    recorded = traces.load_tokens(trace_dir, verify=False)
    ids = prompts.request_prompt(prompts.tokenizer(), row)  # `ValueError` unless the manifest's
    check_trace(streams, row, ids, quest_budget)
    weights, fitted = None, {}
    if any(rule.evict for rule in rules):  # before the model is loaded
        fit_file = Path(fit_file or learned.fit_path(out_dir))
        fit = learned.read_fit(fit_file)
        if (request in fit["dev"]) != (block == "4"):
            raise ValueError(f"{request}: block 4 is for the books {fit_file} was fitted on")
        if block == "4-heldout":  # a dev fit: on some books, all of them dev rows of the manifest
            dev = [prompts.request_row(book, manifest) for book in fit["dev"]]
            if not dev or any(r is None or r["split"] != DEVELOPMENT for r in dev):
                raise ValueError(f"{fit_file} was not fitted on the dev books of {manifest}")
        name = request if block == "4" else "all"
        if name not in fit["weights"]:
            raise ValueError(f"{fit_file} has no weights fitted without {request}")
        if fit["layers"] != streams.layers:
            raise ValueError(f"{fit_file} is for {fit['layers']} layers, not {streams.layers}")
        if block == "4" and fit.get("traces", {}).get(request) != streams.trace_id:
            raise ValueError(f"{request}: {fit_file} was not fitted on this trace of the book")
        weights = np.asarray(fit["weights"][name], np.float32)
        fitted = {"fit_sha256": results.file_sha256(fit_file)}
    collect.set_determinism()
    net, tokenizer, spec = loaded or collect.load_model(model)
    check_model(streams, net, spec)
    done = evaluate(
        net, tokenizer, ids, len(recorded), rules,
        layers=streams.layers, budget=budget, quest_budget=quest_budget,
        page_size=streams.page_size, weights=weights,
    )  # fmt: skip
    table = [
        skipping.row(arm["rule"], budget, arm["counts"])
        | {"nll_sum": float(arm["nll"].sum()), "steps": len(recorded)}
        | (
            {
                "top1_agree": int((arm["top1"] == done[0]["top1"]).sum()),
                "swapped_pages": int(arm["swapped"].sum()),
            }
            if block != "3-model"
            else {}
        )
        for arm in done
    ]
    doc = results.new(block, request, table, unit="tokens", trace_sha256=streams.trace_id, **fitted)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(extra, "wb") as f:
        np.savez_compressed(
            f,
            method=np.array([r["method"] for r in table], np.str_),
            nll=np.stack([arm["nll"] for arm in done]),
            top1=np.stack([arm["top1"] for arm in done]),
            swapped=np.stack([arm["swapped"] for arm in done]),
            decode_s=np.array([arm["decode_s"] for arm in done]),
        )
    capacity = accounting.historical_slots(budget, unit="tokens")
    settings = {
        "model": spec.name,
        "reproduces_trace": reproduces(done[0], streams, recorded),
    }
    skipping.write(
        target,
        doc,
        rules,
        np.stack([arm["counts"] for arm in done]),
        [[capacity] * streams.layers] * len(table),
        settings,
        force,
    )
    base = done[0]["nll"].mean()
    for arm, line in zip(done, table, strict=True):
        print(
            f"{request} {line['method']}: NLL {arm['nll'].mean():.5f} "
            f"({arm['nll'].mean() - base:+.5f}), fetched {line['fetched']}",
            flush=True,
        )
    return target


def main(argv=None) -> int:
    p = cli.experiment_parser("kvmiss skip-eval")
    p.add_argument(
        "--block", choices=BLOCKS, default=BLOCKS[0], help="3-model, 4 or 4-heldout (sticky)"
    )
    p.add_argument("--model", default="qwen3-30b-a3b")
    p.add_argument(
        "--arms",
        help="rule names, comma separated (default: the block's): score_<p>of<q> or "
        "random_<p>of<q> skips, sticky_<bonus> selects cached pages, learned evicts by block "
        "1b's priority; combined in that order with +, as score_1of2+sticky_0.1+learned",
    )
    p.add_argument("--budget", type=int, help="cache budget in tokens (default: the frozen one)")
    p.add_argument("--manifest", type=Path, default=prompts.MANIFEST)
    p.add_argument(
        "--fit", type=Path, help="block 1b's fit, for learned eviction (default: under --out)"
    )
    args = p.parse_args(argv)
    split = SPLITS[args.block]
    requests = args.request or prompts.requests(
        split=split, workload="pg19", manifest=args.manifest
    )
    if not requests:
        p.error(f"the manifest lists no PG-19 request of the {split} split: give --request")
    loaded = collect.load_model(args.model)
    code = 0
    for request in requests:
        code |= cli.exit_code(
            run,
            request,
            args.out,
            traces_dir=args.traces,
            force=args.force,
            model=args.model,
            arms=args.arms.split(",") if args.arms else None,
            budget=args.budget,
            manifest=args.manifest,
            loaded=loaded,
            block=args.block,
            fit_file=args.fit,
        )
    return code
