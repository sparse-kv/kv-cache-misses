"""The full-model arms (blocks 3-model, 4 and 4-heldout), on the tiny random model.

The arms build on `quest.Quest`, `quest.install` and the collector's helpers.
"""

import json
from fractions import Fraction

import numpy as np
import pytest
from conftest import check_selection

from kvmiss import accounting, collect, prompts, results, skip_live, traces
from kvmiss.replay import learned, skipping
from kvmiss.replay.skipping import Rule, parse_rule

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytestmark = pytest.mark.model

PROMPT, STEPS, QUEST, BUDGET = 200, 24, 64, 64  # tokens, steps, Quest's budget, cache budget
F = {name: i for i, name in enumerate(skipping.FIELDS)}


# --- a recorded run of the tiny model -------------------------------------------------------------


@pytest.fixture(scope="module")
def recorded(tiny_model, tiny_tokenizer, tiny_spec, tiny_prompt, tmp_path_factory):
    """`(model, prompt, trace directory)`: 24 greedy steps of the tiny model with Quest keeping
    4 of its 13 pages, collected as a dev trace."""
    model, prompt = tiny_model(), tiny_prompt(PROMPT)
    row = {
        "request_id": "tiny-dev-00",
        "split": "validation",
        "prompt_sha256": prompts.prompt_sha256(prompt),
    }
    out_dir = tmp_path_factory.mktemp("traces") / "tiny-dev-00"
    args = (model, tiny_tokenizer, tiny_spec, row, prompt, STEPS, out_dir, QUEST)
    return model, prompt, collect.collect(*args)


WEIGHTS = np.random.default_rng(3).normal(size=(2, len(learned.FEATURES) + 1)).astype(np.float32)


def _evaluate(recorded, tokenizer, names, seed=skipping.SEED, weights=WEIGHTS):
    model, prompt, _ = recorded
    rules = [Rule(), *(parse_rule(n, seed) for n in names)]
    return skip_live.evaluate(
        model, tokenizer, prompt, STEPS, rules, layers=2, budget=BUDGET, quest_budget=QUEST,
        weights=weights,
    )  # fmt: skip


def test_unmodified_arm_reproduces_the_recorded_run(recorded, tiny_tokenizer):
    _, _, trace_dir = recorded
    streams, reference = traces.load_streams(trace_dir), traces.load_tokens(trace_dir)
    (arm,) = _evaluate(recorded, tiny_tokenizer, [])
    assert arm["top1"].tolist() == reference.tolist()  # the recorded greedy tokens
    assert np.array_equal(arm["selected"], skip_live.selections(streams))  # and selections
    # The virtual cache of the live arm saw what the fixed-trace replay sees.
    assert np.array_equal(arm["counts"], skipping.replay(streams, BUDGET, Rule()))
    assert skip_live.reproduces(arm, streams, reference) == {
        "greedy_tokens_differ": 0,
        "first_token_step": None,
        "selections_differ": 0,
        "selections_total": 2 * STEPS,
        "first_selection_step": None,
    }
    assert np.isfinite(arm["nll"]).all() and (arm["nll"] > 0).all()
    # A run that does not reproduce the trace says where it first differs.
    arm["top1"][5] += 1
    arm["selected"][7, 1, 0] += 1
    differs = skip_live.reproduces(arm, streams, reference)
    assert (differs["first_token_step"], differs["first_selection_step"]) == (5, 7)


def test_skipping_arms_leave_pages_out_of_attention(recorded, tiny_tokenizer, monkeypatch):
    seen = []
    select = skip_live.SkipQuest.select

    def spy(self, layer_idx, query, key):
        tokens = select(self, layer_idx, query, key)
        check_selection(tokens, kv_len=key.shape[2], n_pages=self.n_pages)
        seen.append((self.state.rule.name, self.step_index, layer_idx, tokens))
        return tokens

    monkeypatch.setattr(skip_live.SkipQuest, "select", spy)
    lru, score, random = _evaluate(recorded, tiny_tokenizer, ["score_1of2", "random_1of2"])
    assert len(seen) == 3 * 2 * STEPS
    for arm in (lru, score, random):
        counts = arm["counts"]
        total = skipping.totals(counts)
        if arm is not lru:
            assert total["omitted_pages"] > 0
            assert total["fetched"] < skipping.totals(lru["counts"])["fetched"]
            assert not np.array_equal(arm["nll"], lru["nll"])  # the model saw fewer tokens
        for name, step, layer, tokens in seen:
            if name != arm["rule"].name:
                continue
            pages = [p for p in arm["selected"][step, layer].tolist() if p >= 0]
            kept = torch.unique_consecutive(tokens // 16).tolist()
            assert len(kept) == len(pages) - counts[step, layer, F["omitted_pages"]]
            assert [p for p in pages if p in kept] == kept  # Quest's order is kept
    assert not np.array_equal(score["counts"], random["counts"])  # arms of their own


def test_random_arm_is_reproducible_from_its_seed(recorded, tiny_tokenizer):
    first = _evaluate(recorded, tiny_tokenizer, ["random_1of2"], seed=11)[1]
    again = _evaluate(recorded, tiny_tokenizer, ["random_1of2"], seed=11)[1]
    other = _evaluate(recorded, tiny_tokenizer, ["random_1of2"], seed=12)[1]
    for name in ("nll", "top1", "counts", "selected"):
        assert np.array_equal(first[name], again[name]), name
    assert not np.array_equal(first["nll"], other["nll"])
    assert not np.array_equal(first["counts"], other["counts"])


def test_an_arm_that_moves_and_skips_nothing_is_the_unmodified_arm(recorded, tiny_tokenizer):
    # A bonus too small to move a page and a skip rate too small to skip one run their arms' own
    # code paths and must leave every number of the unmodified arm as it is: what an arm
    # changes in the model's output comes from the pages it changed, not from the code path.
    lru, sticky, skip = _evaluate(recorded, tiny_tokenizer, ["sticky_1e-30", "score_1of1000000"])
    assert sticky["swapped"].sum() == 0 and skipping.totals(skip["counts"])["omitted"] == 0
    for arm in (sticky, skip):
        for name in ("nll", "top1", "counts", "selected"):
            assert np.array_equal(arm[name], lru[name]), (arm["rule"].name, name)


def test_sticky_selection_prefers_cached_pages(recorded, tiny_tokenizer, monkeypatch):
    seen = []
    select = skip_live.SkipQuest.select

    def spy(self, layer_idx, query, key):
        before = self.state.tok2slot[layer_idx].copy()  # the cache before this step
        tokens = select(self, layer_idx, query, key)
        check_selection(tokens, kv_len=key.shape[2], n_pages=self.n_pages)
        own, score = self._last.pages.tolist(), self._last.scores.tolist()  # Quest's own
        seen.append((self.state.rule.name, own, score, tokens, before))
        return tokens

    monkeypatch.setattr(skip_live.SkipQuest, "select", spy)
    names = ["sticky_1000", "score_1of2+sticky_0.5", "score_1of2+sticky_0.5+learned"]
    lru, sticky, both, every = _evaluate(recorded, tiny_tokenizer, names)
    entered = dict.fromkeys(names, 0)
    for name, own, score, tokens, before in seen:
        if name == "lru" or tokens is None:
            continue
        pages = torch.unique_consecutive(tokens // 16).tolist()
        cached = [p for p in range(own[-1]) if (before[16 * p : 16 * p + 16] >= 0).all()]
        new = [p for p in pages[:-1] if p not in own]
        # Quest's pages that stay keep their order, the pages that entered follow, best score
        # first and ties to the lower page, the newest page is last; only cached pages enter.
        assert pages == [p for p in own[:-1] if p in pages] + new + own[-1:]
        assert new == sorted(new, key=lambda p: (-score[p], p))
        assert set(new) <= set(cached)
        if name == "sticky_1000":  # with a bonus this large, missing pages only for want of cached
            missing = [p for p in pages[:-1] if p not in cached]
            assert len(missing) == max(0, len(own) - 1 - len(cached))
        entered[name] += len(new)
    assert entered["sticky_1000"] == sticky["swapped"].sum() > 0
    assert skipping.totals(sticky["counts"])["omitted"] == 0  # nothing is left out
    fetched = {arm["rule"].name: skipping.totals(arm["counts"])["fetched"] for arm in (lru, sticky)}
    assert fetched["sticky_1000"] < fetched["lru"]
    assert not np.array_equal(sticky["nll"], lru["nll"])
    # Both levers in one arm, and all three: pages enter, pages are skipped, the cache is ranked.
    for arm in (both, every):
        assert arm["swapped"].sum() > 0 and skipping.totals(arm["counts"])["omitted"] > 0
    assert both["rule"] == Rule("score", Fraction(1, 2), skipping.SEED, 0.5)
    assert every["rule"] == Rule("score", Fraction(1, 2), skipping.SEED, 0.5, "learned")
    assert not np.array_equal(every["counts"], both["counts"])


def test_learned_eviction_is_block_1bs_and_leaves_the_output_alone(
    recorded, tiny_tokenizer, monkeypatch
):
    _, _, trace_dir = recorded
    streams, scores = traces.load_streams(trace_dir), traces.load_scores(trace_dir)
    names = ["learned", "sticky_0.5", "sticky_0.5+learned"]
    lru, alone, sticky, both = _evaluate(recorded, tiny_tokenizer, names)
    # Alone it attends to what the unmodified arm attends to (`evaluate` checks the output) and
    # fetches, step by step and layer by layer, what block 1b's replay of the recorded run
    # fetches with the same weights.
    assert np.array_equal(alone["selected"], lru["selected"])
    slots = accounting.historical_slots(BUDGET, unit="tokens")
    for layer in range(2):
        own = learned.layer_scores(scores, layer)
        feats = learned.page_features(streams, own, layer)[0]
        priority = learned.priority(feats, np.isfinite(own), WEIGHTS[layer])
        misses = learned.prefetch_sim(streams.tokens([layer]), slots, priority)[1]
        assert alone["counts"][:, layer, F["fetched"]].tolist() == misses.tolist()
    assert not np.array_equal(alone["counts"], lru["counts"])
    assert both["swapped"].sum() > 0  # with the bonus, in one arm, whose cache it changes
    assert not np.array_equal(both["counts"], sticky["counts"])
    with pytest.raises(ValueError, match="learned weights"):
        _evaluate(recorded, tiny_tokenizer, ["learned"], weights=None)
    # An arm that only evicts and still changes the output is refused.
    run_arm = skip_live.run_arm

    def drift(*args, **kwargs):
        arm = run_arm(*args, **kwargs)
        return arm | {"nll": arm["nll"] + 1e-9 * bool(args[5].state.rule.evict)}

    monkeypatch.setattr(skip_live, "run_arm", drift)
    for seed in (skipping.SEED, 7):  # whatever the seed, which eviction does not use
        with pytest.raises(ValueError, match="eviction alone"):
            _evaluate(recorded, tiny_tokenizer, ["learned"], seed=seed)
    _evaluate(recorded, tiny_tokenizer, ["sticky_0.5+learned"])  # changes it, as it should


def test_the_reference_is_the_unmodified_arms_own_greedy_decode(recorded, tiny_tokenizer):
    model, prompt, _ = recorded
    lru, score = _evaluate(recorded, tiny_tokenizer, ["score_1of2"])
    slots = accounting.historical_slots(BUDGET, unit="tokens")
    cache = collect.prefill(model, prompt)

    def fed(rule):  # the arm of `rule`, fed the unmodified arm's greedy tokens
        state = skipping.State(2, slots, PROMPT + STEPS, STEPS, rule, 16, QUEST // 16)
        selector = skip_live.SkipQuest(state, QUEST, 16, STEPS)
        return skip_live.run_arm(model, tiny_tokenizer, cache, prompt, STEPS, selector, lru["top1"])

    # The unmodified arm scores the tokens it chose: fed them back, it gives the same numbers.
    again = fed(Rule())
    for name in ("nll", "top1", "counts"):
        assert np.array_equal(again[name], lru[name]), name
    # The skipping arm is teacher-forced on those tokens.
    assert np.array_equal(fed(parse_rule("score_1of2", skipping.SEED))["nll"], score["nll"])
    for rules in ([parse_rule("score_1of2")], []):
        with pytest.raises(ValueError, match="skips nothing"):
            skip_live.evaluate(model, tiny_tokenizer, prompt, STEPS, rules, layers=2)


def test_the_shared_prefix_is_checked(recorded, tiny_tokenizer):
    model, prompt, _ = recorded
    cache = collect.prefill(model, prompt)
    assert cache.get_seq_length() == PROMPT - 1
    before = skip_live.prefix_checksum(cache)
    assert len(before) == 4 and before == skip_live.prefix_checksum(cache)
    cache.layers[1].values[0, 0, 3, 0] += 1.0
    assert skip_live.prefix_checksum(cache) != before
    selector = skip_live.SkipQuest(skipping.State(2, BUDGET, PROMPT + 4, 4, Rule(), 16, 4), QUEST)
    with pytest.raises(ValueError, match="the prompt needs"):
        skip_live.run_arm(model, tiny_tokenizer, cache, prompt[:-5], 4, selector)


def test_a_cache_that_fits_is_decoded_densely(tiny_model, tiny_tokenizer, tiny_prompt):
    """A selector returns `None` when every page fits and it leaves none out."""
    model, prompt = tiny_model(), tiny_prompt(40)  # 3 pages, Quest keeps 4
    seen = []
    select = skip_live.SkipQuest.select

    def spy(self, layer_idx, query, key):
        tokens = select(self, layer_idx, query, key)
        check_selection(tokens, kv_len=key.shape[2], n_pages=self.n_pages)
        seen.append((self.state.rule.name, tokens))
        return tokens

    reference, _ = collect.decode(model, tiny_tokenizer, prompt, 6, None)  # dense decoding
    names = ["score_1of1", "sticky_1000", "learned", "sticky_1000+learned"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(skip_live.SkipQuest, "select", spy)
        lru, score, *dense = skip_live.evaluate(
            model,
            tiny_tokenizer,
            prompt,
            len(reference),
            [Rule(), *map(parse_rule, names)],
            layers=2,
            budget=BUDGET,
            quest_budget=QUEST,
            weights=WEIGHTS,
        )
    assert all(tokens is None for name, tokens in seen if name in ("lru", *names[1:]))
    assert lru["top1"].tolist() == reference  # the unmodified arm is the dense model
    for arm in dense:  # every page is selected: no bonus or eviction order changes that
        for name in ("nll", "top1", "counts", "selected"):
            assert np.array_equal(arm[name], lru[name]), (arm["rule"].name, name)
        assert arm["swapped"].sum() == 0
    assert skipping.totals(lru["counts"])["requests"] == 2 * sum(range(40, 46))
    # A skipping arm still leaves its pages out, and then returns the tokens that remain.
    skipped = [tokens for name, tokens in seen if name == "score_1of1" and tokens is not None]
    assert skipped and skipping.totals(score["counts"])["omitted_pages"] > 0
    assert all(len(tokens) < 40 for tokens in skipped)


def _manifest(path, trace_dir, request="tiny-dev-00", split="validation", dev=()):
    """A manifest of `request` in `split`, and of the books `dev` in the dev split."""
    sha = json.loads((trace_dir / "meta.json").read_text())["prompt_sha256"]
    rows = [(request, split), *((book, "validation") for book in dev)]
    lines = [[name, "pg19", s, "s", "t", "190", str(PROMPT), str(STEPS), sha] for name, s in rows]
    path.write_text("\n".join(",".join(v) for v in [prompts.COLUMNS, *lines]) + "\n")
    return path


def test_run_writes_valid_documents(recorded, tiny_tokenizer, tiny_spec, tmp_path, monkeypatch):
    model, prompt, trace_dir = recorded
    manifest = _manifest(tmp_path / "requests.csv", trace_dir)
    monkeypatch.setattr(prompts, "tokenizer", lambda: "manifest")

    def built(tok, row):
        assert tok == "manifest"  # the manifest's tokenizer, not the decoding model's
        return list(prompt)

    monkeypatch.setattr(prompts, "request_prompt", built)
    kwargs = dict(
        traces_dir=trace_dir.parent,
        budget=BUDGET,
        quest_budget=QUEST,
        manifest=manifest,
        loaded=(model, tiny_tokenizer, tiny_spec),
    )
    path = skip_live.run("tiny-dev-00", tmp_path / "out", **kwargs)
    assert path == tmp_path / "out" / "replay" / "3-model" / "tiny-dev-00.json"
    doc = results.read(path)  # validates: misses = omitted + fetched, cold <= misses <= requests
    assert (doc["block"], doc["unit"]) == ("3-model", "tokens")
    assert doc["trace_sha256"] == traces.load_streams(trace_dir).trace_id
    lru, score, random = doc["rows"]
    assert [r["method"] for r in doc["rows"]] == ["lru", "score_1of2", "random_1of2"]
    for r in doc["rows"]:
        assert r["misses"] == r["omitted"] + r["fetched"] and r["steps"] == STEPS
        assert (r["budget"], r["variant"]) == (BUDGET, "newest-extra")
    assert lru["omitted"] == 0 and score["omitted"] > 0 and random["omitted"] > 0
    assert score["nll_sum"] != lru["nll_sum"]
    # The unmodified arm's row is the fixed-trace replay's row.
    replayed = skipping.row(
        Rule(), BUDGET, skipping.replay(traces.load_streams(trace_dir), 64, Rule())
    )
    assert {k: lru[k] for k in replayed} == replayed
    arrays = results.read_arrays(path, doc)
    assert arrays["counts"]["fetched"].shape == (3, STEPS, 2)
    settings = arrays["settings"]
    assert settings["reproduces_trace"]["greedy_tokens_differ"] == 0
    assert settings["reproduces_trace"]["selections_differ"] == 0
    assert settings["model"] == "tiny"
    assert [r["seed"] for r in settings["rules"]] == [0, skipping.SEED, skipping.SEED]
    with np.load(path.with_suffix(".steps.npz")) as steps:
        assert steps["method"].tolist() == ["lru", "score_1of2", "random_1of2"]
        assert steps["nll"].sum(1).tolist() == pytest.approx([r["nll_sum"] for r in doc["rows"]])
        assert steps["top1"][0].tolist() == traces.load_tokens(trace_dir).tolist()
    with pytest.raises(FileExistsError):
        skip_live.run("tiny-dev-00", tmp_path / "out", **kwargs)
    again = skip_live.run("tiny-dev-00", tmp_path / "again", **kwargs)
    assert results.read(again) == doc  # same counts, NLL, and sidecar hash
    # Refusals: an unknown request, another model.
    with pytest.raises(ValueError, match="not in the manifest"):
        skip_live.run("tiny-dev-01", tmp_path / "out", **kwargs)
    other = type(tiny_spec)("tiny", "tiny", num_layers=3, num_kv_heads=2, head_dim=16)
    with pytest.raises(ValueError, match="not the trace's"):
        skip_live.run("tiny-dev-00", tmp_path / "bad", **kwargs | {"loaded": (model, None, other)})


def test_block_4_writes_its_own_documents(recorded, tiny_tokenizer, tiny_spec, tmp_path):
    model, prompt, trace_dir = recorded
    kwargs = dict(
        traces_dir=trace_dir.parent,
        budget=BUDGET,
        quest_budget=QUEST,
        manifest=_manifest(tmp_path / "requests.csv", trace_dir),
        loaded=(model, tiny_tokenizer, tiny_spec),
        block="4",
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prompts, "tokenizer", lambda: "manifest")
        patch.setattr(prompts, "request_prompt", lambda tok, row: list(prompt))
        arms = ["sticky_0.5", "score_1of2", "score_1of2+sticky_0.5"]
        path = skip_live.run("tiny-dev-00", tmp_path / "out", arms=arms, **kwargs)
        assert path == tmp_path / "out" / "replay" / "4" / "tiny-dev-00.json"
        doc = results.read(path)
        lru, sticky, score, both = doc["rows"]
        assert [r["method"] for r in doc["rows"]] == ["lru", *arms]
        assert (lru["top1_agree"], lru["swapped_pages"], lru["omitted"]) == (STEPS, 0, 0)
        assert (
            sticky["swapped_pages"] > 0 and sticky["omitted"] == 0 and score["swapped_pages"] == 0
        )
        assert sticky["fetched"] < lru["fetched"] and both["omitted"] > 0
        assert all(r["top1_agree"] <= STEPS for r in doc["rows"])
        settings = results.read_arrays(path, doc)["settings"]
        assert [r.get("bonus", 0) for r in settings["rules"]] == [0, 0.5, 0, 0.5]
        with np.load(path.with_suffix(".steps.npz")) as steps:
            assert steps["swapped"].sum((1, 2)).tolist() == [
                r["swapped_pages"] for r in doc["rows"]
            ]
            agree = (steps["top1"] == steps["top1"][0]).sum(1)
            assert agree.tolist() == [r["top1_agree"] for r in doc["rows"]]
        # Learned eviction ranks with the weights block 1b fitted without this book.
        fit = {
            "schema": learned.FIT_SCHEMA,
            "model": "linear",
            "features": list(learned.FEATURES),
            "dev": ["tiny-dev-00", "tiny-dev-01"],
            "layers": 2,
            "traces": {"tiny-dev-00": traces.load_streams(trace_dir).trace_id, "tiny-dev-01": "x"},
            "weights": {"all": WEIGHTS.tolist(), "tiny-dev-00": WEIGHTS.tolist()},
        }
        fit_file = learned.write_fit(tmp_path / "fit.json", fit)
        evict = ["learned", "sticky_0.5+learned"]
        path = skip_live.run("tiny-dev-00", tmp_path / "e", arms=evict, fit_file=fit_file, **kwargs)
        doc = results.read(path)
        assert doc["fit_sha256"] == results.file_sha256(fit_file)
        lru, alone, _ = doc["rows"]
        assert alone["nll_sum"] == lru["nll_sum"] and alone["fetched"] != lru["fetched"]
        # Not a fit of another trace of the book or of no named trace, nor one without weights
        # fitted without it.
        for traces_of in ({"tiny-dev-00": "0" * 64}, {}):
            fit_file = learned.write_fit(
                tmp_path / "other.json", fit | {"traces": traces_of}, force=True
            )
            with pytest.raises(ValueError, match="not fitted on this trace"):
                skip_live.run(
                    "tiny-dev-00", tmp_path / "f", arms=evict, fit_file=fit_file, **kwargs
                )
        del fit["weights"]["tiny-dev-00"], fit["traces"]
        fit_file = learned.write_fit(tmp_path / "all.json", fit)
        with pytest.raises(ValueError, match="without tiny-dev-00"):
            skip_live.run("tiny-dev-00", tmp_path / "f", arms=evict, fit_file=fit_file, **kwargs)
        # Sticky arms are block 4's; block 4 runs on the dev books only.
        with pytest.raises(ValueError, match="block 4"):
            skip_live.run("tiny-dev-00", tmp_path / "b", **kwargs | {"block": "3-model"}, arms=arms)
        held = _manifest(tmp_path / "held.csv", trace_dir, split="test")
        with pytest.raises(ValueError, match="development books"):
            skip_live.run("tiny-dev-00", tmp_path / "c", **kwargs | {"manifest": held})
    rules, budget = skip_live.plan({"split": "validation"}, skipping.FROZEN, None, None, "4")
    assert [r.name for r in rules] == ["lru", *skip_live.default_arms("4")] and budget == 4096
    assert {name for names in skipping.BLOCK_4.values() for name in names} == {
        r.name for r in rules[1:]
    }


def test_block_4_heldout_runs_the_frozen_arms(recorded, tiny_tokenizer, tiny_spec, tmp_path):
    model, prompt, trace_dir = recorded
    fit = {
        "schema": learned.FIT_SCHEMA,
        "model": "linear",
        "features": list(learned.FEATURES),
        "dev": ["tiny-dev-01"],
        "layers": 2,
        "traces": {"tiny-dev-01": "0" * 64},
        "weights": {"all": WEIGHTS.tolist(), "tiny-dev-01": (WEIGHTS + 1).tolist()},
    }
    kwargs = dict(
        traces_dir=trace_dir.parent,
        quest_budget=QUEST,
        manifest=_manifest(tmp_path / "held.csv", trace_dir, split="test", dev=["tiny-dev-01"]),
        loaded=(model, tiny_tokenizer, tiny_spec),
        block="4-heldout",
        fit_file=learned.write_fit(tmp_path / "fit.json", fit),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prompts, "tokenizer", lambda: "manifest")
        patch.setattr(prompts, "request_prompt", lambda tok, row: list(prompt))
        handed, evaluate = [], skip_live.evaluate
        patch.setattr(
            skip_live,
            "evaluate",
            lambda *a, **kw: handed.append(kw["weights"]) or evaluate(*a, **kw),
        )
        # A held-out book runs the frozen arms at the frozen capacity, with the weights block 1b
        # fitted on every dev book.
        path = skip_live.run("tiny-dev-00", tmp_path / "out", **kwargs)
        assert path == tmp_path / "out" / "replay" / "4-heldout" / "tiny-dev-00.json"
        doc = results.read(path)
        assert [r["method"] for r in doc["rows"]] == ["lru", *skipping.FROZEN_STICKY]
        assert {r["budget"] for r in doc["rows"]} == {skipping.FROZEN["capacity"]}
        assert doc["fit_sha256"] == results.file_sha256(kwargs["fit_file"])
        assert all(r["top1_agree"] <= STEPS for r in doc["rows"])
        assert np.array_equal(handed[0], np.asarray(fit["weights"]["all"], np.float32))
        # And nothing else: no other arm or budget, no dev book, no fit made on this book.
        for extra in (dict(arms=["sticky_0.2"]), dict(budget=BUDGET)):
            with pytest.raises(ValueError, match="held-out"):
                skip_live.run("tiny-dev-00", tmp_path / "a", **kwargs | extra)
        dev = _manifest(tmp_path / "dev.csv", trace_dir)
        with pytest.raises(ValueError, match="dev books are block 4"):
            skip_live.run("tiny-dev-00", tmp_path / "b", **kwargs | {"manifest": dev})
        fit["dev"] = ["tiny-dev-00", "tiny-dev-01"]
        fit_file = learned.write_fit(tmp_path / "dev.json", fit)
        with pytest.raises(ValueError, match="fitted on"):
            skip_live.run("tiny-dev-00", tmp_path / "c", **kwargs | {"fit_file": fit_file})
        # Nor a fit made on no dev book, or on a book the manifest does not hold as dev.
        for books in ([], ["tiny-dev-02"]):
            fit |= {"dev": books, "traces": {}, "weights": {"all": WEIGHTS.tolist()}}
            fit_file = learned.write_fit(tmp_path / f"fit{len(books)}.json", fit)
            with pytest.raises(ValueError, match="dev books of"):
                skip_live.run("tiny-dev-00", tmp_path / "d", **kwargs | {"fit_file": fit_file})


def test_the_manifest_holds_requests_out_whatever_the_trace_says(
    recorded, tiny_tokenizer, tiny_spec, tmp_path
):
    model, prompt, trace_dir = recorded  # a trace that calls itself a dev trace
    assert json.loads((trace_dir / "meta.json").read_text())["split"] == "validation"
    manifest = _manifest(tmp_path / "requests.csv", trace_dir, split="test")
    kwargs = dict(traces_dir=trace_dir.parent, quest_budget=QUEST, manifest=manifest)
    kwargs |= dict(loaded=(model, tiny_tokenizer, tiny_spec))
    for extra in (dict(budget=BUDGET), dict(arms=["score_1of4"])):
        with pytest.raises(ValueError, match="held-out"):
            skip_live.run("tiny-dev-00", tmp_path / "out", **kwargs, **extra)
    row = {"split": "test"}
    rules, budget = skip_live.plan(row, skipping.FROZEN, None, None)
    assert [r.name for r in rules] == ["lru", "score_1of2", "random_1of2"] and budget == 4096
    assert all(r.seed == skipping.SEED for r in rules[1:])
    # A dev request may run the pre-freeze arms at another budget.
    rules, budget = skip_live.plan(
        {"split": "validation"},
        skipping.FROZEN,
        ["score_1of4", "score_1of2", "random_1of4", "random_1of2"],
        512,
    )
    assert len(rules) == 5 and budget == 512
    for twice in (["score_1of2"] * 2, ["score_1of2", "score_2of4"], ["sticky_0.1", "sticky_0.10"]):
        with pytest.raises(ValueError, match="duplicate"):  # the same rule, before any run
            skip_live.plan({"split": "validation"}, skipping.FROZEN, twice, None, "4")


def test_the_trace_must_be_the_manifest_request(recorded, tmp_path):
    _, prompt, trace_dir = recorded
    streams = traces.load_streams(trace_dir)
    row = prompts.read_manifest(_manifest(tmp_path / "requests.csv", trace_dir))[0]
    skip_live.check_trace(streams, row, list(prompt), QUEST)
    for wrong in (
        dict(row=row | {"prompt_sha256": "0" * 64}),
        dict(row=row | {"decode_steps": str(STEPS + 1)}),
        dict(ids=list(prompt)[1:]),
        dict(quest_budget=QUEST // 2),
    ):
        args = dict(row=row, ids=list(prompt), quest_budget=QUEST) | wrong
        with pytest.raises(ValueError, match="not the manifest's request"):
            skip_live.check_trace(streams, **args)
