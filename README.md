# KV cache misses under sparse attention

Code for our MIT 6.5940 (TinyML and Efficient Deep Learning Computing, Fall 2026) project.
With sparse attention (Quest), a layer reads only a few KV pages per decode step, so most of
the KV cache can live off the GPU; every page that is selected but not on the GPU is a miss.
We measure those misses on Qwen3-30B-A3B at 100K-token contexts and reduce them in four ways:
better eviction (classic and learned policies), better per-layer budgets (a fixed split and a
pool shared by all layers), skipping some misses altogether, and sticky selection (cache-aware
selection: a Quest-score bonus for cached pages).

## Reproduce

```bash
./reproduce.sh
```

Needs only [uv](https://docs.astral.sh/uv/). It downloads the page-id traces (0.5 GB, checked
against the SHA-256 lists in `manifests/`), replays two held-out books for blocks 1a, 2 and 3,
and draws the figures and the results table from those replays (see [Outputs](#outputs)).

It ends with one line per stage and exits non-zero if any stage failed. A figure whose blocks
the tier does not replay is reported as not run by this tier, which is not a failure.
Rerunning continues from what is already in `out/`.

| Tier | Command | Needs | Runs |
|---|---|---|---|
| Default | `./reproduce.sh` | CPU, 0.5 GB download, 5 GB disk | blocks 1a, 2 and 3 on two held-out books |
| Full | `./reproduce.sh --full --jobs 16` | CPU-hours, 13 GB download, 40 GB disk | every request, budget and block except the full-model arms, including 1b, which reads the Quest scores, and the dev-book model comparison |
| GPU | `./reproduce.sh --gpu` | a GPU that holds the 61 GB model | prompts, trace collection, every replay, and blocks 3 and 4 with the full model |

`./reproduce.sh --gpu --smoke` runs only the GPU tier's own code, on three requests with
Qwen3-0.6B, and `./reproduce.sh --help`
lists the remaining options.

## Outputs

```text
out/
  traces/<request>/          page-id traces (and, for the full and GPU tiers, Quest scores)
  replay/<block>/<request>.json
                             one result document per block and request, with an optional
                             .npz of per-step, per-layer counts
  replay/<block>/fit/        fits made by the run: the learned-eviction weights (1b)
  figures/<figure>.pdf, .png
  table.md, table.tex        the results table
out/subset/                  the default tier: replay/, figures/, table.md and table.tex as above
```

A result document lists rows `(method, budget, variant)` with summed counts (`requests`,
`misses`, `cold`, and per block e.g. `fetched` or `transfers`); `src/kvmiss/results.py`
describes every field. Rates pool counts over books.
`uv run kvmiss figures <name> --results <dir>` redraws one figure from any `replay/` directory (default
`out/replay`); without a name it draws every figure, which needs the full tier's results and,
for figure `4`, the GPU tier's.

| Figure | Blocks | Default | Full | GPU |
|---|---|---|---|---|
| `1a` classic policies | 1a | yes | yes | yes |
| `1b` learned eviction | 1b | | yes | yes |
| `2-budgets` per-layer budgets | 2 | yes | yes | yes |
| `2-misses` fixed split and pool | 2, 2-newdomain | held-out panel | yes | yes |
| `3` skipping | 3, 3-model | fixed traces | fixed traces | yes |
| `4` sticky selection | 4 | | | yes |
| table | 1a, 1b, 2, 3, 3-model | rows of 1a, 2 and 3 | every row, row 3 without the full model | yes |

The fixed split of block 2 is fitted on the 10 dev books and ships with the package
(`src/kvmiss/replay/split.json`); `uv run kvmiss replay 2 --fit --request <dev ids>` refits it.

## Learned eviction on held-out books (Tables 7 and 8)

```bash
uv run --locked --group model-cpu kvmiss learned-tables --fetch --jobs 8
```

This separate CPU experiment downloads the PG-19 score archives (13 GB, allow 40 GB of
disk). Omit `--fetch` if the full tier already populated `out/traces`. Use `--traces DIR`
for an existing copy of the released traces. The command checks the release hashes before
fitting. Each worker fits one layer at a time. Reduce `--jobs` on a machine with limited RAM.

Each model trains on the 10 development books and replays the same 20 held-out books
with equal per-layer budgets and no prefetch. All boosted trees and the MLP share one draw
of 300,000 training rows per layer. The two look-ahead controls add the score rank at the
horizon and the best rank over the intervening steps. Only these controls see future data
at eviction time. Rates pool token misses over all books and layers.

- Table 7 reports the percentage of LRU's repeat misses remaining. Subtract first fetches
  from both totals before dividing. Lower is better.
- Table 8 reports the percentage reduction in all misses relative to LRU. Higher is better.
  Its final column quotes historical A6000 measurements, rounded to 0.1 ms per call. The
  CPU replay does not time GPU code. The original benchmark timed a policy call over
  synthetic scores for 32 requests and 48 layers, including a one-page prefetch decision.
  It excluded Quest selection and model decoding. Calling less often changes the number of
  calls per step, so the per-call cost stays the same.

`out/learned-tables/` holds per-book `counts.csv`, `summary.csv` with wins and paired 95%
bootstrap intervals (10,000 resamples of whole books, seed 0), and two LaTeX tabulars
(`table7.tex`, `table8.tex`, require `booktabs`). Use `--force` to replace them.

Tables 7 and 8 in the report use the Linux CPU results from this shared training draw.
The five online models span at most 2.4 percentage points at any budget. The linear rule
beats LRU on all 20 books at each budget.

To measure the last column separately on an idle CUDA GPU, run
`uv run --locked --extra gpu kvmiss learned-cost`. It prints the device, software versions,
50 synchronized call times after three warm-ups, and their medians as JSON. This benchmark
uses 6,336 pages per layer, 127 selected pages, 256 cached pages and random weights.
It compiles the distance priority and uses two sorts for the rank priority. The measurements
depend on the hardware and software and leave the historical column unchanged.

## By hand

Each stage is a `uv run kvmiss --help` command. One replay, on the small real trace in the
tests (32 decode steps, 2 layers), writes one row per policy, budget and variant:

```bash
uv run kvmiss replay 1a --request pg19-dev-00-mini --traces tests/fixtures --out out/byhand --force
```

The same from Python, with requests, misses and cold misses in tokens:

```python
from kvmiss import accounting, traces
from kvmiss.replay import budgets, policies

streams = traces.load_streams("tests/fixtures/pg19-dev-00-mini")
slots = accounting.historical_slots(4096, unit=streams.unit)
print(policies.simulate(streams, "lru", slots).totals())  # 4,096 tokens per layer, LRU
print(budgets.equal_split(streams, 3072).totals())  # 3,072 tokens per layer
print(tuple(budgets.shared_pool(streams, 3072).totals()))  # the same memory as one pool
```

To add a policy, add its name to `POLICIES` and its kernel behind `simulate` in
`src/kvmiss/replay/policies.py`, with a case in `tests/test_policies.py`; the rules a cache follows
are in `src/kvmiss/accounting.py`.

## Live demo

```bash
uv run kvmiss demo
```

Needs a display and the traces that `./reproduce.sh` fetches. One held-out book
(`out/traces/pg19-test-06`, or a trace directory given as argument) replayed side by side: the
equal split and the shared pool with the same GPU memory, on a laptop CPU. Space pauses, the
left and right arrows change the budget (`--budget` sets the first one), up and down the speed;
`r` restarts, `f` is full screen, `q` quits.

## Files

- `manifests/requests.csv`: one row per request (10 dev, 20 held-out, 3 sanity, 36 new-domain).
  Prompt text is not stored; `uv run --group model-cpu kvmiss prompts --verify` rebuilds each
  prompt from its dataset and checks its hash. `manifests/*.sha256` list the published trace
  archives and their members.

Blocks: `1a` classic policies, `1b` learned eviction and prefetch, `1b-dev` its dev-book model
comparison, `2` budgets on held-out books, `2-newdomain` on new domains, `3` skipping on fixed
traces, `3-model` skipping with the full model, `4` sticky selection with the full model on the
dev books, where its bonus was chosen, `4-heldout` its frozen arms on the held-out books.

## Team

Maggie Sui, Luran Wang, Ilai Shraga, Marc Franquesa Monés, Daniel Freudenberger.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Models, datasets
and fonts keep their own terms.
