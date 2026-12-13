"""Greedy decoding with the Quest selector installed and a recorder that writes the trace.

    uv run kvmiss collect --request pg19-test-00            # one request, into out/traces/
    uv run kvmiss collect --model qwen3-0.6b --steps 8 ...  # a short smoke run

The prompt is prefilled densely, then every decode step attends to the 2,048 tokens Quest
selects in each layer; the recorder stores the selected page ids, the generated tokens and the
page scores. The models are pinned in `REGISTRY`. torch and transformers are imported only when a
function runs.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kvmiss import cli, prompts, quest, traces

# name -> (Hugging Face id, commit). The traces come from the first, whose pin is the prompts'
# tokenizer; the small one is for smoke runs.
REGISTRY = {
    "qwen3-30b-a3b": prompts.TOKENIZER,
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
}
DEFAULT = "qwen3-30b-a3b"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    revision: str | None = None


def spec_from_config(name: str, config) -> ModelSpec:
    """The spec of registry model `name`, shapes read from its transformers config."""
    hf_id, revision = REGISTRY[name]
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return ModelSpec(
        name=name,
        hf_id=hf_id,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=head_dim,
        revision=revision,
    )


def load_model(name: str = DEFAULT, dtype="bfloat16", device_map="auto"):
    """`(model, tokenizer, spec)` at the pinned revision, in evaluation mode. Every model is
    fetched from the Hugging Face Hub at a fixed commit, so a collection always starts from the
    same weights and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(REGISTRY)}")
    hf_id, revision = REGISTRY[name]
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, revision=revision, dtype=dtype, device_map=device_map
    ).eval()
    if (hf_id, revision) == prompts.TOKENIZER:
        tokenizer = prompts.tokenizer()  # loaded once, also to rebuild the prompts
    else:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    return model, tokenizer, spec_from_config(name, model.config)


def set_determinism() -> dict:
    """Pin the numerics of a run (no TF32, highest float32 matmul precision); returns the
    settings for the trace's metadata."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"allow_tf32": False, "float32_matmul_precision": "highest"}


def sdpa_backends(device=None) -> list:
    """The scaled-dot-product-attention backends to decode under on `device`."""
    import torch
    from torch.nn.attention import SDPBackend

    cuda = device.type == "cuda" if device is not None else torch.cuda.is_available()
    return [SDPBackend.EFFICIENT_ATTENTION] if cuda else [SDPBackend.MATH]


def environment() -> dict:
    """Library versions and GPU models, for the trace's metadata."""
    import torch
    import transformers

    env = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "sdpa_backends": [b.name for b in sdpa_backends()],
    }
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def eos_ids(model, tokenizer) -> list[int]:
    """The end-of-sequence ids greedy decoding suppresses, sorted."""
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids] if ids is not None else [])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(ids)


def prefill(model, prompt_ids: list[int], prefill_chunk: int = 4096):
    """Dense chunked prefill of `prompt_ids[:-1]` into a new cache, with no selector installed
    (dense even when a chunk has length 1); returns the cache."""
    import torch
    from transformers import DynamicCache

    quest.install(model, None)
    device = model.get_input_embeddings().weight.device
    cache = DynamicCache(config=model.config)
    ids = torch.tensor([prompt_ids], device=device)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(sdpa_backends(device)):
        for at in range(0, ids.shape[1] - 1, prefill_chunk):
            chunk = ids[:, at : min(at + prefill_chunk, ids.shape[1] - 1)]
            model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1)
    return cache


def decode(
    model,
    tokenizer,
    prompt_ids: list[int],
    decode_steps: int,
    selector,
    on_step=None,
    prefill_chunk: int = 4096,
) -> tuple[list[int], dict]:
    """`prefill`, then `decode_steps` greedy single-token steps
    from `prompt_ids[-1]` with `selector` installed (`None`: dense) and end-of-sequence
    suppressed. `on_step(step)` is called after each step. Returns the `decode_steps` generated
    ids and the timings `{"prefill_s", "decode_s"}`."""
    import torch

    if hasattr(selector, "reset"):
        selector.reset()
    device = model.get_input_embeddings().weight.device
    banned = eos_ids(model, tokenizer)
    timings, generated = {}, []
    start = time.time()
    cache = prefill(model, prompt_ids, prefill_chunk)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timings["prefill_s"] = time.time() - start
    step_args = dict(cache=cache, use_cache=True, logits_to_keep=1)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(sdpa_backends(device)):
        quest.install(model, selector)
        start = time.time()
        token = torch.tensor([prompt_ids[-1:]], device=device)
        for step in range(decode_steps):
            logits = model(input_ids=token, **step_args).logits[0, -1]
            logits[banned] = -torch.inf
            token = logits.argmax().view(1, 1)
            generated.append(token.item())
            if on_step is not None:
                on_step(step)
        timings["decode_s"] = time.time() - start
    return generated, timings


class TraceRecorder:
    """A recorder (see `quest.Quest`) that writes each layer's selection and page scores into the
    trace arrays of the current decode step; `next_step` is `decode`'s `on_step`."""

    def __init__(self, writer: traces.Writer, steps: int, layers: int, n_pages: int, pages: int):
        self.quest = writer.array("quest", (steps, layers, 1, n_pages), -1)
        self.scores = writer.array("quest_scores", (steps, layers, pages), -np.inf)
        self.step = 0

    def record(self, layer_idx: int, quest, quest_scores, **ignored) -> None:
        self.quest[self.step, layer_idx] = quest.cpu().numpy()
        scores = quest_scores.cpu().numpy()
        self.scores[self.step, layer_idx, : len(scores)] = scores

    def next_step(self, step: int) -> None:
        self.step = step + 1


def collect(
    model,
    tokenizer,
    spec,
    request: dict,
    prompt_ids: list[int],
    decode_steps: int,
    out_dir: Path,
    budget: int = 2048,
    page_size: int = traces.PAGE_SIZE,
    prefill_chunk: int = 4096,
    *,
    force: bool = False,
) -> Path:
    """Decode one request with `quest.Quest(budget, page_size, recorder)` and write its trace
    (`quest`, `tokens`, `quest_scores`) to `out_dir` through `traces.Writer`; returns the
    directory. `request` is its manifest row; the metadata holds `traces.REQUIRED_META`."""
    numerics = set_determinism()
    writer = traces.Writer(out_dir, force=force)
    pages = -(-(len(prompt_ids) + decode_steps) // page_size)
    recorder = TraceRecorder(writer, decode_steps, spec.num_layers, budget // page_size, pages)
    tokens = writer.array("tokens", (decode_steps,), -1)
    selector = quest.Quest(budget, page_size, recorder)
    generated, timings = decode(
        model, tokenizer, prompt_ids, decode_steps, selector, recorder.next_step, prefill_chunk
    )
    tokens[:] = generated
    meta = {
        **request,
        "model": spec.name,
        "hf_id": spec.hf_id,
        "model_revision": spec.revision,
        "dtype": str(model.dtype).removeprefix("torch."),
        "prompt_len": len(prompt_ids),
        "decode_steps": decode_steps,
        "budget": budget,
        "page_size": page_size,
        "num_layers": spec.num_layers,
        "num_kv_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "bytes_per_record": {
            "shared": 2 * spec.num_kv_heads * spec.head_dim * 2,
            "per_head": 2 * spec.head_dim * 2,
        },
        "decoding": "quest",
        "prefill_chunk": prefill_chunk,
        "numerics": numerics,
        "environment": environment(),
        "timings": timings,
    }
    return writer.close(meta)


def _request_row(request: str) -> dict:
    row = prompts.request_row(request)
    if row is None:
        raise ValueError(f"{request}: not in {prompts.MANIFEST}")
    return row


def run(
    request: str,
    *,
    traces_dir: Path = Path("out/traces"),
    force: bool = False,
    model: str = DEFAULT,
    steps: int | None = None,
    loaded=None,
) -> Path:
    """Collect one request of the manifest into `traces_dir/<request>`; returns that directory.
    `model` is a name of `REGISTRY` (`loaded`, if given, is its `load_model`); `steps`
    overrides the manifest's number of decode steps."""
    row = _request_row(request)
    lm, tokenizer, spec = loaded or load_model(model)
    prompt_ids = prompts.request_prompt(prompts.tokenizer(), row)
    steps = int(row["decode_steps"]) if steps is None else steps
    out_dir = Path(traces_dir) / request
    return collect(lm, tokenizer, spec, row, prompt_ids, steps, out_dir, force=force)


def _main(args) -> None:
    rows = [_request_row(r) for r in args.request] if args.request else prompts.read_manifest()
    loaded = load_model(args.model)
    for row in rows:
        out_dir = args.traces / row["request_id"]
        if traces.is_done(out_dir) and not args.force:
            print(f"{out_dir}: already collected (use --force to overwrite)", file=sys.stderr)
            continue
        path = run(
            row["request_id"],
            traces_dir=args.traces,
            force=args.force,
            steps=args.steps,
            loaded=loaded,
        )
        print(path, flush=True)


def main(argv=None) -> int:
    parser = cli.experiment_parser("kvmiss collect")
    parser.add_argument("--model", choices=list(REGISTRY), default=DEFAULT)
    parser.add_argument("--steps", type=int, help="decode steps (default: the manifest's)")
    return cli.exit_code(_main, parser.parse_args(argv))
