#!/usr/bin/env bash
# Rerun the experiments from the published traces. Needs only uv (https://docs.astral.sh/uv/).
#   ./reproduce.sh              download the page-id traces, replay a subset, draw the figures
#   ./reproduce.sh --full [--jobs N]
#   ./reproduce.sh --gpu [--smoke]
#   ./reproduce.sh --help       every option
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
    echo "reproduce.sh: uv is not installed; see https://docs.astral.sh/uv/" >&2
    exit 127
fi

full=0
gpu=0
listing=0
for arg in "$@"; do
    case $arg in
        --full) full=1 ;;
        --gpu) gpu=1 ;;
        --dry-run | --help | -h) listing=1 ;;
    esac
done
if [[ $full == 1 && $gpu == 1 ]]; then
    echo "reproduce.sh: --full and --gpu are separate tiers; give one of them." >&2
    exit 2
fi
sync=(--locked --inexact)
# The model packages are installed only when a tier that needs them really runs: the GPU tier
# for the model, the full tier for the CPU torch of the dev-book model comparison.
if [[ $listing == 0 ]]; then
    if [[ $gpu == 1 ]]; then sync+=(--extra gpu); fi
    if [[ $full == 1 ]]; then sync+=(--group model-cpu); fi
fi

# Listing the options or the stages installs nothing new.
if [[ $listing == 1 && -x .venv/bin/kvmiss ]]; then
    exec uv run --no-sync python -m kvmiss.reproduce "$@"
fi

echo "reproduce.sh: preparing the environment (the first run downloads the packages) ..." >&2
if ! uv sync --quiet "${sync[@]}"; then
    echo "reproduce.sh: installing the environment failed (uv sync ${sync[*]}); nothing was run." >&2
    exit 1
fi
exec uv run --no-sync python -m kvmiss.reproduce "$@"
