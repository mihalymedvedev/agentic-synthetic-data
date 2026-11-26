#!/usr/bin/env bash
# Quantize the generators once and save them under models/, so later runs load the small copy.
# Usage: scripts/save_models.sh [z-image-turbo] [flux3-klein]
# flux3-klein is gated: accept the licence on its Hugging Face page and run `hf auth login` first.
set -euo pipefail
cd "$(dirname "$0")/.."

targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(z-image-turbo)

for t in "${targets[@]}"; do
  case "$t" in
    z-image-turbo) uv run mflux-save --model z-image-turbo -q 8 --path models/z-image-turbo-q8 ;;
    flux3-klein)   uv run mflux-save --model flux3-image-klein -q 8 --path models/flux3-klein-q8 ;;
    *) echo "unknown model: $t" >&2; exit 2 ;;
  esac
done
