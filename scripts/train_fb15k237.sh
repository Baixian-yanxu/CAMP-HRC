#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../camp/fb15k237"
python train_fb5.py --mode formal --seed "${1:?seed required}" --batch-size 512 --valid-batch 256 --out "${2:?output directory required}"
