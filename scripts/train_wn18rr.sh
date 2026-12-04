#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../camp/wn18rr"
python train_wn15.py --mode formal --seed "${1:?seed required}" --batch-size 512 --out "${2:?output directory required}"
