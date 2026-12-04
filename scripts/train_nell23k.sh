#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../camp/nell23k"
python pilot_run.py --dataset NELL23K --mode formal --seed "${1:?seed required}" --batch-size 512 --eval-batch-size 64 --epochs 80
