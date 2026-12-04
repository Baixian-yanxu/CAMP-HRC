#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../camp/nell995"
python pilot_run.py --dataset NELL995 --mode formal --seed "${1:?seed required}" --batch-size 256 --eval-batch-size 32 --epochs 50
