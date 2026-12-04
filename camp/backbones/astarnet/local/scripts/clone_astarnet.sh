#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/vendor/AStarNet"
mkdir -p "$ROOT/vendor"
if [[ -d "$DEST/.git" ]]; then
  echo "A*Net repository already exists: $DEST"
else
  git clone https://github.com/DeepGraphLearning/AStarNet.git "$DEST"
fi
dirty="$(git -C "$DEST" status --porcelain)"
if [[ -n "$dirty" ]]; then
  echo "ERROR: official A*Net checkout is dirty; refusing to train."
  echo "$dirty"
  exit 3
fi
git -C "$DEST" rev-parse HEAD | tee "$ROOT/vendor/ASTARNET_UPSTREAM_COMMIT.txt"
test -f "$DEST/reasoning/model.py"
test -f "$DEST/config/transductive/wn18rr_astarnet.yaml"
echo "OFFICIAL_ASTARNET_SOURCE_READY"
