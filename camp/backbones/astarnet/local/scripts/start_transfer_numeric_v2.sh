#!/usr/bin/env bash
# v2 post-TEST numerical audit ONLY. Never modifies the original HRC reports.
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/astarnet_cuda118_env.sh
export PYTHONPATH="$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
PY="$HOME/miniconda3/envs/astarnet_hrc/bin/python"
test -x "$PY"
mkdir -p logs
"$PY" - <<'PY'
from pathlib import Path
from common import ROOT, sha256, read_json, TEST_FILE
expected="3a02fae810e33d05930996eca1edf5529c5f5c4af98d736339051087b677e412"
assert sha256(TEST_FILE)==expected, "TEST_SHA_MISMATCH"
manifest=read_json(ROOT/"FROZEN_VALID_MANIFEST.json")
assert manifest["status"]=="TRANSFER_FIVE_VALID_FROZEN_TEST_UNLOCKED"
pilot=read_json(ROOT/"logs"/"NUMERIC_V2_PILOT_PASS.json")
assert pilot["status"]=="ASTARNET_NUMERIC_V2_VALID_PILOT_PASS"
assert pilot["seed"]==3101 and pilot["split"]=="valid"
assert pilot["inactive_rank_identity_pass"] and pilot["raw_rank_exact_replay_pass"]
for name, h in pilot["source_hashes"].items():
    assert sha256(ROOT/name)==h, "PILOT_CODE_CHANGED: "+name
for seed in (3101,3102,3103,3104,3105):
    for split in ("valid","test"):
        assert not (ROOT/"runs"/("seed_%d"%seed)/
                    ("%s_numeric_audit_v2"%split)).exists(), "V2_ALREADY_STARTED"
print("NUMERIC_V2_LAUNCH_GATE_PASS",flush=True)
PY
check_gpu() {
  local gpu="$1" free
  free="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  [[ "$free" =~ ^[0-9]+$ ]] || { echo "ERROR_GPU_QUERY_$gpu"; return 2; }
  echo "NUMERIC_V2_GPU${gpu}_FREE_MIB=$free" >&2
  ((free>=12000)) || { echo "STOP_GPU_${gpu}_BELOW_12000_MIB"; return 2; }
}
for gpu in 5 6 7;do check_gpu "$gpu";done

phase_valid() {
  local gpu="$1" seed;shift
  for seed in "$@";do
    check_gpu "$gpu"
    echo "AUDIT_V2_VALID_START_SEED=$seed PHYSICAL_GPU=$gpu" >&2
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/transfer_numeric_v2.py \
      --seed "$seed" --split valid --batch-size 1 \
      > "logs/numeric_v2_seed_${seed}_gpu${gpu}_valid.log" 2>&1
    echo "AUDIT_V2_VALID_COMPLETE_SEED=$seed" >&2
  done
}
phase_test() {
  local gpu="$1" seed;shift
  for seed in "$@";do
    check_gpu "$gpu"
    echo "AUDIT_V2_TEST_START_SEED=$seed PHYSICAL_GPU=$gpu" >&2
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/transfer_numeric_v2.py \
      --seed "$seed" --split test --batch-size 1 \
      > "logs/numeric_v2_seed_${seed}_gpu${gpu}_test.log" 2>&1
    echo "AUDIT_V2_TEST_COMPLETE_SEED=$seed" >&2
  done
}

# VALID numeric audit is completed on all 5 fixed checkpoints BEFORE the
# post-hoc TEST numeric audit. Neither phase trains or changes model weights.
phase_valid 5 3101 3104 &
VP5=$!
phase_valid 6 3102 3105 &
VP6=$!
phase_valid 7 3103 &
VP7=$!
STATUS=0
wait "$VP5" || STATUS=1
wait "$VP6" || STATUS=1
wait "$VP7" || STATUS=1
if ((STATUS!=0));then
  echo "STOP_VALID_NUMERIC_AUDIT_FAILED_INSPECT_LOGS"
  exit 3
fi
"$PY" - <<'PY'
from common import ROOT, read_json
for s in (3101,3102,3103,3104,3105):
    p=ROOT/"runs"/("seed_%d"%s)/"valid_numeric_audit_v2"/"VALID_NUMERIC_V2_REPORT.json"
    assert read_json(p)["status"]=="ASTARNET_HRC_NUMERICAL_V2_VALID_PASS"
print("ALL_FIVE_VALID_NUMERIC_V2_GATED_PASS",flush=True)
PY

phase_test 5 3101 3104 &
TP5=$!
phase_test 6 3102 3105 &
TP6=$!
phase_test 7 3103 &
TP7=$!
STATUS=0
wait "$TP5" || STATUS=1
wait "$TP6" || STATUS=1
wait "$TP7" || STATUS=1
if ((STATUS!=0));then
  echo "STOP_TEST_NUMERIC_AUDIT_FAILED_INSPECT_LOGS"
  exit 4
fi
"$PY" -u scripts/transfer_numeric_v2_summary.py
echo "ASTARNET_NUMERIC_V2_FIVE_SEED_VALID_AND_TEST_AUDIT_COMPLETE"
