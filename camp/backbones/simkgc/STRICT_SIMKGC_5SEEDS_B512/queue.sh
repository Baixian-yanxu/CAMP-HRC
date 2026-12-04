#!/bin/bash
set -euo pipefail

D="$1"
S="$2"
P="$3"
DATA="$4"
BERT="$5"
RUN="$6"

export CUDA_VISIBLE_DEVICES=5,6
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

cd "$S"

echo "START_GPU5_GPU6_FULL_BATCH512_SMOKE"

"$P" -B -u "$RUN/smoke.py" "$S" "$DATA" "$BERT" "$RUN/smoke_only" > "$RUN/smoke.log" 2>&1 || {
    echo "STOP_SMOKE_FAILED"
    tail -n 35 "$RUN/smoke.log"
    exit 11
}

grep -q "GLOBAL_BATCH512_GPU5_GPU6_FORWARD_BACKWARD_PASS" "$RUN/smoke.log"

echo "SMOKE_PASS_BEGIN_FORMAL_FIVE_SEEDS"

for SEED in 42 43 44 45 46; do
    OUT="$RUN/seed${SEED}"

    test ! -e "$OUT" || {
        echo "STOP_EXISTING_SEED_${SEED}"
        exit 12
    }

    mkdir "$OUT"

    echo "START_SEED_${SEED}_EPOCH50_BATCH512"

    PYTHONHASHSEED="$SEED" "$P" -B -u main.py \
      --model-dir "$OUT" \
      --pretrained-model "$BERT" \
      --pooling mean \
      --lr 5e-5 \
      --use-link-graph \
      --train-path "$DATA/train.txt.json" \
      --valid-path "$DATA/valid.txt.json" \
      --task WN18RR \
      --batch-size 512 \
      --print-freq 20 \
      --additive-margin 0.02 \
      --use-amp \
      --use-self-negative \
      --pre-batch 0 \
      --finetune-t \
      --epochs 50 \
      --workers 4 \
      --max-to-keep 3 \
      --seed "$SEED" \
      > "$OUT/train_valid.log" 2>&1 || {
        echo "STOP_TRAIN_FAILED_SEED_${SEED}"
        tail -n 35 "$OUT/train_valid.log"
        exit 13
    }

    test -s "$OUT/model_best.mdl"
    test -s "$OUT/model_last.mdl"

    sha256sum "$OUT/model_best.mdl" > "$OUT/BEST_SHA256.txt"

    echo "FINISHED_SEED_${SEED}_CHECKPOINT_SAVED"
done

echo "ALL_FIVE_SEEDS_TRAIN_VALID_COMPLETE_NO_TEST"
