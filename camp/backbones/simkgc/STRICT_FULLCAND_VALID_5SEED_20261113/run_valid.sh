#!/bin/bash
set -euo pipefail

P="$1"
D="$2"
N="$3"
DATA="$4"
CODE="$5"
O="$6"

export CUDA_VISIBLE_DEVICES=5
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$CODE"

for MODE in RAW OFFICIAL_GRAPH; do
    if [ "$MODE" = "RAW" ]; then
        WEIGHT="0.0"
    else
        WEIGHT="0.05"
    fi

    for SEED in 42 43 44 45 46; do

        if [ "$SEED" = "46" ]; then
            BEST="$N/seed46_RETRAIN_B512/model_best.mdl"
        else
            BEST="$N/seed${SEED}/model_best.mdl"
        fi

        DIR="$O/${MODE}_seed${SEED}"
        mkdir "$DIR"
        ln -s "$BEST" "$DIR/model_best.mdl"

        echo "BEGIN_VALID MODE=$MODE SEED=$SEED"

        "$P" -B -u "$O/eval_launcher.py" "$CODE/evaluate.py" \
            --task WN18RR \
            --is-test \
            --eval-model-path "$DIR/model_best.mdl" \
            --train-path "$DATA/train.txt.json" \
            --valid-path "$DATA/valid.txt.json" \
            --neighbor-weight "$WEIGHT" \
            --rerank-n-hop 5 \
            --batch-size 256 \
            --max-num-tokens 50 \
            > "$DIR/VALID.log" 2>&1

        test -s "$DIR/metrics_valid.txt.json_model_best.mdl"
        test -s "$DIR/eval_valid.txt.json_forward_model_best.mdl"
        test -s "$DIR/eval_valid.txt.json_backward_model_best.mdl"

        echo "VALID_EVAL_FINISHED MODE=$MODE SEED=$SEED"

        df -h "$O" | tail -n 1
    done
done

echo "SIM5_OFFICIAL_RAW_GRAPH_VALID_10_OF_10_FINISHED"
echo "NO_TEST_DATA_OPENED"
