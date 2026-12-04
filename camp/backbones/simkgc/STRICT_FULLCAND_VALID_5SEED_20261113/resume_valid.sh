#!/bin/bash
set -euo pipefail

P="$1"
N="$2"
DATA="$3"
CODE="$4"
O="$5"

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
        WEIGHT=0.0
    else
        WEIGHT=0.05
    fi

    for SEED in 42 43 44 45 46; do

        if [ "$SEED" = 46 ]; then
            BEST="$N/seed46_RETRAIN_B512/model_best.mdl"
        else
            BEST="$N/seed${SEED}/model_best.mdl"
        fi

        DIR="$O/${MODE}_seed${SEED}"
        mkdir -p "$DIR"

        LINK="$DIR/model_best.mdl"

        if [ -L "$LINK" ]; then
            test "$(readlink -f "$LINK")" = \
                 "$(readlink -f "$BEST")" || {
                echo "STOP_CHECKPOINT_LINK_MISMATCH"
                exit 1
            }
        elif [ ! -e "$LINK" ]; then
            ln -s "$BEST" "$LINK"
        else
            echo "STOP_UNEXPECTED_CHECKPOINT_FILE"
            exit 1
        fi

        MET="$DIR/metrics_valid.txt.json_model_best.mdl.json"
        FWD="$DIR/eval_valid.txt.json_forward_model_best.mdl.json"
        BWD="$DIR/eval_valid.txt.json_backward_model_best.mdl.json"

        if [ -s "$MET" ] && \
           [ -s "$FWD" ] && \
           [ -s "$BWD" ]; then

            "$P" -B "$O/verify_valid.py" "$DIR"

            echo "VALID_ALREADY_COMPLETE MODE=$MODE SEED=$SEED"
            continue
        fi

        echo "BEGIN_VALID MODE=$MODE SEED=$SEED"

        "$P" -B -u "$O/eval_launcher.py" "$CODE/evaluate.py" \
            --task WN18RR \
            --is-test \
            --eval-model-path "$LINK" \
            --train-path "$DATA/train.txt.json" \
            --valid-path "$DATA/valid.txt.json" \
            --neighbor-weight "$WEIGHT" \
            --rerank-n-hop 5 \
            --batch-size 256 \
            --max-num-tokens 50 \
            > "$DIR/VALID.log" 2>&1

        "$P" -B "$O/verify_valid.py" "$DIR"

        echo "VALID_EVAL_FINISHED MODE=$MODE SEED=$SEED"

        FREE=$(df -Pk "$O" | awk 'NR==2 {print $4}')

        test "$FREE" -gt 10485760 || {
            echo "STOP_DISK_BELOW_10G"
            exit 1
        }

    done
done

echo "SIM5_RAW_GRAPH_VALID_10_OF_10_PASS"
echo "TEST_NOT_OPENED"
