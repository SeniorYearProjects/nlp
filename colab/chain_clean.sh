#!/bin/sh
# One A100: build test-shaped keep lists (Latin-script input, Arabic-script output, length-aware loss filter), score
# the current final ensemble on test-shaped dev records with and without the Latin ban, fine-tune all three final
# models on the clean pairs, score the fine-tuned ensemble on dev and the held-out test split, and package it.
# The log is written to local disk and copied to Drive every minute while this script is alive.
# Usage: STEPS=n sh colab/chain_clean.sh
R=/content/drive/MyDrive/franco-nlp/runs
P=/content/drive/MyDrive/franco-nlp/prepared
C="$R/clean"
LOG=/content/logs/chain_clean.log
mkdir -p /content/logs
exec >> "$LOG" 2>&1
( while kill -0 $$ 2>/dev/null && sleep 60; do cp "$LOG" "$R/chain_clean.log" 2>/dev/null; done ) &
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

EVAL="python -m scripts.evaluate --vocab /content/cache/vocab.json --testlike"
FINAL="$R/final/transformer_big.pt $R/final/transformer_e8d4_clean.pt $R/final/transformer_base_clean.pt"
DECODE="--beam 4 --alpha 0.6 --mbr --batch-tokens 240000"

[ -f "$C/keep.npy" ] || python -m scripts.clean_pairs --prepared "$P" --scores "$R/filter_e8d4/scores.npy" --drop 0.05 \
    --out "$C" || exit 1

[ -f "$C/eval_dev_final_latin.json" ] || $EVAL --records "$P/dev_records.parquet" --checkpoint $FINAL $DECODE \
    --out "$C/eval_dev_final_latin.json"
[ -f "$C/eval_dev_final_arabic.json" ] || $EVAL --records "$P/dev_records.parquet" --checkpoint $FINAL $DECODE \
    --arabic-only --out "$C/eval_dev_final_arabic.json" --hyps "$C/dev_hyps_final_arabic.jsonl"

finetune() {  # name init_checkpoint seed lr [architecture flags...]
    name=$1 init=$2 seed=$3 lr=$4
    shift 4
    attempt=1
    until python -m scripts.train --cache /content/cache --out "$C/$name" "$@" --lr "$lr" --warmup 1000 \
        --max-tokens 48000 --max-steps "${STEPS:-20000}" --eval-every 2500 --save-every-min 10 --seed "$seed" \
        --keep "$C/keep.npy" --dev-keep "$C/dev_keep.npy" --init "$init"; do
        echo "TRAIN_EXIT $name code=$? attempt=$attempt $(date +%H:%M:%S)"
        [ "$attempt" -ge 5 ] && return 1
        attempt=$((attempt + 1))
        sleep 60
    done
}

finetune big "$R/final/transformer_big.pt" 11 2e-4 --dim 768 --heads 12 --ff 3072 --enc-layers 12 --dec-layers 4 \
    --ema 0.9998 || exit 1
finetune e8d4 "$R/final/transformer_e8d4_clean.pt" 12 3e-4 --enc-layers 8 --dec-layers 4 || exit 1
finetune base "$R/final/transformer_base_clean.pt" 13 3e-4 || exit 1

for which in best last; do
    $EVAL --records "$P/dev_records.parquet" --checkpoint "$C/big/best.pt" "$C/e8d4/$which.pt" "$C/base/$which.pt" \
        $DECODE --arabic-only --out "$C/eval_dev_clean3_$which.json" --hyps "$C/dev_hyps_clean3_$which.jsonl"
done
for name in big e8d4 base; do
    $EVAL --records "$P/dev_records.parquet" --checkpoint "$C/$name/best.pt" --arabic-only --batch-tokens 120000 \
        --out "$C/$name/eval_dev_greedy.json"
done
$EVAL --records "$P/test_records.parquet" --checkpoint $FINAL $DECODE --arabic-only \
    --out "$C/eval_test_final_arabic.json"
$EVAL --records "$P/test_records.parquet" --checkpoint "$C/big/best.pt" "$C/e8d4/last.pt" "$C/base/last.pt" $DECODE \
    --arabic-only --out "$C/eval_test_clean3_last.json"

python - <<EOF
import os, shutil, torch
final = "$C/final"
os.makedirs(final, exist_ok=True)
for name, path in [("transformer_big", "$C/big/best.pt"), ("transformer_e8d4", "$C/e8d4/last.pt"),
                   ("transformer_base", "$C/base/last.pt")]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    torch.save({k: checkpoint[k] for k in ("kind", "config", "state", "step") if k in checkpoint}, f"{final}/{name}.pt")
    print("packaged", name, "step", checkpoint.get("step"))
shutil.copy("/content/cache/vocab.json", f"{final}/vocab.json")
EOF
echo CHAIN_COMPLETE
cp "$LOG" "$R/chain_clean.log"
