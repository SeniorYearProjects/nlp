#!/bin/sh
# One A100: a second big Transformer trained from scratch on the clean keep list written by colab/chain_clean.sh,
# then scored alone and as a fourth member next to the three fine-tuned models.
# The log is written to local disk and copied to Drive every minute while this script is alive.
# Usage: STEPS=n sh colab/chain_scratch.sh
R=/content/drive/MyDrive/franco-nlp/runs
P=/content/drive/MyDrive/franco-nlp/prepared
C="$R/clean"
OUT="$C/big_scratch"
LOG=/content/logs/chain_scratch.log
mkdir -p /content/logs
exec >> "$LOG" 2>&1
( while kill -0 $$ 2>/dev/null && sleep 60; do cp "$LOG" "$R/chain_scratch.log" 2>/dev/null; done ) &
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

while [ ! -f "$C/dev_keep.npy" ]; do sleep 60; done
attempt=1
until python -m scripts.train --cache /content/cache --out "$OUT" --dim 768 --heads 12 --ff 3072 --enc-layers 12 \
    --dec-layers 4 --lr 5e-4 --warmup 4000 --max-tokens 48000 --max-steps "${STEPS:-150000}" --eval-every 2500 \
    --save-every-min 10 --ema 0.9998 --keep "$C/keep.npy" --dev-keep "$C/dev_keep.npy" --seed 21; do
    echo "TRAIN_EXIT code=$? attempt=$attempt $(date +%H:%M:%S)"
    [ "$attempt" -ge 5 ] && exit 1
    attempt=$((attempt + 1))
    sleep 60
done

EVAL="python -m scripts.evaluate --vocab /content/cache/vocab.json --testlike --records $P/dev_records.parquet"
$EVAL --checkpoint "$OUT/best.pt" --arabic-only --batch-tokens 120000 --out "$OUT/eval_dev_greedy.json"
while [ ! -f "$C/eval_dev_clean3_last.json" ]; do sleep 60; done
$EVAL --checkpoint "$OUT/best.pt" "$C/big/best.pt" "$C/e8d4/last.pt" "$C/base/last.pt" --beam 4 --alpha 0.6 --mbr \
    --batch-tokens 240000 --arabic-only --out "$C/eval_dev_clean4.json" --hyps "$C/dev_hyps_clean4.jsonl"
$EVAL --checkpoint "$OUT/best.pt" "$C/big/best.pt" --beam 4 --alpha 0.6 --mbr --batch-tokens 240000 --arabic-only \
    --out "$C/eval_dev_big2.json"
echo CHAIN_COMPLETE
cp "$LOG" "$R/chain_scratch.log"
