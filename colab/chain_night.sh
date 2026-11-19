#!/bin/sh
# One A100: score the cleaned 2-model ensemble if that is still missing, then resume the big Transformer from its
# last checkpoint and run its evaluations (colab/chain_big.sh). The log is written to local disk, where a Drive
# hiccup cannot fail the writes, and copied to Drive every minute while this script is alive.
R=/content/drive/MyDrive/franco-nlp/runs
DEV=/content/drive/MyDrive/franco-nlp/prepared/dev_records.parquet
LOG=/content/logs/chain_night.log
mkdir -p /content/logs
exec >> "$LOG" 2>&1
( while kill -0 $$ 2>/dev/null && sleep 60; do cp "$LOG" "$R/chain_night.log" 2>/dev/null; done ) &
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

[ -f "$R/ensemble/eval_dev_tf2_clean_beam4.json" ] || python -m scripts.evaluate \
    --checkpoint "$R/transformer_base_clean/best.pt" "$R/transformer_e8d4_clean/best.pt" --vocab /content/cache/vocab.json \
    --records "$DEV" --beam 4 --alpha 0.6 --batch-tokens 240000 --out "$R/ensemble/eval_dev_tf2_clean_beam4.json" \
    --hyps "$R/ensemble/dev_hyps_tf2_clean_beam4.jsonl"
STEPS=70000 MAX_TOKENS=48000 sh colab/chain_big.sh
cp "$LOG" "$R/chain_night.log"
