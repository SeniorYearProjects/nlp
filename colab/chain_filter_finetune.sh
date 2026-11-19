#!/bin/sh
# Machine A: score every training pair with the best Transformer, drop the noisiest 5%, fine-tune on the rest.
set -e
R=/content/drive/MyDrive/franco-nlp/runs
DEV=/content/drive/MyDrive/franco-nlp/prepared/dev_records.parquet
cd /content/work
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

[ -f "$R/filter_e8d4/keep.npy" ] || python -m scripts.score_pairs --checkpoint "$R/transformer_e8d4/best.pt" --cache /content/cache --out "$R/filter_e8d4" --drop 0.05

python -m scripts.train --cache /content/cache --out "$R/transformer_e8d4_clean" --enc-layers 8 --dec-layers 4 --seed 3 \
    --max-tokens 48000 --max-steps 25000 --lr 3e-4 --warmup 1000 --eval-every 2500 --save-every-min 10 \
    --keep "$R/filter_e8d4/keep.npy" --init "$R/transformer_e8d4/best.pt"

python -m scripts.evaluate --checkpoint "$R/transformer_e8d4_clean/best.pt" --vocab /content/cache/vocab.json --records "$DEV" \
    --batch-tokens 120000 --out "$R/transformer_e8d4_clean/eval_dev_greedy.json" --hyps "$R/transformer_e8d4_clean/dev_hyps_greedy.jsonl"
touch "$R/transformer_e8d4_clean/DONE"
echo CHAIN_COMPLETE
