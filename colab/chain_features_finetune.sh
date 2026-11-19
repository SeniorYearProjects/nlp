#!/bin/sh
# Machine B: BiLSTM input-feature comparison on a fixed 1M-segment subset, error analysis, then fine-tune the
# 6+6 Transformer on the filtered data (keep list written by Machine A) and score the cleaned ensemble.
R=/content/drive/MyDrive/franco-nlp/runs
DEV=/content/drive/MyDrive/franco-nlp/prepared/dev_records.parquet
EVAL="python -m scripts.evaluate --vocab /content/cache/vocab.json --records $DEV"
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

for features in onehot embed ngram charword; do
    out="$R/features/lstm_$features"
    python -m scripts.train --cache /content/cache --out "$out" --model lstm --features "$features" --emb 256 --hidden 512 \
        --enc-layers 2 --dec-layers 2 --dropout 0.2 --lr 1e-3 --warmup 1000 --max-tokens 32000 --max-steps 12000 \
        --eval-every 3000 --save-every-min 10 --train-limit 1000000
    $EVAL --checkpoint "$out/best.pt" --batch-tokens 120000 --out "$out/eval_dev_greedy.json"
done

python -m scripts.analyze_errors --records "$DEV" --hyps "$R/transformer_e8d4/dev_hyps_greedy.jsonl" \
    --out "$R/transformer_e8d4/error_analysis_dev.json" > /dev/null

while [ ! -f "$R/filter_e8d4/keep.npy" ]; do sleep 60; done
python -m scripts.train --cache /content/cache --out "$R/transformer_base_clean" --seed 4 \
    --max-tokens 48000 --max-steps 25000 --lr 3e-4 --warmup 1000 --eval-every 2500 --save-every-min 10 \
    --keep "$R/filter_e8d4/keep.npy" --init "$R/transformer_base/best.pt"
$EVAL --checkpoint "$R/transformer_base_clean/best.pt" --batch-tokens 120000 --out "$R/transformer_base_clean/eval_dev_greedy.json"

while [ ! -f "$R/transformer_e8d4_clean/DONE" ]; do sleep 60; done
$EVAL --checkpoint "$R/transformer_base_clean/best.pt" "$R/transformer_e8d4_clean/best.pt" --beam 4 --alpha 0.6 \
    --batch-tokens 240000 --out "$R/ensemble/eval_dev_tf2_clean_beam4.json" --hyps "$R/ensemble/dev_hyps_tf2_clean_beam4.jsonl"
echo CHAIN_COMPLETE
