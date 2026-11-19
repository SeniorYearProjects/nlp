#!/bin/sh
# Big Transformer (768 wide, 12+4 layers) from scratch on the filtered training set with EMA weights, then dev scores
# for it alone and in ensembles with the two cleaned medium models.
# Usage: STEPS=n MAX_TOKENS=n sh colab/chain_big.sh
R=/content/drive/MyDrive/franco-nlp/runs
DEV=/content/drive/MyDrive/franco-nlp/prepared/dev_records.parquet
OUT="$R/transformer_big"
EVAL="python -m scripts.evaluate --vocab /content/cache/vocab.json --records $DEV"
BEAM="--beam 4 --alpha 0.6 --batch-tokens 240000"
MEDIUM="$R/transformer_e8d4_clean/best.pt $R/transformer_base_clean/best.pt"
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

attempt=1
until python -m scripts.train --cache /content/cache --out "$OUT" --dim 768 --heads 12 --ff 3072 --enc-layers 12 \
    --dec-layers 4 --lr 5e-4 --warmup 4000 --max-tokens "${MAX_TOKENS:-48000}" --max-steps "${STEPS:-60000}" \
    --eval-every 2500 --save-every-min 10 --ema 0.9998 --keep "$R/filter_e8d4/keep.npy" --seed 5; do
    echo "TRAIN_EXIT code=$? attempt=$attempt $(date +%H:%M:%S)"
    free -g | head -2
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    [ "$attempt" -ge 5 ] && exit 1
    attempt=$((attempt + 1))
    sleep 60
done

$EVAL --checkpoint "$OUT/best.pt" --batch-tokens 120000 --out "$OUT/eval_dev_greedy.json" --hyps "$OUT/dev_hyps_greedy.jsonl"
$EVAL --checkpoint "$OUT/best.pt" $BEAM --out "$OUT/eval_dev_beam4.json"
$EVAL --checkpoint "$OUT/best.pt" $MEDIUM $BEAM --out "$R/ensemble/eval_dev_big3_beam4.json" \
    --hyps "$R/ensemble/dev_hyps_big3_beam4.jsonl"
$EVAL --checkpoint "$OUT/best.pt" $MEDIUM --weights 2 1 1 $BEAM --out "$R/ensemble/eval_dev_big3_w211_beam4.json" \
    --hyps "$R/ensemble/dev_hyps_big3_w211_beam4.jsonl"
$EVAL --checkpoint "$OUT/best.pt" $MEDIUM $BEAM --mbr --out "$R/ensemble/eval_dev_big3_mbr_beam4.json" \
    --hyps "$R/ensemble/dev_hyps_big3_mbr_beam4.jsonl"
for medium in transformer_e8d4_clean transformer_base_clean; do
    $EVAL --checkpoint "$R/$medium/last.pt" --batch-tokens 120000 --out "$R/$medium/eval_dev_greedy_last.json"
done
touch "$OUT/DONE"
echo CHAIN_COMPLETE
