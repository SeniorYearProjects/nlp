#!/bin/sh
# Continue the big Transformer to $STEPS, score the final ensemble (big model + final checkpoints of the two cleaned
# medium models, beam 4 + MBR) on dev and on the held-out test split, then package the final checkpoints without
# optimizer state. The log is written to local disk and copied to Drive every minute while this script is alive.
R=/content/drive/MyDrive/franco-nlp/runs
P=/content/drive/MyDrive/franco-nlp/prepared
OUT="$R/transformer_big"
LOG=/content/logs/chain_more.log
mkdir -p /content/logs
exec >> "$LOG" 2>&1
( while kill -0 $$ 2>/dev/null && sleep 60; do cp "$LOG" "$R/chain_more.log" 2>/dev/null; done ) &
cd /content/work || exit 1
[ -d /content/cache ] || cp -r /content/drive/MyDrive/franco-nlp/cache /content/cache

attempt=1
until python -m scripts.train --cache /content/cache --out "$OUT" --dim 768 --heads 12 --ff 3072 --enc-layers 12 \
    --dec-layers 4 --lr 5e-4 --warmup 4000 --max-tokens 48000 --max-steps "${STEPS:-95000}" --eval-every 2500 \
    --save-every-min 10 --ema 0.9998 --keep "$R/filter_e8d4/keep.npy" --seed 5; do
    echo "TRAIN_EXIT code=$? attempt=$attempt $(date +%H:%M:%S)"
    [ "$attempt" -ge 5 ] && exit 1
    attempt=$((attempt + 1))
    sleep 60
done

EVAL="python -m scripts.evaluate --vocab /content/cache/vocab.json"
FINAL="$OUT/best.pt $R/transformer_e8d4_clean/last.pt $R/transformer_base_clean/last.pt"
$EVAL --records "$P/dev_records.parquet" --checkpoint "$OUT/best.pt" --batch-tokens 120000 \
    --out "$OUT/eval_dev_greedy_${STEPS:-95000}.json"
$EVAL --records "$P/dev_records.parquet" --checkpoint $FINAL --beam 4 --alpha 0.6 --mbr --batch-tokens 240000 \
    --out "$R/ensemble/eval_dev_final_mbr_beam4.json" --hyps "$R/ensemble/dev_hyps_final_mbr_beam4.jsonl"
$EVAL --records "$P/test_records.parquet" --checkpoint $FINAL --beam 4 --alpha 0.6 --mbr --batch-tokens 240000 \
    --out "$R/ensemble/eval_test_final_mbr_beam4.json" --hyps "$R/ensemble/test_hyps_final_mbr_beam4.jsonl"

python - <<EOF
import os, shutil, torch
final = "$R/final"
os.makedirs(final, exist_ok=True)
for name, path in [("transformer_big", "$OUT/best.pt"), ("transformer_e8d4_clean", "$R/transformer_e8d4_clean/last.pt"),
                   ("transformer_base_clean", "$R/transformer_base_clean/last.pt")]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    torch.save({k: checkpoint[k] for k in ("kind", "config", "state", "step") if k in checkpoint}, f"{final}/{name}.pt")
    print("packaged", name, "step", checkpoint.get("step"))
shutil.copy("/content/cache/vocab.json", f"{final}/vocab.json")
EOF
echo CHAIN_COMPLETE
cp "$LOG" "$R/chain_more.log"
