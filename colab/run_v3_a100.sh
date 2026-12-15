#!/usr/bin/env bash
# Modular A100-80GB runner for the Conformer-v3 upgrade plan (Priorities 1-4).
# Usage:
#   bash colab/run_v3_a100.sh <stage>
# Stages:
#   p1_eval       - Priority 1: zero-training cross-vocab ensemble & MBR/diverse/chunk-MBR sweep on dev
#   p2_data       - Priority 2a: 768-char paragraph-packed data prep + encode (reusing 753 vocab) + ensemble NLL clean
#   p2_train_v2   - Priority 2b: Phase 3 long-context cooldown continuing conformer_v2
#   p2_train_s2   - Priority 2c: Phase 3 long-context cooldown continuing conformer_seed2
#   p3_v3         - Priority 3a: train Conformer-v3 (NoPE cross-attn, GLU k=11 all enc, causal dec k=5, Franco aug)
#   p3_large      - Priority 3b: train Conformer-Large (~294M, dim=1024, 14+6, qk-norm, WSD)
#   p4_r2l        - Priority 4: train 127M Conformer R2L reranker (--reverse-target)
#
# Override paths via environment variables before invoking, e.g.:
#   DATA_CSV=/content/data/dataset.csv MODEL_DIR=/content/hf_model bash colab/run_v3_a100.sh p2_data

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAGE="${1:-help}"
WORK="${WORK:-/content/v3_work}"
DATA_CSV="${DATA_CSV:-/content/data/dataset.csv}"
MODEL_DIR="${MODEL_DIR:-/content/hf_model}"
SYNC_ROOT="${SYNC_ROOT:-}"

CF_VOCAB="${CF_VOCAB:-$MODEL_DIR/conformer_v2/vocab.json}"
CF_V2="${CF_V2:-$MODEL_DIR/conformer_v2/best.pt}"
CF_S2="${CF_S2:-$MODEL_DIR/conformer_seed2/best.pt}"
TF_VOCAB="${TF_VOCAB:-$MODEL_DIR/final/vocab.json}"
TF_BIG="${TF_BIG:-$MODEL_DIR/final/transformer_big_ft.pt}"
TF_BIG2="${TF_BIG2:-$MODEL_DIR/final/transformer_big2_ft.pt}"

MAX_LEN="${MAX_LEN:-768}"
PREP_DIR="$WORK/prepared_p${MAX_LEN}"
CACHE_DIR="$WORK/cache_p${MAX_LEN}"
CLEAN_DIR="$WORK/clean_p${MAX_LEN}"
NLL_DIR="$WORK/nll_ens_p${MAX_LEN}"
ULTRA_DIR="$WORK/clean_ultra_p${MAX_LEN}"
RUNS_DIR="$WORK/runs"
EVAL_DIR="$WORK/evals"

mkdir -p "$WORK" "$RUNS_DIR" "$EVAL_DIR"

sync_flag() {
  if [[ -n "$SYNC_ROOT" ]]; then
    echo "--sync-dir $SYNC_ROOT/$1"
  fi
}

case "$STAGE" in
  p1_eval)
    DEV_RECORDS="${DEV_RECORDS:-$PREP_DIR/dev_records.parquet}"
    echo "==> Priority 1: Cross-vocab ensemble + length-norm MBR + diverse/chunk-MBR sweep on $DEV_RECORDS"
    # 1a. Baseline two-Conformer with fixed length-norm MBR (sweep mbr-temp)
    for T in 0.5 0.8 1.0 1.5; do
      python3 -u -m scripts.evaluate \
        --vocab "$CF_VOCAB" \
        --checkpoint "$CF_V2" "$CF_S2" \
        --records "$DEV_RECORDS" --testlike --arabic-only --pack-lines --max-len 512 \
        --beam 4 --alpha 0.6 --mbr --mbr-temp "$T" --batch-tokens 160000 \
        --out "$EVAL_DIR/p1_cf2_a06_t${T}_dev.json"
    done

    # 1b. Cross-vocab 4-model ensemble (CF_v2 + CF_s2 + tf_big_ft + tf_big2_ft), log-prob vs prob-avg
    for MODE in logprob probavg; do
      EXTRA=""
      [[ "$MODE" == "probavg" ]] && EXTRA="--prob-avg"
      python3 -u -m scripts.evaluate \
        --vocab "$CF_VOCAB" "$CF_VOCAB" "$TF_VOCAB" "$TF_VOCAB" \
        --checkpoint "$CF_V2" "$CF_S2" "$TF_BIG" "$TF_BIG2" \
        --weights 4 4 1 1 \
        --records "$DEV_RECORDS" --testlike --arabic-only --pack-lines --max-len 512 \
        --beam 4 --alpha 0.6 --mbr --mbr-temp 0.8 $EXTRA --batch-tokens 160000 \
        --out "$EVAL_DIR/p1_xvocab_w4411_${MODE}_dev.json"
    done

    # 1c. Diverse beam search (beam=8, groups=4, penalty=0.5) + multi-boundary chunk MBR
    python3 -u -m scripts.evaluate \
      --vocab "$CF_VOCAB" "$CF_VOCAB" "$TF_VOCAB" "$TF_VOCAB" \
      --checkpoint "$CF_V2" "$CF_S2" "$TF_BIG" "$TF_BIG2" \
      --weights 4 4 1 1 \
      --records "$DEV_RECORDS" --testlike --arabic-only --pack-lines --max-len 512 \
      --beam 8 --alpha 0.6 --mbr --mbr-temp 0.8 \
      --diversity-groups 4 --diversity-penalty 0.5 --chunk-mbr --chunk-views 3 \
      --batch-tokens 160000 \
      --out "$EVAL_DIR/p1_xvocab_div8_chunkmbr_dev.json"
    ;;

  p2_data)
    echo "==> Priority 2a: Paragraph-packed ($MAX_LEN chars, 50/50 mix) data prep + ensemble NLL filtering"
    python3 -u -m scripts.prepare_data \
      --csv "$DATA_CSV" --out "$PREP_DIR" \
      --max-len "$MAX_LEN" --pack-paragraphs --paragraph-frac 0.5

    python3 -u -m scripts.encode_data \
      --prepared "$PREP_DIR" --out "$CACHE_DIR" --vocab "$CF_VOCAB"

    python3 -u -m scripts.clean_pairs \
      --prepared "$PREP_DIR" --skeleton-v2 --skeleton-max 0.30 --min-skeleton-len 12 \
      --out "$CLEAN_DIR"

    python3 -u -m scripts.score_pairs \
      --checkpoint "$CF_V2" "$CF_S2" --cache "$CACHE_DIR" \
      --keep "$CLEAN_DIR/keep.npy" --out "$NLL_DIR" --drop 0.05 --max-tokens 180000

    python3 -u -m scripts.clean_pairs \
      --prepared "$PREP_DIR" --scores "$NLL_DIR/scores.npy" --drop 0.05 --buckets 10 \
      --skeleton-v2 --skeleton-max 0.30 --min-skeleton-len 12 \
      --out "$ULTRA_DIR"
    ;;

  p2_train_v2)
    echo "==> Priority 2b: Phase 3 long-context cooldown for conformer_v2"
    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_v2_phase3" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.05 \
      --max-tokens 48000 --lr 1.5e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
      --max-steps 22000 --label-smoothing 0.0 --ema 0.9995 \
      --log-every 100 --eval-every 2000 --save-every-min 15 --keep-last-k 5 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$ULTRA_DIR/keep.npy" --dev-keep "$ULTRA_DIR/dev_keep.npy" \
      --init "$CF_V2" --seed 202 $(sync_flag conformer_v2_phase3)
    ;;

  p2_train_s2)
    echo "==> Priority 2c: Phase 3 long-context cooldown for conformer_seed2"
    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_s2_phase3" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.05 \
      --max-tokens 48000 --lr 1.5e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
      --max-steps 22000 --label-smoothing 0.0 --ema 0.9995 \
      --log-every 100 --eval-every 2000 --save-every-min 15 --keep-last-k 5 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$ULTRA_DIR/keep.npy" --dev-keep "$ULTRA_DIR/dev_keep.npy" \
      --init "$CF_S2" --seed 203 $(sync_flag conformer_s2_phase3)
    ;;

  p3_v3)
    echo "==> Priority 3a: Conformer-v3 (NoPE cross-attn, GLU k=11 all enc, causal dec k=5, qk-norm, Franco aug)"
    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_v3_p1" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 11 --conv-layers 12 --conv-glu --dec-conv-kernel 5 --no-cross-rope --qk-norm \
      --model-max-len 1024 --dropout 0.1 --franco-aug 0.15 \
      --max-tokens 44000 --lr 6e-4 --min-lr 2e-4 --schedule cosine --warmup 2000 \
      --max-steps 50000 --label-smoothing 0.1 --ema 0.9997 \
      --log-every 100 --eval-every 2500 --save-every-min 15 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$CLEAN_DIR/keep.npy" --dev-keep "$CLEAN_DIR/dev_keep.npy" \
      --seed 301 $(sync_flag conformer_v3_p1)

    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_v3_p2" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 11 --conv-layers 12 --conv-glu --dec-conv-kernel 5 --no-cross-rope --qk-norm \
      --model-max-len 1024 --dropout 0.05 --franco-aug 0.0 \
      --max-tokens 44000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
      --max-steps 22000 --label-smoothing 0.0 --ema 0.9995 \
      --log-every 100 --eval-every 2000 --save-every-min 15 --keep-last-k 5 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$ULTRA_DIR/keep.npy" --dev-keep "$ULTRA_DIR/dev_keep.npy" \
      --init "$RUNS_DIR/conformer_v3_p1/best.pt" --seed 302 $(sync_flag conformer_v3_p2)
    ;;

  p3_large)
    echo "==> Priority 3b: Conformer-Large (~294M, dim=1024, heads=16, ff=2816, 14+6, qk-norm, WSD)"
    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_large_p1" \
      --model conformer --dim 1024 --heads 16 --ff 2816 --enc-layers 14 --dec-layers 6 \
      --conv-kernel 7 --conv-layers 10 --qk-norm --model-max-len 1024 --dropout 0.1 \
      --max-tokens 24000 --accum 2 --lr 5e-4 --min-lr 1.5e-4 --schedule wsd --warmup 3000 \
      --cooldown-steps 16000 --max-steps 80000 --label-smoothing 0.1 --ema 0.9997 \
      --log-every 100 --eval-every 4000 --save-every-min 15 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$CLEAN_DIR/keep.npy" --dev-keep "$CLEAN_DIR/dev_keep.npy" \
      --seed 401 $(sync_flag conformer_large_p1)

    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_large_p2" \
      --model conformer --dim 1024 --heads 16 --ff 2816 --enc-layers 14 --dec-layers 6 \
      --conv-kernel 7 --conv-layers 10 --qk-norm --model-max-len 1024 --dropout 0.05 \
      --max-tokens 24000 --accum 2 --lr 1.5e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
      --max-steps 25000 --label-smoothing 0.0 --ema 0.9995 \
      --log-every 100 --eval-every 2500 --save-every-min 15 --keep-last-k 5 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$ULTRA_DIR/keep.npy" --dev-keep "$ULTRA_DIR/dev_keep.npy" \
      --init "$RUNS_DIR/conformer_large_p1/best.pt" --seed 402 $(sync_flag conformer_large_p2)
    ;;

  p4_r2l)
    echo "==> Priority 4: Full 127M Conformer R2L reranker (--reverse-target)"
    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_r2l_p1" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.1 \
      --reverse-target \
      --max-tokens 48000 --lr 6e-4 --min-lr 2e-4 --schedule cosine --warmup 2000 \
      --max-steps 40000 --label-smoothing 0.1 --ema 0.9997 \
      --log-every 100 --eval-every 2500 --save-every-min 15 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$CLEAN_DIR/keep.npy" --dev-keep "$CLEAN_DIR/dev_keep.npy" \
      --seed 501 $(sync_flag conformer_r2l_p1)

    python3 -u -m scripts.train \
      --cache "$CACHE_DIR" --out "$RUNS_DIR/conformer_r2l_p2" \
      --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
      --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.05 \
      --reverse-target \
      --max-tokens 48000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
      --max-steps 20000 --label-smoothing 0.0 --ema 0.9995 \
      --log-every 100 --eval-every 2000 --save-every-min 15 --keep-last-k 5 \
      --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
      --keep "$ULTRA_DIR/keep.npy" --dev-keep "$ULTRA_DIR/dev_keep.npy" \
      --init "$RUNS_DIR/conformer_r2l_p1/best.pt" --seed 502 $(sync_flag conformer_r2l_p2)
    ;;

  *)
    sed -n '2,18p' "$0"
    exit 1
    ;;
esac
