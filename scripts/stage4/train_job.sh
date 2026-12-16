#!/bin/bash
# Usage: train_job.sh TAG OTHER_PRIVATE_IP SEED1 SEED2 DIM HEADS FF LR P1STEPS ENCODER CTC_WEIGHT
# Rebuilds data, NLL-filters with Conformer v2 on all GPUs, trains Phase 1 + Phase 2. Backs runs up to OTHER every 10 min.
set -e
TAG=$1 OTHER=$2 SEED1=$3 SEED2=$4 DIM=$5 HEADS=$6 FF=$7 LR=$8 P1STEPS=$9 ENCODER=${10} CTCW=${11}
source /opt/pytorch/bin/activate
mkdir -p ~/w && cd ~/w && tar xzf ~/code.tgz
export PYTHONPATH=$HOME/w PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SSHO="-i $HOME/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
while [ ! -f ~/temp_ds.uploaded ]; do sleep 10; done
if [ ! -f cache_v2/summary.json ]; then
  zstd -d -f -q ~/temp_ds.csv.zst -o dataset.csv
  echo "$(date +%T) prepare"; python -m scripts.prepare_data --csv dataset.csv --out prepared_v2 --max-len 512 --pack-lines > prep.log
  echo "$(date +%T) encode"; python -m scripts.encode_data --prepared prepared_v2 --out cache_v2 --vocab hf_model/conformer_v2/vocab.json > enc.log
fi
if [ ! -f clean_v2_ultra/summary.json ]; then
  echo "$(date +%T) clean"; python -m scripts.clean_pairs --prepared prepared_v2 --skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12 --out clean_v2 > clean.log
  G=$(nvidia-smi -L | wc -l)
  python -c "
import numpy as np
for i, p in enumerate(np.array_split(np.load('clean_v2/keep.npy'), $G)): np.save(f'clean_v2/keep_part{i}.npy', p)"
  echo "$(date +%T) score"
  for i in $(seq 0 $((G-1))); do
    CUDA_VISIBLE_DEVICES=$i python -u -m scripts.score_pairs --checkpoint hf_model/conformer_v2/conformer_v2_fp16.pt \
      --cache cache_v2 --keep clean_v2/keep_part$i.npy --out nll_part$i --drop 0.05 --max-tokens 200000 > nll_part$i.log 2>&1 &
  done
  wait
  mkdir -p nll_filter_v2
  python -c "
import numpy as np
s = np.load('nll_part0/scores.npy')
for i in range(1, $G):
    p = np.load(f'nll_part{i}/scores.npy'); m = np.isfinite(p); s[m] = p[m]
np.save('nll_filter_v2/scores.npy', s)"
  python -u -m scripts.clean_pairs --prepared prepared_v2 --scores nll_filter_v2/scores.npy --drop 0.05 --buckets 10 \
    --skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12 --out clean_v2_ultra > clean_ultra.log
fi
(while true; do sleep 600; rsync -a -e "ssh $SSHO" runs_$TAG/ ubuntu@$OTHER:~/backup_$TAG/ 2>/dev/null || true; done) &
ARCH="--model conformer --dim $DIM --heads $HEADS --ff $FF --enc-layers 12 --dec-layers 4 --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --encoder $ENCODER --ctc-weight $CTCW"
EVAL="--dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval"
if [ ! -f runs_$TAG/phase1/done ]; then
  echo "$(date +%T) phase1"
  torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_$TAG/phase1 $ARCH --dropout 0.1 \
    --max-tokens 44000 --lr $LR --min-lr 2e-4 --schedule cosine --warmup 2000 --max-steps $P1STEPS --label-smoothing 0.1 \
    --ema 0.9997 --log-every 100 --eval-every 5000 --save-every-min 10 $EVAL \
    --keep clean_v2/keep.npy --dev-keep clean_v2/dev_keep.npy --seed $SEED1 > runs_$TAG.p1.log 2>&1
  touch runs_$TAG/phase1/done
fi
echo "$(date +%T) phase2"
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_$TAG/phase2 $ARCH --dropout 0.05 \
  --max-tokens 44000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 --max-steps 14000 --label-smoothing 0.0 \
  --ema 0.9995 --log-every 100 --eval-every 2000 --save-every-min 10 $EVAL \
  --keep clean_v2_ultra/keep.npy --dev-keep clean_v2_ultra/dev_keep.npy --init runs_$TAG/phase1/best.pt --seed $SEED2 > runs_$TAG.p2.log 2>&1
rsync -a -e "ssh $SSHO" runs_$TAG/ ubuntu@$OTHER:~/backup_$TAG/ || true
echo "$(date +%T) ALLDONE"
