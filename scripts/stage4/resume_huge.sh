#!/bin/bash
# Restarts a diverged Phase 1 from its last good best.pt at a lower learning rate, then runs Phase 2.
# Usage: resume_huge.sh TAG OTHER_PRIVATE_IP SEED DIM HEADS FF ENCODER CTC_WEIGHT LR STEPS
set -e
TAG=$1 OTHER=$2 SEED=$3 DIM=$4 HEADS=$5 FF=$6 ENCODER=$7 CTCW=$8 LR=$9 STEPS=${10}
source /opt/pytorch/bin/activate
cd ~/w
export PYTHONPATH=$HOME/w PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SSHO="-i $HOME/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
(while true; do sleep 600; rsync -a -e "ssh $SSHO" runs_$TAG/ ubuntu@$OTHER:~/backup_$TAG/ 2>/dev/null || true; done) &
ARCH="--model conformer --dim $DIM --heads $HEADS --ff $FF --enc-layers 12 --dec-layers 4 --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --encoder $ENCODER --ctc-weight $CTCW"
EVAL="--dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval"
echo "$(date +%T) phase1b"
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_$TAG/phase1b $ARCH --dropout 0.1 \
  --max-tokens 44000 --lr $LR --min-lr 1.5e-4 --schedule cosine --warmup 1000 --max-steps $STEPS --label-smoothing 0.1 \
  --ema 0.9997 --log-every 100 --eval-every 5000 --save-every-min 10 $EVAL \
  --keep clean_v2/keep.npy --dev-keep clean_v2/dev_keep.npy --init runs_$TAG/phase1/best.pt --seed $SEED > runs_$TAG.p1b.log 2>&1
echo "$(date +%T) phase2"
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_$TAG/phase2 $ARCH --dropout 0.05 \
  --max-tokens 44000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 --max-steps 14000 --label-smoothing 0.0 \
  --ema 0.9995 --log-every 100 --eval-every 2000 --save-every-min 10 $EVAL \
  --keep clean_v2_ultra/keep.npy --dev-keep clean_v2_ultra/dev_keep.npy --init runs_$TAG/phase1b/best.pt --seed $((SEED+60)) > runs_$TAG.p2.log 2>&1
rsync -a -e "ssh $SSHO" runs_$TAG/ ubuntu@$OTHER:~/backup_$TAG/ || true
echo "$(date +%T) ALLDONE"
