#!/bin/bash
# Runs on machine 1 after the round-4 test decode: redoes big2's Phase 2 with R-Drop and scores it on held-out
# against plain big2 (2.3313%).
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -qE "TESTREADY r4_test|NOGAIN r4" ~/eval.log; do sleep 20; done
sleep 10
ARCH="--model conformer --dim 1024 --heads 16 --ff 2816 --enc-layers 12 --dec-layers 4 --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --encoder conformer --ctc-weight 0"
EVAL="--dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval"
echo "$(date +%T) rdrop phase2" >> ~/eval.log
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_big2rd/phase2 $ARCH --dropout 0.1 \
  --max-tokens 44000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 --max-steps 14000 --label-smoothing 0.0 \
  --rdrop 2.5 --ema 0.9995 --log-every 100 --eval-every 2000 --save-every-min 10 $EVAL \
  --keep clean_v2_ultra/keep.npy --dev-keep clean_v2_ultra/dev_keep.npy --init ~/big2_p1_best.pt --seed 108 > ~/rdrop.log 2>&1
eval "$(sed -n '/^G=\$(nvidia-smi/,/^run() /p' ~/eval_all.sh | sed '$d')"
s=$(date +%s); decode big2rd ~/heldout_clean.csv "" runs_big2rd/phase2/best.pt
echo "$(date +%T) HELDOUT big2rd $(cer ev/big2rd.csv)% vs big2 2.3313% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log
