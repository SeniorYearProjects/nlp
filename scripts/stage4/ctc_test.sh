#!/bin/bash
# Runs on machine 1 after the R-Drop test: six-model held-out decode with CTC rescoring by the four E-Branchformers
# at several CTC weights in one pass (weight 0 is the current system).
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
while ! grep -q "HELDOUT big2rd" ~/eval.log; do sleep 20; done
eval "$(sed -n '/^G=\$(nvidia-smi/,/^run() /p' ~/eval_all.sh | sed '$d')"
ALL="$HOME/big_best.pt $HOME/big2_best.pt $HOME/backup_ebr/phase2/best.pt runs_ebr2/phase2/best.pt runs_ebr3/phase2/best.pt $HOME/backup_bigebr/phase2/best.pt"
CTC="$HOME/backup_ebr/phase2/best.pt runs_ebr2/phase2/best.pt runs_ebr3/phase2/best.pt $HOME/backup_bigebr/phase2/best.pt"
SWEEP="0 0.2 0.3 0.5 1"
mkdir -p ev/ctc
s=$(date +%s)
for i in $(seq 0 $((G-1))); do
  CUDA_VISIBLE_DEVICES=$i python -m scripts.predict --input ~/heldout_clean.csv --output ev/ctc/part$i.csv --shard $i/$G \
    --id-col ID --text-col Franco --vocab hf_model/conformer_v2/vocab.json --checkpoint $ALL --beam 4 --alpha 0.6 --mbr \
    --arabic-only --arabic-punct --pack-lines --max-len 512 --batch-tokens 120000 \
    --ctc-rerank $CTC --ctc-sweep $SWEEP > ev/ctc/part$i.log 2>&1 &
done
wait
python -m scripts.predict --merge ev/ctc/part?.csv --output ev/ctc0.csv > /dev/null
for w in 0.2 0.3 0.5 1; do
  python -m scripts.predict --merge ev/ctc/part?_ctc$w.csv --output ev/ctc$w.csv > /dev/null
done
for w in 0 0.2 0.3 0.5 1; do
  echo "$(date +%T) HELDOUT ctc$w $(cer ev/ctc$w.csv)% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log
done
