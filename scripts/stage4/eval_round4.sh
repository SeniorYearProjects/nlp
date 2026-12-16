#!/bin/bash
# Runs on machine 1. Waits for ebr3 (local) and bigebr (machine 2, backed up here), scores 5/6-model ensembles
# on held-out, decodes test with the best if it beats 2.2394.
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
eval "$(sed -n '/^G=\$(nvidia-smi/,/^run() /p' ~/eval_all.sh | sed '$d')"
SSHO="-i $HOME/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
BIG=~/big_best.pt BIG2=~/big2_best.pt EBR=~/backup_ebr/phase2/best.pt EBR2=runs_ebr2/phase2/best.pt
EBR3=runs_ebr3/phase2/best.pt BIGEBR=~/backup_bigebr/phase2/best.pt
BT="--batch-tokens 120000"
runw() { local name=$1 w=$2; shift 2; s=$(date +%s); decode $name ~/heldout_clean.csv "$BT --weights $w" "$@"; c=$(cer ev/$name.csv); echo "$(date +%T) HELDOUT $name $c% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log; echo "$c|$name|$w|$*" >> ~/r4_scores.txt; }
: > ~/r4_scores.txt
while ! grep -q ALLDONE ~/job5.log; do sleep 30; done
runw ebr3 "1" $EBR3
runw r4_big2x_ebr3x "1 1 1 1 1" $BIG $BIG2 $EBR $EBR2 $EBR3
while ! ssh $SSHO ubuntu@172.31.26.79 'grep -q ALLDONE ~/job4.log'; do sleep 30; done
runw bigebr "1" $BIGEBR
runw r4_big2x_ebr2x_bigebr "1 1 1 1 1" $BIG $BIG2 $EBR $EBR2 $BIGEBR
runw r4_all6 "1 1 1 1 1 1" $BIG $BIG2 $EBR $EBR2 $EBR3 $BIGEBR
best=$(grep -v -E '^[0-9.]*\|(bigebr|ebr3)\|' ~/r4_scores.txt | sort -n | head -n 1)
echo "$(date +%T) BEST $best" | tee -a ~/eval.log
IFS='|' read c name w ckpts <<< "$best"
if awk "BEGIN{exit !($c < 2.2394)}"; then
  decode r4_test ~/test.csv "$BT --arabic-digits --weights $w" $ckpts
  echo "$(date +%T) TESTREADY r4_test" | tee -a ~/eval.log
else
  echo "$(date +%T) NOGAIN r4" | tee -a ~/eval.log
fi
