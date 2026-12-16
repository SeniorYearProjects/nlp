#!/bin/bash
# Waits for big2 to finish, scores 4-model ensembles on held-out, decodes test with the best if it beats 2.2602.
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
eval "$(sed -n '/^G=\$(nvidia-smi/,/^run() /p' ~/eval_all.sh | sed '$d')"
BIG=~/backup_big/phase2/best.pt EBR=runs_ebr/phase2/best.pt EBR2=~/backup_ebr2/phase2/best.pt BIG2=runs_big2/phase2/best.pt
runw() { local name=$1 w=$2; shift 2; s=$(date +%s); decode $name ~/heldout_clean.csv "--weights $w" "$@"; c=$(cer ev/$name.csv); echo "$(date +%T) HELDOUT $name $c% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log; echo "$c|$name|$w|$*" >> ~/r3_scores.txt; }
while ! grep -q ALLDONE ~/job3.log; do sleep 20; done
: > ~/r3_scores.txt
runw big2 "1" $BIG2
runw big_big2_ebr_ebr2 "1 1 1 1" $BIG $BIG2 $EBR $EBR2
runw big_big2_ebr_ebr2_w "1.5 1 1 1" $BIG $BIG2 $EBR $EBR2
runw big_big2_ebr "1 1 1" $BIG $BIG2 $EBR
best=$(grep -v '^[0-9.]*|big2|' ~/r3_scores.txt | sort -n | head -n 1)
echo "$(date +%T) BEST $best" | tee -a ~/eval.log
IFS='|' read c name w ckpts <<< "$best"
if awk "BEGIN{exit !($c < 2.2602)}"; then
  decode r3_test ~/test.csv "--arabic-digits --weights $w" $ckpts
  echo "$(date +%T) TESTREADY r3_test" | tee -a ~/eval.log
else
  echo "$(date +%T) NOGAIN" | tee -a ~/eval.log
fi
