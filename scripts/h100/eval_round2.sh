#!/bin/bash
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
eval "$(sed -n '/^G=\$(nvidia-smi/,/^run() /p' ~/eval_all.sh | sed '$d')"
BIG=~/big_best.pt EBR=~/backup_ebr/phase2/best.pt EBR2=runs_ebr2/phase2/best.pt
runw() { local name=$1 w=$2; shift 2; s=$(date +%s); decode $name ~/heldout_clean.csv "--weights $w" "$@"; c=$(cer ev/$name.csv); echo "$(date +%T) HELDOUT $name $c% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log; echo "$c|$name|$w|$*" >> ~/r2_scores.txt; }
while ! grep -q ALLDONE ~/job2.log; do sleep 20; done
: > ~/r2_scores.txt
runw big_ebr_ebr2 "1 1 1" $BIG $EBR $EBR2
runw big2_ebr_ebr2 "2 1 1" $BIG $EBR $EBR2
best=$(sort -n ~/r2_scores.txt | head -n 1)
echo "$(date +%T) BEST $best" | tee -a ~/eval.log
IFS='|' read c name w ckpts <<< "$best"
if awk "BEGIN{exit !($c < 2.2787)}"; then
  decode r2_test ~/test.csv "--arabic-digits --weights $w" $ckpts
  echo "$(date +%T) TESTREADY r2_test" | tee -a ~/eval.log
else
  echo "$(date +%T) NOGAIN" | tee -a ~/eval.log
fi
