#!/bin/bash
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
eval "$(sed -n '/^SSHO=/,/^while ! grep/p' ~/eval_all.sh | sed '$d' | sed 's/^run() .*$//')"
runw() { local name=$1 w=$2; shift 2; s=$(date +%s); decode $name ~/heldout_clean.csv "--weights $w" "$@"; echo "$(date +%T) HELDOUT $name $(cer ev/$name.csv)% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log; }
while ! grep -q EVALDONE ~/eval.log; do sleep 20; done
runw big_ebr "1 1" $BIG $EBR
runw big2_ebr2_base "1 1 2 2" $V2 $S2 $BIG $EBR
runw all5_w "1 1 1 2 2" $V2 $S2 $S3 $BIG $EBR
runw big_ebr_s3 "2 2 1" $BIG $EBR $S3
echo "$(date +%T) MOREDONE" | tee -a ~/eval.log
