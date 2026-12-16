#!/bin/bash
# Runs locally. Waits for big3 (machine 1), hugeebr (machine 2) and hugeqk (machine 3), puts all nine checkpoints in
# ~/final on every machine, scores the new models and three ensembles on held-out (one ensemble per machine), then
# decodes the test set with the best one across all 24 GPUs, and prints FINALREADY with its held-out CER.
O="-i /tmp/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
M1=ubuntu@3.10.214.7 M2=ubuntu@13.40.127.71 M3=ubuntu@18.170.55.102
P1=172.31.47.6 P2=172.31.26.79 P3=172.31.4.173
log() { echo "FINAL $(date +%T) $*"; }

wait_done() { while ! ssh $O $1 "grep -q ALLDONE ~/$2"; do sleep 60; done; log "$3 done"; }
wait_done $M1 job8.log big3 &
wait_done $M2 job6.log hugeebr &
wait_done $M3 job_hugeqk.log hugeqk &
wait

# name=machine:path for every checkpoint's canonical source
SRC="big=$P1:/home/ubuntu/big_best.pt big2=$P1:/home/ubuntu/big2_best.pt ebr=$P1:/home/ubuntu/backup_ebr/phase2/best.pt
ebr2=$P1:/home/ubuntu/w/runs_ebr2/phase2/best.pt ebr3=$P1:/home/ubuntu/w/runs_ebr3/phase2/best.pt
bigebr=$P1:/home/ubuntu/backup_bigebr/phase2/best.pt big3=$P1:/home/ubuntu/w/runs_big3/phase2/best.pt
hugeebr=$P2:/home/ubuntu/w/runs_hugeebr/phase2/best.pt hugeqk=$P3:/home/ubuntu/w/runs_hugeqk/phase2/best.pt"
for M in $M1 $M2 $M3; do
  ssh $O $M "mkdir -p ~/final; S='-i /home/ubuntu/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR'
    for kv in $(echo $SRC); do n=\${kv%%=*}; src=\${kv#*=}; host=\${src%%:*}; path=\${src#*:}
      [ -s ~/final/\$n.pt ] && continue
      if [ \"\$host\" = \"\$(hostname -I | cut -d' ' -f1)\" ]; then cp \$path ~/final/\$n.pt; else scp -q \$S ubuntu@\$host:\$path ~/final/\$n.pt; fi
    done; ls ~/final | wc -l" &
done
wait
log "checkpoints copied"

FLAGS="--id-col ID --text-col Franco --vocab hf_model/conformer_v2/vocab.json --beam 4 --alpha 0.6 --mbr --arabic-only --arabic-punct --pack-lines --max-len 512 --batch-tokens 120000"
CER='import csv,sys
from rapidfuzz.distance import Levenshtein as L
csv.field_size_limit(sys.maxsize)
T=str.maketrans("٠١٢٣٤٥٦٧٨٩","0123456789")
ref={r["ID"]:r["Egyptian"].translate(T) for r in csv.DictReader(open("/home/ubuntu/heldout_clean.csv"))}
hyp={r["ID"]:r["Egyptian"].translate(T).replace("٪","%") for r in csv.DictReader(open(sys.argv[1]))}
print("%.4f"%(100*sum(L.distance(hyp.get(i,""),ref[i]) for i in ref)/sum(map(len,ref.values()))))'
heldout() { # machine name models...
  local M=$1 name=$2; shift 2
  local ck=$(for m in "$@"; do printf "/home/ubuntu/final/%s.pt " $m; done)
  ssh $O $M "source /opt/pytorch/bin/activate; cd ~/w; export PYTHONPATH=\$HOME/w; mkdir -p ev/f_$name
    for i in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=\$i python -m scripts.predict --input ~/heldout_clean.csv --output ev/f_$name/part\$i.csv --shard \$i/8 $FLAGS --checkpoint $ck > ev/f_$name/part\$i.log 2>&1 & done; wait
    python -m scripts.predict --merge ev/f_$name/part*.csv --output ev/f_$name.csv > /dev/null
    echo \"$name|\$(python -c '$CER' ev/f_$name.csv)|$*\" | tee -a ~/final_scores.txt"
}
heldout $M1 big3 big3 > /tmp/pp/f_single1 &
heldout $M2 hugeebr hugeebr > /tmp/pp/f_single2 &
heldout $M3 hugeqk hugeqk > /tmp/pp/f_single3 &
wait
cat /tmp/pp/f_single?
log "singles: $(cat /tmp/pp/f_single? | cut -d'|' -f1,2 | tr '\n' ' ')"

declare -A single=([big]=2.3463 [big2]=2.3245 [ebr]=2.3578 [ebr2]=2.38 [ebr3]=2.3686 [bigebr]=2.3116)
for f in /tmp/pp/f_single?; do IFS='|' read n c _ < $f; single[$n]=$c; done
ranked=$(for k in "${!single[@]}"; do echo "${single[$k]} $k"; done | sort -n | awk '{print $2}' | tr '\n' ' ')
all9="big big2 ebr ebr2 ebr3 bigebr big3 hugeebr hugeqk"
top7=$(echo $ranked | cut -d' ' -f1-7)
top5=$(echo $ranked | cut -d' ' -f1-5)
log "ranked: $ranked"
heldout $M1 all9 $all9 > /tmp/pp/f_ens1 &
heldout $M2 top7 $top7 > /tmp/pp/f_ens2 &
heldout $M3 top5 $top5 > /tmp/pp/f_ens3 &
wait
cat /tmp/pp/f_ens?
best=$(cat /tmp/pp/f_ens? | sort -t'|' -k2 -n | head -n 1)
IFS='|' read bname bcer bmodels <<< "$best"
log "best $bname $bcer% ($bmodels) vs current 2.2172%"
if ! awk "BEGIN{exit !($bcer < 2.2172)}"; then log "NOGAIN"; exit 0; fi

ck=$(for m in $bmodels; do printf "/home/ubuntu/final/%s.pt " $m; done)
k=0
for M in $M1 $M2 $M3; do
  ssh $O $M "source /opt/pytorch/bin/activate; cd ~/w; export PYTHONPATH=\$HOME/w; mkdir -p ev/final_test
    for i in 0 1 2 3 4 5 6 7; do s=\$(( $k * 8 + i )); CUDA_VISIBLE_DEVICES=\$i python -m scripts.predict --input ~/test.csv --output ev/final_test/part\$s.csv --shard \$s/24 $FLAGS --arabic-digits --checkpoint $ck > ev/final_test/part\$s.log 2>&1 & done; wait; ls ev/final_test/*.csv | wc -l" &
  k=$((k + 1))
done
wait
mkdir -p /tmp/pp/final_test
for M in $M1 $M2 $M3; do scp -q $O "$M:w/ev/final_test/part*.csv" /tmp/pp/final_test/; done
log "parts: $(ls /tmp/pp/final_test/*.csv | wc -l)"
echo "$best" > /tmp/pp/final_test/best.txt
log "FINALREADY $bname $bcer"
