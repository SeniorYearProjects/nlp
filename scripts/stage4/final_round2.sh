#!/bin/bash
# Runs locally against the three B300 machines. Waits for hugeebr (A), hugeqk (B) and bigebr + big3 (C), or until the
# cutoff, collects every finished checkpoint plus big and ebr in ~/final on all machines, scores singles and three
# ensembles on held-out (one per machine), decodes the test set with the best one across all 24 GPUs, and prints
# FINALREADY when the merged parts are on this laptop.
O="-i /tmp/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"
MA=ubuntu@35.167.136.156 MB=ubuntu@34.214.130.238 MC=ubuntu@54.212.113.160
PA=172.31.33.211 PB=172.31.43.47 PC=172.31.39.163
CUTOFF=$(date -u -d "2026-12-16 03:45" +%s)
log() { echo "FINAL $(date +%T) $*"; }

done_on() { ssh $O $1 "grep -q ALLDONE ~/$2" 2>/dev/null; }
while :; do
  a=0; b=0; c=0
  done_on $MA job.log && a=1; done_on $MB job.log && b=1; done_on $MC job2.log && c=1
  [ $((a + b + c)) -eq 3 ] && { log "all models done"; break; }
  [ $(date -u +%s) -ge $CUTOFF ] && { log "cutoff reached (A=$a B=$b C=$c), using finished checkpoints"; break; }
  sleep 60
done

# name host path; phase2 best if present, else nothing (unfinished models are skipped)
CANDS="hugeebr $PA /home/ubuntu/w/runs_hugeebr/phase2/best.pt
hugeqk $PB /home/ubuntu/w/runs_hugeqk/phase2/best.pt
bigebr $PC /home/ubuntu/w/runs_bigebr/phase2/best.pt
big3 $PC /home/ubuntu/w/runs_big3/phase2/best.pt"
have="big ebr"
while read n host path; do
  [ -z "$n" ] && continue
  src=$MA; [ $host = $PB ] && src=$MB; [ $host = $PC ] && src=$MC
  if ssh $O $src "test -s $path"; then
    have="$have $n"
    for M in $MA $MB $MC; do
      ssh $O $M "[ -s ~/final/$n.pt ] || { if [ \"\$(hostname -I | cut -d' ' -f1)\" = $host ]; then cp $path ~/final/$n.pt; else scp -q -i /home/ubuntu/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR ubuntu@$host:$path ~/final/$n.pt; fi; }" &
    done
    wait
  fi
done <<< "$CANDS"
log "models: $have"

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
    echo \"$name|\$(python -c '$CER' ev/f_$name.csv)|$*\""
}

new=$(echo $have | cut -d' ' -f3-)
# singles of the new models, spread over the machines
i=0; : > /tmp/pp/f2_singles
for n in $new; do
  M=$MA; [ $((i % 3)) -eq 1 ] && M=$MB; [ $((i % 3)) -eq 2 ] && M=$MC
  heldout $M s_$n $n >> /tmp/pp/f2_singles &
  i=$((i + 1)); [ $((i % 3)) -eq 0 ] && wait
done
wait
log "singles: $(cut -d'|' -f1,2 /tmp/pp/f2_singles | tr '\n' ' ')"

declare -A single=([big]=2.3463 [ebr]=2.3578)
while IFS='|' read n c _; do single[${n#s_}]=$c; done < /tmp/pp/f2_singles
ranked=$(for k in "${!single[@]}"; do echo "${single[$k]} $k"; done | sort -n | awk '{print $2}' | tr '\n' ' ')
cnt=$(echo $ranked | wc -w)
e1="$ranked"
e2=$(echo $ranked | cut -d' ' -f1-$(( cnt > 2 ? cnt - 1 : cnt )))
e3=$(echo $ranked | cut -d' ' -f1-$(( cnt > 3 ? cnt - 2 : cnt )))
log "ranked: $ranked"
: > /tmp/pp/f2_ens
heldout $MA all $e1 >> /tmp/pp/f2_ens &
heldout $MB drop1 $e2 >> /tmp/pp/f2_ens &
heldout $MC drop2 $e3 >> /tmp/pp/f2_ens &
wait
cat /tmp/pp/f2_ens
best=$(sort -t'|' -k2 -n /tmp/pp/f2_ens | head -n 1)
IFS='|' read bname bcer bmodels <<< "$best"
log "best $bname $bcer% ($bmodels) vs current 2.2172%"
if ! awk "BEGIN{exit !($bcer < 2.2172)}"; then log "NOGAIN"; exit 0; fi

ck=$(for m in $bmodels; do printf "/home/ubuntu/final/%s.pt " $m; done)
k=0
for M in $MA $MB $MC; do
  ssh $O $M "source /opt/pytorch/bin/activate; cd ~/w; export PYTHONPATH=\$HOME/w; rm -rf ev/final_test; mkdir -p ev/final_test
    for i in 0 1 2 3 4 5 6 7; do s=\$(( $k * 8 + i )); CUDA_VISIBLE_DEVICES=\$i python -m scripts.predict --input ~/test.csv --output ev/final_test/part\$s.csv --shard \$s/24 $FLAGS --arabic-digits --checkpoint $ck > ev/final_test/part\$s.log 2>&1 & done; wait" &
  k=$((k + 1))
done
wait
rm -rf ~/franco_up/final_test; mkdir -p ~/franco_up/final_test
for M in $MA $MB $MC; do scp -q $O "$M:w/ev/final_test/part*.csv" ~/franco_up/final_test/; done
log "parts: $(ls ~/franco_up/final_test/*.csv | wc -l)"
echo "$best" > ~/franco_up/final_test/best.txt
log "FINALREADY $bname $bcer"
