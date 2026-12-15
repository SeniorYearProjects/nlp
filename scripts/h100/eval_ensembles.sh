#!/bin/bash
# Waits for big (local) and ebr (remote) to finish, scores ensembles on held-out, decodes test with the best.
source /opt/pytorch/bin/activate
cd ~/w; export PYTHONPATH=$HOME/w
SSHO="-i $HOME/.ssh/temp.pem -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
V2=hf_model/conformer_v2/conformer_v2_fp16.pt S2=hf_model/conformer_seed2/best.pt
S3=~/backup_s3/phase2/best.pt BIG=runs_big/phase2/best.pt EBR=~/ebr_best.pt
G=$(nvidia-smi -L | wc -l)
decode() { # name input extra-flags checkpoints...
  local name=$1 in=$2 extra=$3; shift 3; mkdir -p ev/$name
  for i in $(seq 0 $((G-1))); do
    CUDA_VISIBLE_DEVICES=$i python -m scripts.predict --input "$in" --output ev/$name/part$i.csv --shard $i/$G \
      --vocab hf_model/conformer_v2/vocab.json --checkpoint "$@" --beam 4 --alpha 0.6 --mbr \
      --arabic-only --arabic-punct --pack-lines --max-len 512 --batch-tokens 200000 $extra > ev/$name/part$i.log 2>&1 &
  done; wait
  python -m scripts.predict --merge ev/$name/part*.csv --output ev/$name.csv > /dev/null
}
cer() { python - "$1" <<'PY'
import csv,sys
from rapidfuzz.distance import Levenshtein
lev=Levenshtein.distance
T=str.maketrans("٠١٢٣٤٥٦٧٨٩","0123456789")
ref={r["ID"]:r["Egyptian"].translate(T) for r in csv.DictReader(open("/home/ubuntu/heldout_clean.csv"))}
hyp={r["ID"]:list(r.values())[1].translate(T) for r in csv.DictReader(open(sys.argv[1]))}
e=sum(lev(hyp.get(i,""),ref[i]) for i in ref);n=sum(len(v) for v in ref.values())
print("%.4f"%(100*e/n))
PY
}
run() { local name=$1; shift; s=$(date +%s); decode $name ~/heldout_clean.csv "" "$@"; echo "$(date +%T) HELDOUT $name $(cer ev/$name.csv)% ($(( $(date +%s)-s ))s)" | tee -a ~/eval.log; }
while ! grep -q ALLDONE ~/job.log; do sleep 30; done
echo "$(date +%T) start" >> ~/eval.log
run base2 $V2 $S2
run s3 $S3
run big $BIG
run base2_s3 $V2 $S2 $S3
run base2_s3_big $V2 $S2 $S3 $BIG
while ! ssh $SSHO ubuntu@172.31.4.173 'grep -q ALLDONE ~/job.log'; do sleep 30; done
scp $SSHO ubuntu@172.31.4.173:w/runs_ebr/phase2/best.pt $EBR
run ebr $EBR
run all5 $V2 $S2 $S3 $BIG $EBR
run new3 $S3 $BIG $EBR
run base2_big_ebr $V2 $S2 $BIG $EBR
echo "$(date +%T) EVALDONE" | tee -a ~/eval.log
