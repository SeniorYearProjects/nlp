#!/bin/bash
# Usage: decode_job.sh NAME INPUT_CSV CHECKPOINT... ; decodes INPUT on all GPUs (two-Conformer settings) into ~/w/ev/NAME.csv
source /opt/pytorch/bin/activate
cd ~/w
export PYTHONPATH=$HOME/w
NAME=$1 IN=$2
shift 2
G=$(nvidia-smi -L | wc -l)
mkdir -p ev/$NAME
for i in $(seq 0 $((G-1))); do
  CUDA_VISIBLE_DEVICES=$i python -m scripts.predict --input "$IN" --output ev/$NAME/part$i.csv --shard $i/$G \
    --vocab hf_model/conformer_v2/vocab.json --checkpoint "$@" --beam 4 --alpha 0.6 --mbr \
    --arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512 --batch-tokens 200000 > ev/$NAME/part$i.log 2>&1 &
done
wait
python -m scripts.predict --merge ev/$NAME/part*.csv --output ev/$NAME.csv
echo "EVAL DONE $NAME"
