"""GPU kernel (T4 x2): score fine-tuned ensembles on test-shaped dev records with the submission decoding (beam 4,
length penalty 0.6, MBR reranking, Latin ban), one ensemble per GPU. Checkpoints come from an attached franco-ft
kernel output; JOBS names each ensemble and its checkpoints (run/which)."""
import glob
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

JOBS = {  # "run/which" is a fine-tuned checkpoint; "final:name" is a submitted model from the data dataset
    "mbig_cur3": ["big/best", "final:transformer_big", "final:transformer_e8d4_clean", "final:transformer_base_clean"],
    "ft3": ["big/best", "e8d4/last", "base/last"],
    "mbig_cur3_ft2": ["big/best", "final:transformer_big", "final:transformer_e8d4_clean",
                      "final:transformer_base_clean", "e8d4/last", "base/last"],
    "mbiglast_cur3": ["big/last", "final:transformer_big", "final:transformer_e8d4_clean", "final:transformer_base_clean"],
}

unpack_code()
sh("pip install -q rapidfuzz")
vocab = find("vocab.json")


def checkpoint(ref: str) -> str:
    if ref.startswith("final:"):
        return find(ref[6:] + ".pt")
    hits = glob.glob(f"/kaggle/input/**/ft/{ref}.pt", recursive=True)
    if not hits:
        raise FileNotFoundError(ref)
    return hits[0]


procs = []
for gpu, (name, refs) in enumerate(JOBS.items()):
    cmd = (f"python -m scripts.evaluate --vocab {vocab} --records {find('dev_records.parquet')} --testlike "
           f"--checkpoint {' '.join(map(checkpoint, refs))} --beam 4 --alpha 0.6 --mbr --batch-tokens 80000 "
           f"--arabic-only --out {WORK}/eval_dev_{name}.json --hyps {WORK}/dev_hyps_{name}.jsonl > {WORK}/{name}.log 2>&1")
    procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % 2))))
    if len(procs) % 2 == 0:
        for p in procs[-2:]:
            p.wait()
for p in procs:
    p.wait()
for name in JOBS:
    print(name, open(f"{WORK}/{name}.log").read()[-800:], flush=True)
print("EVAL_COMPLETE", flush=True)
