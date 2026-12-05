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

B, C = "franco-ft-b/", "franco-ft-c/"  # kernel whose output holds the checkpoint
JOBS = {  # name: (checkpoints, extra decoding flags); "kernel/run/which" is fine-tuned, "final:name" a submitted model
    "big_big2_e8b_baseb_w3211": ([B + "big/best", C + "big2/best", B + "e8d4/last", B + "base/last"], "--weights 3 2 1 1"),
    "big_e8c_baseb_w311": ([B + "big/best", C + "e8d4/best", B + "base/last"], "--weights 3 1 1"),
    "big_big2_e8c_baseb_w3211": ([B + "big/best", C + "big2/best", C + "e8d4/best", B + "base/last"], "--weights 3 2 1 1"),
    "big_big2_e8c_baseb_w2211": ([B + "big/best", C + "big2/best", C + "e8d4/best", B + "base/last"], "--weights 2 2 1 1"),
}

unpack_code()
sh("pip install -q rapidfuzz")
vocab = find("vocab.json")


def checkpoint(ref: str) -> str:
    if ref.startswith("final:"):
        return find(ref[6:] + ".pt")
    kernel, run = ref.split("/", 1)
    hits = [h for h in glob.glob(f"/kaggle/input/**/ft/{run}.pt", recursive=True) if kernel in h]
    if not hits:
        raise FileNotFoundError(ref)
    return hits[0]


procs = []
for gpu, (name, (refs, extra)) in enumerate(JOBS.items()):
    cmd = (f"python -m scripts.evaluate --vocab {vocab} --records {find('dev_records.parquet')} --testlike "
           f"--checkpoint {' '.join(map(checkpoint, refs))} --beam 4 --alpha 0.6 --mbr --batch-tokens 80000 "
           f"--arabic-only {extra} --out {WORK}/eval_dev_{name}.json --hyps {WORK}/dev_hyps_{name}.jsonl > {WORK}/{name}.log 2>&1")
    procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % 2))))
    if len(procs) % 2 == 0:
        for p in procs[-2:]:
            p.wait()
for p in procs:
    p.wait()
for name in JOBS:
    print(name, open(f"{WORK}/{name}.log").read()[-800:], flush=True)
print("EVAL_COMPLETE", flush=True)
