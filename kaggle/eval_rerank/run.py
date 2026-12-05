"""GPU kernel (T4 x2): score right-to-left reranking (weights swept from one decoding pass) on top of fine-tuned
ensembles. Below: the original eval kernel's description.
Score fine-tuned ensembles on test-shaped dev records with the submission decoding (beam 4,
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
R2L = "--rerank " + " ".join(find(f"transformer_{n}_r2l.pt") for n in ("e8d4", "base"))
SWEEP = "--rerank-sweep 0 0.1 0.25 0.5 0.75 1.0"
JOBS = {  # name: (checkpoints, extra decoding flags)
    "ft3_w311_r2l2": ([B + "big/best", B + "e8d4/last", B + "base/last"], f"--weights 3 1 1 {R2L} {SWEEP}"),
    "ft3_w311_r2l_e8d4": ([B + "big/best", B + "e8d4/last", B + "base/last"],
                          f"--weights 3 1 1 --rerank {find('transformer_e8d4_r2l.pt')} {SWEEP}"),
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
