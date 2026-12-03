"""GPU kernel (T4 x2): score the submitted ensemble on test-shaped dev records, without (GPU 0) and with (GPU 1) the
Latin-output ban, using the submission decoding (beam 4, length penalty 0.6, MBR reranking)."""
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

unpack_code()
sh("pip install -q rapidfuzz")
final = os.path.dirname(find("transformer_big.pt"))
models = " ".join(f"{final}/{m}.pt" for m in ("transformer_big", "transformer_e8d4_clean", "transformer_base_clean"))
base = (f"python -m scripts.evaluate --vocab {final}/vocab.json --records {find('dev_records.parquet')} --testlike "
        f"--checkpoint {models} --beam 4 --alpha 0.6 --mbr --batch-tokens 80000")
jobs = {"latin": "", "arabic": "--arabic-only"}
procs = []
for gpu, (name, flag) in enumerate(jobs.items()):
    cmd = f"{base} {flag} --out {WORK}/eval_dev_final_{name}.json --hyps {WORK}/dev_hyps_final_{name}.jsonl"
    procs.append(subprocess.Popen(f"{cmd} > {WORK}/{name}.log 2>&1", shell=True,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
for p in procs:
    p.wait()
for name in jobs:
    print(name, open(f"{WORK}/{name}.log").read()[-1500:], flush=True)
print("EVAL_COMPLETE", flush=True)
