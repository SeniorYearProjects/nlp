"""GPU kernel (T4 x2): write submission CSVs with the final systems, one system per GPU. Checkpoints come from the
attached fine-tuning kernel outputs and are linked under final/ with the names make_submissions.py expects. Each CSV
in INPUTS gets every candidate plus the post-processed variants (indic digits, plain alef); a CSV with an Egyptian
column is also scored. On test day: attach the competition's test CSV and put its file name first in INPUTS."""
import glob
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

INPUTS = ["heldout_testlike.csv"]
GPU_JOBS = {0: "ens_cur3"}  # baseline on the held-out split; the final run used {0: "ens_ft4_w2211", 1: "ens_ft3_w311"}
LINKS = {  # final/ name: (kernel whose output holds it, path under ft/)
    "transformer_big_ft.pt": ("franco-ft-b", "big/best.pt"),
    "transformer_e8d4_ft.pt": ("franco-ft-b", "e8d4/last.pt"),
    "transformer_base_ft.pt": ("franco-ft-b", "base/last.pt"),
    "transformer_big2_ft.pt": ("franco-ft-c", "big2/best.pt"),
    "transformer_e8d4_ft2.pt": ("franco-ft-c", "e8d4/best.pt"),
}

code = unpack_code()
sh("pip install -q rapidfuzz")
os.makedirs(f"{code}/final", exist_ok=True)
os.symlink(find("vocab.json"), f"{code}/final/vocab.json")
for name in ("transformer_big.pt", "transformer_e8d4_clean.pt", "transformer_base_clean.pt"):  # pre-fine-tuning models
    os.symlink(find(name), f"{code}/final/{name}")
for name, (kernel, rel) in LINKS.items():
    hits = [h for h in glob.glob(f"/kaggle/input/**/ft/{rel}", recursive=True) if kernel in h]
    if not hits:
        raise FileNotFoundError(f"{kernel}: ft/{rel}")
    os.symlink(hits[0], f"{code}/final/{name}")
    print(name, "<-", hits[0], flush=True)

for csv_name in INPUTS:
    path = find(csv_name)
    stem = os.path.splitext(csv_name)[0]
    procs = []
    for gpu, system in GPU_JOBS.items():
        out = f"{WORK}/submissions/{stem}"
        cmd = (f"python -m scripts.make_submissions --input {path} --out-dir {out}/{system} --only {system} "
               f"--batch-tokens 80000 > {WORK}/{stem}_{system}.log 2>&1")
        procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
    for p in procs:
        p.wait()
    for system in GPU_JOBS.values():
        print(f"== {stem} {system}\n" + open(f"{WORK}/{stem}_{system}.log").read()[-1500:], flush=True)
print("SUBMIT_COMPLETE", flush=True)
