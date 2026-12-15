"""GPU kernel (T4 x2): write submission CSVs. The Conformer checkpoints come from the attached franco-conformers kernel
output; the Transformer ones (legacy system) from the fine-tuning kernel outputs, linked under final/ with the names
make_submissions.py expects. With SHARD_PRIMARY=True, the final system shards 50/50 across both T4 GPUs in parallel and
merges, cutting wall-clock time in half; optional FALLBACK runs afterwards on GPU 0. On test day: attach the
competition's test CSV and set INPUTS to its file name only."""
import glob
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

INPUTS = ["heldout_testlike.csv"]
SHARD_PRIMARY = True
PRIMARY = "conformer2_beam4_mbr"
FALLBACK = "conformer_v2_beam4"  # set to None on test day to skip after primary finishes
GPU_JOBS = {0: PRIMARY, 1: FALLBACK}  # used when SHARD_PRIMARY = False
CONFORMER = "--arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512 --batch-tokens 120000"
SYSTEMS = {  # name: (checkpoints, decoding flags); ens_ft4_w2211 is the previous 4-Transformer system
    "conformer2_beam4_mbr": (["conformer_v2.pt", "conformer_seed2.pt"], f"--beam 4 --alpha 0.6 --mbr {CONFORMER}"),
    "conformer2_hybrid": (["conformer_v2.pt", "conformer_seed2.pt"], f"--beam 4 --alpha 0.6 --mbr --hybrid-beam {CONFORMER}"),
    "conformer_v2_beam4": (["conformer_v2.pt"], f"--beam 4 --alpha 0.6 {CONFORMER}"),
    "conformer2_greedy": (["conformer_v2.pt", "conformer_seed2.pt"], f"--beam 1 {CONFORMER}"),
    "ens_ft4_w2211": None,
}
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
active_systems = {PRIMARY, FALLBACK} if SHARD_PRIMARY else set(GPU_JOBS.values())
if "ens_ft4_w2211" in active_systems:
    os.symlink(find("vocab.json"), f"{code}/final/vocab.json")
    for name in ("transformer_big.pt", "transformer_e8d4_clean.pt", "transformer_base_clean.pt"):
        os.symlink(find(name), f"{code}/final/{name}")
    for name, (kernel, rel) in LINKS.items():
        hits = [h for h in glob.glob(f"/kaggle/input/**/ft/{rel}", recursive=True) if kernel in h]
        if not hits:
            raise FileNotFoundError(f"{kernel}: ft/{rel}")
        os.symlink(hits[0], f"{code}/final/{name}")
        print(name, "<-", hits[0], flush=True)


def command(system: str, path: str, out_dir: str, shard: str | None = None, out_name: str | None = None) -> str:
    if SYSTEMS[system] is None:
        return f"python -m scripts.make_submissions --input {path} --out-dir {out_dir} --only {system} --batch-tokens 80000"
    checkpoints, flags = SYSTEMS[system]
    os.makedirs(out_dir, exist_ok=True)
    out_csv = f"{out_dir}/{out_name or system}.csv"
    extra = f" --shard {shard}" if shard else ""
    return (f"python -m scripts.predict --input {path} --output {out_csv} --vocab {find('conformer_vocab.json')} "
            f"--checkpoint {' '.join(find(c) for c in checkpoints)} {flags}{extra}")


def run_sharded(system: str, path: str, stem: str, out_dir: str, n_gpus: int = 2) -> None:
    procs = []
    parts = []
    for gpu in range(n_gpus):
        part = f"{out_dir}/{system}_part{gpu}.csv"
        parts.append(part)
        cmd = f"{command(system, path, out_dir, shard=f'{gpu}/{n_gpus}', out_name=f'{system}_part{gpu}')} > {WORK}/{stem}_{system}_gpu{gpu}.log 2>&1"
        print("+", cmd, flush=True)
        procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"{system} shard failed with exit code {rc}")
    _, flags = SYSTEMS[system]
    score_flags = " ".join(tok for tok in flags.split()
                           if tok in ("--arabic-digits", "--arabic-punct", "--keep-numeric-comma"))
    merge_cmd = (f"python -m scripts.predict --merge {' '.join(parts)} --input {path} "
                 f"--output {out_dir}/{system}.csv {score_flags}")
    sh(merge_cmd)
    for part in parts:
        os.remove(part)
    for gpu in range(n_gpus):
        print(f"== {stem} {system} gpu{gpu}\n" + open(f"{WORK}/{stem}_{system}_gpu{gpu}.log").read()[-1000:], flush=True)


for csv_name in INPUTS:
    path = find(csv_name)
    stem = os.path.splitext(csv_name)[0]
    if SHARD_PRIMARY and SYSTEMS[PRIMARY] is not None:
        run_sharded(PRIMARY, path, stem, f"{WORK}/submissions/{stem}/{PRIMARY}")
        if FALLBACK:
            out_dir = f"{WORK}/submissions/{stem}/{FALLBACK}"
            cmd = f"{command(FALLBACK, path, out_dir)} > {WORK}/{stem}_{FALLBACK}.log 2>&1"
            sh(cmd)
            print(f"== {stem} {FALLBACK}\n" + open(f"{WORK}/{stem}_{FALLBACK}.log").read()[-1500:], flush=True)
    else:
        procs = []
        for gpu, system in GPU_JOBS.items():
            if not system:
                continue
            cmd = f"{command(system, path, f'{WORK}/submissions/{stem}/{system}')} > {WORK}/{stem}_{system}.log 2>&1"
            print("+", cmd, flush=True)
            procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
        for p in procs:
            p.wait()
        for system in GPU_JOBS.values():
            if system:
                print(f"== {stem} {system}\n" + open(f"{WORK}/{stem}_{system}.log").read()[-1500:], flush=True)
print("SUBMIT_COMPLETE", flush=True)
