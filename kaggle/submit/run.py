"""GPU kernel (T4 x2): write submission CSVs, one system per GPU. The Conformer checkpoints come from the attached
franco-conformers kernel output; the Transformer ones (legacy system) from the fine-tuning kernel outputs, linked under
final/ with the names make_submissions.py expects. A CSV with an Egyptian column is also scored. On test day: attach
the competition's test CSV and set INPUTS to its file name only."""
import glob
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

INPUTS = ["comp_test.csv"]
GPU_JOBS = {0: "conformer2_beam4_mbr@0/2", 1: "conformer2_beam4_mbr@1/2"}  # system[@i/n]: shard i of n, merged after
CONFORMER = "--arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512 --batch-tokens 80000"
SYSTEMS = {  # name: (checkpoints, decoding flags); ens_ft4_w2211 is the previous 4-Transformer system
    "conformer2_beam4_mbr": (["conformer_v2.pt", "conformer_seed2.pt"], f"--beam 4 --alpha 0.6 --mbr {CONFORMER}"),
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
if "ens_ft4_w2211" in GPU_JOBS.values():
    os.symlink(find("vocab.json"), f"{code}/final/vocab.json")
    for name in ("transformer_big.pt", "transformer_e8d4_clean.pt", "transformer_base_clean.pt"):
        os.symlink(find(name), f"{code}/final/{name}")
    for name, (kernel, rel) in LINKS.items():
        hits = [h for h in glob.glob(f"/kaggle/input/**/ft/{rel}", recursive=True) if kernel in h]
        if not hits:
            raise FileNotFoundError(f"{kernel}: ft/{rel}")
        os.symlink(hits[0], f"{code}/final/{name}")
        print(name, "<-", hits[0], flush=True)


def command(system: str, path: str, out_dir: str) -> str:
    if SYSTEMS[system] is None:
        return f"python -m scripts.make_submissions --input {path} --out-dir {out_dir} --only {system} --batch-tokens 80000"
    checkpoints, flags = SYSTEMS[system]
    os.makedirs(out_dir, exist_ok=True)
    return (f"python -m scripts.predict --input {path} --output {out_dir}/{system}.csv --vocab {find('conformer_vocab.json')} "
            f"--checkpoint {' '.join(find(c) for c in checkpoints)} {flags}")


for csv_name in INPUTS:
    path = find(csv_name)
    stem = os.path.splitext(csv_name)[0]
    procs, logs, shards = [], [], {}
    for gpu, job in GPU_JOBS.items():
        system, _, shard = job.partition("@")
        out_dir = f"{WORK}/submissions/{stem}/{system}"
        tag = f"{system}_{shard.replace('/', 'of')}" if shard else system
        cmd = command(system, path, out_dir)
        if shard:
            part = f"{out_dir}/part_{tag}.csv"
            cmd = cmd.replace(f"--output {out_dir}/{system}.csv", f"--output {part}") + f" --shard {shard}"
            shards.setdefault(system, []).append(part)
        log = f"{WORK}/{stem}_{tag}.log"
        print("+", cmd, flush=True)
        procs.append(subprocess.Popen(f"{cmd} > {log} 2>&1", shell=True,
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
        logs.append(log)
    for p in procs:
        p.wait()
    for log in logs:
        print(f"== {log}\n" + open(log).read()[-1500:], flush=True)
    for system, parts in shards.items():
        sh(f"cd {code} && python -m scripts.predict --merge {' '.join(parts)} "
           f"--output {WORK}/submissions/{stem}/{system}/{system}.csv")
print("SUBMIT_COMPLETE", flush=True)
