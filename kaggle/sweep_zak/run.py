"""GPU kernel (T4 x2): decoding and ensemble sweep for the best ensemble so far (fine-tuned big + the submitted
three), on test-shaped dev with the Latin ban. Two jobs run at a time, one per GPU."""
import os
import subprocess
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

E = ["ft:big/last", "transformer_big", "transformer_e8d4_clean", "transformer_base_clean"]
JOBS = {  # name: (models, decoding flags)
    "e4_a10": (E, "--beam 4 --alpha 1.0 --mbr"),
    "e4_a03": (E, "--beam 4 --alpha 0.3 --mbr"),
    "e4_w2111": (E, "--beam 4 --alpha 0.6 --mbr --weights 2 1 1 1"),
    "e3_ftbig": (["ft:big/last", "transformer_e8d4_clean", "transformer_base_clean"],
                 "--beam 4 --alpha 0.6 --mbr"),
    "e4_b8": (E, "--beam 8 --alpha 0.6 --mbr"),
    "e4_ema": (["ft:big/best"] + E[1:], "--beam 4 --alpha 0.6 --mbr"),
}

unpack_code()
sh("pip install -q rapidfuzz")
records = find("dev_records.parquet")
items = list(JOBS.items())


def resolve(name: str) -> str:
    """ "ft:run/which" is a checkpoint in the attached franco-ft output; anything else is a file in the data."""
    if name.startswith("ft:"):
        import glob
        return glob.glob(f"/kaggle/input/**/ft/{name[3:]}.pt", recursive=True)[0]
    return find(name + ".pt")
for start in range(0, len(items), 2):
    procs = []
    for gpu, (name, (models, flags)) in enumerate(items[start:start + 2]):
        ckpts = " ".join(resolve(m) for m in models)
        cmd = (f"python -m scripts.evaluate --vocab {find('vocab.json')} --records {records} --testlike "
               f"--checkpoint {ckpts} {flags} --arabic-only --batch-tokens 80000 "
               f"--out {WORK}/eval_dev_{name}.json > {WORK}/{name}.log 2>&1")
        procs.append(subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
    for p in procs:
        p.wait()
    for name, _ in items[start:start + 2]:
        print(name, open(f"{WORK}/{name}.log").read()[-300:].replace("\n", " "), flush=True)
print("SWEEP_COMPLETE", flush=True)
