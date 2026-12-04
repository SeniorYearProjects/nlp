"""GPU kernel (T4 x2): train right-to-left Transformers (targets reversed) on the test-shaped clean pairs, used to
rerank the main ensemble's beam. Each starts from the matching left-to-right model's weights (the encoder carries over;
the decoder relearns the reversed order). GPU 0 trains e8d4-R2L, GPU 1 base-R2L; float16 with loss scaling; resumes
from an attached earlier session's output; stopped before Kaggle's 12-hour session limit."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

MODE = "smoke"  # "smoke": 300 steps per model on a data slice, to measure speed and memory; "full": the real run
BUDGET_S = 11.2 * 3600 if MODE == "full" else 40 * 60
START = time.time()

unpack_code()
sh("pip install -q rapidfuzz")
cache = os.path.dirname(find("cache/vocab.json"))
clean = os.path.dirname(find("clean/keep.npy"))
final = os.path.dirname(find("transformer_big.pt"))
out = f"{WORK}/r2l"
os.makedirs(out, exist_ok=True)

# name, init checkpoint, seed, lr, max tokens per micro-batch, micro-batches per step, extra flags
RUNS = {
    "e8d4_r2l": ("transformer_e8d4_clean.pt", 41, 5e-4, 24000, 2, "--enc-layers 8 --dec-layers 4 --reverse-target"),
    "base_r2l": ("transformer_base_clean.pt", 42, 5e-4, 24000, 2, "--reverse-target"),
}
QUEUES = {0: ["e8d4_r2l"], 1: ["base_r2l"]}
STEPS = {"e8d4_r2l": 32000, "base_r2l": 32000} if MODE == "full" else {k: 300 for k in RUNS}

for name in RUNS:  # resume from an attached earlier session's output
    earlier = sorted(glob.glob(f"/kaggle/input/**/r2l/{name}/last.pt", recursive=True))
    if earlier and not os.path.exists(f"{out}/{name}/last.pt"):
        os.makedirs(f"{out}/{name}", exist_ok=True)
        for f in glob.glob(os.path.join(os.path.dirname(earlier[0]), "*")):
            shutil.copy(f, f"{out}/{name}/")
        print(f"resuming {name} from {earlier[0]}", flush=True)


def command(name: str) -> str:
    init, seed, lr, tokens, accum, extra = RUNS[name]
    smoke = "--train-limit 400000 --eval-every 150 --dev-decode-segments 200" if MODE == "smoke" else "--eval-every 2500"
    return (f"python -m scripts.train --cache {cache} --out {out}/{name} --lr {lr} --warmup 1000 --max-tokens {tokens} "
            f"--accum {accum} --max-steps {STEPS[name]} --save-every-min 10 --seed {seed} --keep {clean}/keep.npy "
            f"--dev-keep {clean}/dev_keep.npy --init {final}/{init} --log-every 50 {smoke} {extra}")


def queue(gpu: int) -> subprocess.Popen:
    script = []
    for name in QUEUES[gpu]:
        script.append(f"timeout --signal=INT $(( {int(BUDGET_S)} - $(date +%s) + {int(START)} )) {command(name)} "
                      f"> {out}/{name}.log 2>&1; echo EXIT {name} $?")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen(" ; ".join(script), shell=True, env=env)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
procs = [queue(gpu) for gpu in QUEUES]
while any(p.poll() is None for p in procs):
    time.sleep(300)
    for name in RUNS:
        log = f"{out}/{name}.log"
        if os.path.exists(log):
            lines = open(log).read().splitlines()
            step = [l for l in lines if l.startswith('{"step"')][-1:]
            evals = [l for l in lines if l.startswith("EVAL")][-1:]
            print(name, "|", " | ".join(x[:200] for x in step + evals), flush=True)

summary = {}
for name in RUNS:
    path = f"{out}/{name}/metrics.jsonl"
    if os.path.exists(path):
        summary[name] = [json.loads(line) for line in open(path)]
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(json.dumps({k: v[-1] for k, v in summary.items()}), flush=True)
print("FT_COMPLETE", flush=True)
