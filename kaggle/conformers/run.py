"""CPU kernel: fetch the two Conformer checkpoints (Conformer v2 from the team Drive folder, seed 2 from the private
Hugging Face model repo) and write float16 copies to the output, which the submit kernel attaches as an input."""
import glob
import os
import subprocess

import torch

OUT = "/kaggle/working/conformers"
os.makedirs(OUT, exist_ok=True)
subprocess.run("pip install -q gdown huggingface_hub", shell=True, check=True)

import gdown  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

v2 = "/kaggle/tmp/conformer_v2_best.pt"
os.makedirs("/kaggle/tmp", exist_ok=True)
gdown.download(id="1rTvYyME-0xRA2bz5iFATWp1jSKh6ds2n", output=v2, quiet=False)
token = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
s2 = hf_hub_download("karimzakzouk/franco-egyptian-arabic", "conformer_seed2/best.pt", token=token,
                     local_dir="/kaggle/tmp")

for src, name in ((v2, "conformer_v2.pt"), (s2, "conformer_seed2.pt")):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ck = {k: v for k, v in ck.items() if k not in ("optimizer", "ema")}
    ck["state"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state"].items()}
    torch.save(ck, f"{OUT}/{name}")
    n = sum(v.numel() for v in ck["state"].values())
    print(name, ck["kind"], f"{n / 1e6:.1f}M params", f"{os.path.getsize(f'{OUT}/{name}') / 2**20:.0f} MB",
          "step", ck.get("step"), "dev_cer", ck.get("dev_cer"), flush=True)
print("CONFORMERS_COMPLETE", flush=True)
