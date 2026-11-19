"""Sent through `colab exec`: starts a job in its own process group and keeps the kernel busy until it ends,
since Colab keeps the VM alive based on kernel activity. Edit JOB/LOG before sending."""

import subprocess
import time

JOB = "python -m scripts.train --cache /content/cache --out /content/drive/MyDrive/franco-nlp/runs/transformer_base --max-tokens 48000 --max-steps 70000 --eval-every 2500 --save-every-min 20"
LOG = "/content/work/logs/train_transformer_base.log"

process = subprocess.Popen(f"cd /content/work && {JOB} >> {LOG} 2>&1", shell=True, start_new_session=True)
print(f"started pid {process.pid}", flush=True)
while process.poll() is None:
    time.sleep(60)
print(f"job exited with code {process.returncode}", flush=True)
