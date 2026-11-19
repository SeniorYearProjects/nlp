"""Runs on the Colab VM: unpacks the uploaded code, installs dependencies, fetches the course dataset."""

import os
import subprocess
import tarfile

WORK = "/content/work"
CODE_ARCHIVE = "/content/code.tgz"
DATASET = "/content/data/dataset.csv"
DATASET_DRIVE_ID = "1I7BSLiOFOf9J2tybgXZQ5YovF7jwXhUR"

os.makedirs(f"{WORK}/logs", exist_ok=True)
with tarfile.open(CODE_ARCHIVE) as archive:
    archive.extractall(WORK, filter="data")
subprocess.run(["pip", "install", "-q", "-r", f"{WORK}/requirements.txt"], check=True)

if not os.path.exists(DATASET):
    os.makedirs(os.path.dirname(DATASET), exist_ok=True)
    subprocess.run(["gdown", "-q", DATASET_DRIVE_ID, "-O", DATASET], check=True)

print("code:", sorted(os.listdir(WORK)), "| dataset bytes:", os.path.getsize(DATASET))
