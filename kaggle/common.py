"""Shared by the Kaggle kernels: find attached inputs wherever Kaggle mounts them and unpack the code."""
import glob
import os
import subprocess
import sys
import tarfile

WORK = "/kaggle/working"


def find(name: str) -> str:
    """Path of the first attached input file called `name` (Kaggle has mounted inputs at more than one layout)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def unpack_code() -> str:
    code = "/kaggle/code"
    if not os.path.isdir(f"{code}/franco"):
        archive = glob.glob("/kaggle/input/**/code.tgz", recursive=True)
        if archive:
            with tarfile.open(archive[0]) as tar:
                tar.extractall(code)
        else:  # Kaggle may have unpacked the archive on upload
            subprocess.run(["cp", "-r", os.path.dirname(find("franco/__init__.py")) + "/..", code], check=True)
    sys.path.insert(0, code)
    os.chdir(code)
    return code


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
