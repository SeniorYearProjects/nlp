"""CPU kernel: one commit to the demo Space with the float16 Conformers (from the franco-conformers kernel output),
their vocabulary, the app files and the current franco package, removing the Transformer weights the Space used to
serve (Spaces hold 1 GB). Also stores the float16 Conformer v2 in the model repo next to the second seed."""
import glob
import os
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import find, sh, unpack_code  # noqa: E402

code = unpack_code()
sh("pip install -q huggingface_hub")
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi  # noqa: E402

SPACE, MODEL = "karimzakzouk/franco-egyptian-arabic-demo", "karimzakzouk/franco-egyptian-arabic"
api = HfApi(token=open(find("hf_token.txt")).read().strip())

ops = [CommitOperationAdd(f"models/{name}", find(name)) for name in ("conformer_v2.pt", "conformer_seed2.pt")]
ops.append(CommitOperationAdd("models/conformer_vocab.json", find("conformer_vocab.json")))
ops += [CommitOperationAdd(name, find(f"space_{name}")) for name in ("app.py", "requirements.txt", "README.md")]
ops += [CommitOperationAdd(path, f"{code}/{path}") for path in sorted(glob.glob("franco/**/*.py", recursive=True))]
old = [f for f in api.list_repo_files(SPACE, repo_type="space") if f.startswith("models/transformer_") or f == "models/vocab.json"]
ops += [CommitOperationDelete(f) for f in old]
api.create_commit(SPACE, ops, repo_type="space", commit_message="Two-Conformer ensemble")
print("space updated; removed", old, flush=True)

api.upload_file(path_or_fileobj=find("conformer_v2.pt"), path_in_repo="conformer_v2/conformer_v2_fp16.pt",
                repo_id=MODEL, commit_message="Conformer v2 (float16)")
api.upload_file(path_or_fileobj=find("conformer_vocab.json"), path_in_repo="conformer_v2/vocab.json", repo_id=MODEL,
                commit_message="Conformer vocabulary")
print("HF_PUSH_COMPLETE", flush=True)
