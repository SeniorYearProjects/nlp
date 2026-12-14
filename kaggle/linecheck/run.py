"""GPU kernel (T4): does it matter whether the hidden test is split and scored per row or per line? Decodes a sample of
test-like dev rows with the final ensemble twice, as whole rows and line by line, and compares the outputs; then
scores the rows both ways (per-line scoring only exists for rows whose Franco and Egyptian have the same line count)."""
import glob
import json
import os
import random
import sys

for root, _, files in os.walk("/kaggle/input"):
    if "common.py" in files:
        sys.path.insert(0, root)
from common import WORK, find, sh, unpack_code  # noqa: E402

LINKS = {  # final/ name: (kernel whose output holds it, path under ft/)
    "transformer_big_ft.pt": ("franco-ft-b", "big/best.pt"),
    "transformer_base_ft.pt": ("franco-ft-b", "base/last.pt"),
    "transformer_big2_ft.pt": ("franco-ft-c", "big2/best.pt"),
    "transformer_e8d4_ft2.pt": ("franco-ft-c", "e8d4/best.pt"),
}

code = unpack_code()
sh("pip install -q rapidfuzz")
os.makedirs(f"{code}/final", exist_ok=True)
os.symlink(find("vocab.json"), f"{code}/final/vocab.json")
for name, (kernel, rel) in LINKS.items():
    hits = [h for h in glob.glob(f"/kaggle/input/**/ft/{rel}", recursive=True) if kernel in h]
    if not hits:
        raise FileNotFoundError(f"{kernel}: ft/{rel}")
    os.symlink(hits[0], f"{code}/final/{name}")

import pyarrow.parquet as pq  # noqa: E402

from franco import text as T  # noqa: E402
from franco.inference import Transliterator  # noqa: E402
from franco.metrics import score  # noqa: E402
from franco.models import load_model  # noqa: E402
from franco.vocab import CharVocab  # noqa: E402
from scripts.make_submissions import CANDIDATES, DECODE  # noqa: E402

rows = [r for r in pq.read_table(find("dev_records.parquet")).to_pylist() if T.is_testlike(r["franco"], r["egyptian"])]
rows = random.Random(0).sample(rows, 200)
checkpoints, weights = CANDIDATES["ens_ft4_w2211"]
t = Transliterator([load_model(p)[0] for p in checkpoints], CharVocab.load("final/vocab.json"), weights=weights,
                   batch_tokens=80_000, **DECODE)
as_rows = t.records([r["franco"] for r in rows])
lines = [line for r in rows for line in r["franco"].split("\n")]
out = iter(t.records(lines))
by_line = ["\n".join(next(out) for _ in r["franco"].split("\n")) for r in rows]

aligned = [i for i, r in enumerate(rows) if r["franco"].count("\n") == r["egyptian"].count("\n")]
pairs = [(h, g) for i in aligned for h, g in zip(as_rows[i].split("\n"), rows[i]["egyptian"].split("\n"))
         if h.strip() or g.strip()]
result = {
    "rows": len(rows), "multi_line_rows": sum("\n" in r["franco"].strip() for r in rows), "lines": len(lines),
    "rows_identical_as_rows_vs_line_by_line": sum(a == b for a, b in zip(as_rows, by_line)),
    "rows_with_same_line_count_in_reference": len(aligned),
    "per_row_all_rows": score(as_rows, [r["egyptian"] for r in rows]),
    "per_row_aligned_rows": score([as_rows[i] for i in aligned], [rows[i]["egyptian"] for i in aligned]),
    "per_line_aligned_rows": score([h for h, _ in pairs], [g for _, g in pairs]),
    "differences": [{"id": r["id"], "row": a[:300], "line_by_line": b[:300]}
                    for a, b, r in zip(as_rows, by_line, rows) if a != b][:5],
}
print(json.dumps(result, indent=1, ensure_ascii=False), flush=True)
with open(f"{WORK}/linecheck.json", "w") as fh:
    json.dump(result, fh, indent=1, ensure_ascii=False)
print("LINECHECK_COMPLETE", flush=True)
