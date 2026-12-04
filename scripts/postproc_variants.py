"""Scores blanket orthography post-processing variants (hamza, alef maqsura, taa marbuta, digits) of an evaluate.py
hypothesis file against the record references, and prints how often the references use each spelling."""
import json, sys, re
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein
recs = pq.read_table(sys.argv[1]).to_pylist()
hyps = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(sys.argv[2])}
cols = recs[0].keys()
idk = "id" if "id" in cols else list(cols)[0]
refk = [k for k in cols if k.lower() in ("egyptian", "target", "ref", "arabic")][0]
pairs = [(hyps[r[idk]], r[refk]) for r in recs if r[idk] in hyps]
AI = "٠١٢٣٤٥٦٧٨٩"
V = {
 "raw": lambda s: s,
 "strip_hamza_alef": lambda s: s.translate(str.maketrans("أإآ", "ااا")),
 "strip_أإ_keep_آ": lambda s: s.translate(str.maketrans("أإ", "اا")),
 "strip_إ_only": lambda s: s.replace("إ", "ا"),
 "strip_أ_only": lambda s: s.replace("أ", "ا"),
 "ى_to_ي": lambda s: s.replace("ى", "ي"),
 "ي_final_to_ى": lambda s: re.sub("ي\\b", "ى", s),
 "ة_to_ه": lambda s: s.replace("ة", "ه"),
 "digits_arabic_indic": lambda s: s.translate(str.maketrans("0123456789", AI)),
}
def cer(f):
    e = n = 0
    for h, r in pairs:
        e += Levenshtein.distance(f(h), r); n += len(r)
    return e / n
print(len(pairs), "records")
for k, f in V.items(): print(f"{k:24s} {100*cer(f):.3f}")
# ref convention stats
ref = "".join(r for _, r in pairs); hyp = "".join(h for h, _ in pairs)
for c in "أإآاىيةه": print(c, "ref", ref.count(c), "hyp", hyp.count(c))
print("ref western digits", sum(ref.count(d) for d in "0123456789"), "arabic-indic", sum(ref.count(d) for d in AI))
