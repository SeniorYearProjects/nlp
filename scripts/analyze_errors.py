import argparse
import json
import re
from collections import Counter

import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from franco import data as D

_ORTHOGRAPHY = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه",
                              **{digit: str(i) for i, digit in enumerate("٠١٢٣٤٥٦٧٨٩")}})
_MARKS = re.compile("[\u064B-\u0652\u0640]")


def orthographic(text: str) -> str:
    """Folds spelling variants that do not change the word: hamza seats on alef, alef maqsura, taa marbuta,
    Arabic-Indic digits, diacritics and tatweel."""
    return _MARKS.sub("", text.translate(_ORTHOGRAPHY))


def line_triples(franco: str, hyp: str, ref: str) -> list[tuple[str, str, str]]:
    """Source, hypothesis and reference lines when all three line up, else nothing."""
    src_lines, hyp_lines, ref_lines = franco.split("\n"), hyp.split("\n"), ref.split("\n")
    if not len(src_lines) == len(hyp_lines) == len(ref_lines):
        src_lines, hyp_lines, ref_lines = ([line for line in lines if line.strip()] for lines in (src_lines, hyp_lines, ref_lines))
    if not len(src_lines) == len(hyp_lines) == len(ref_lines):
        return []
    return [(s.strip(), h.strip(), r.strip()) for s, h, r in zip(src_lines, hyp_lines, ref_lines) if r.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Break record-level errors down by alignment type and character confusions.")
    parser.add_argument("--records", required=True)
    parser.add_argument("--hyps", required=True, help="JSONL with id and hyp, from evaluate.py --hyps")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--examples", type=int, default=8, help="correct and wrong short lines to include")
    parser.add_argument("--out")
    args = parser.parse_args()

    records = {r["id"]: r for r in pq.read_table(args.records).to_pylist()}
    with open(args.hyps, encoding="utf-8") as fh:
        hyps = {row["id"]: row["hyp"] for row in map(json.loads, fh)}

    groups: dict[str, Counter] = {}
    substitutions, insertions, deletions = Counter(), Counter(), Counter()
    newline_edits = 0
    lines = Counter()
    folded = Counter()
    correct, wrong = [], []
    for rid, hyp in hyps.items():
        record = records[rid]
        ref = record["egyptian"]
        _, mode = D.align_lines(D.Record(rid, record["franco"], ref))
        group = groups.setdefault(mode, Counter())
        edits = Levenshtein.distance(hyp, ref)
        group.update(records=1, edits=edits, ref_chars=len(ref))
        folded.update(edits=Levenshtein.distance(orthographic(hyp), orthographic(ref)), ref_chars=len(orthographic(ref)))
        if mode == "misaligned":
            continue
        for src_line, hyp_line, ref_line in line_triples(record["franco"], hyp, ref):
            line_edits = Levenshtein.distance(hyp_line, ref_line)
            lines.update(lines=1, exact=line_edits == 0, edits=line_edits, ref_chars=len(ref_line))
            if 25 <= len(src_line) <= 90:
                (correct if line_edits == 0 else wrong).append((line_edits, src_line, hyp_line, ref_line))
        for op in Levenshtein.editops(hyp, ref):
            if op.tag == "replace":
                substitutions[(hyp[op.src_pos], ref[op.dest_pos])] += 1
            elif op.tag == "insert":
                insertions[ref[op.dest_pos]] += 1
            else:
                deletions[hyp[op.src_pos]] += 1
            newline_edits += (op.tag != "insert" and hyp[op.src_pos] == "\n") or (op.tag != "delete" and ref[op.dest_pos] == "\n")

    total_edits = sum(g["edits"] for g in groups.values())
    total_chars = sum(g["ref_chars"] for g in groups.values())
    summary = {"cer_pooled": total_edits / total_chars, "by_alignment": {}}
    for mode, g in sorted(groups.items()):
        summary["by_alignment"][mode] = {
            "records": g["records"], "cer_pooled": g["edits"] / g["ref_chars"],
            "share_of_edits": g["edits"] / total_edits, "share_of_ref_chars": g["ref_chars"] / total_chars,
        }
    summary["cer_pooled_orthography_folded"] = folded["edits"] / folded["ref_chars"]
    summary["aligned_lines"] = {"lines": lines["lines"], "exact_match": lines["exact"] / max(1, lines["lines"]),
                                "cer_pooled": lines["edits"] / max(1, lines["ref_chars"])}
    summary["edit_types_aligned_records"] = {
        "substitutions": sum(substitutions.values()), "insertions": sum(insertions.values()),
        "deletions": sum(deletions.values()), "involving_newline": newline_edits,
    }
    summary["top_substitutions_hyp_to_ref"] = [[f"{h!r}->{r!r}", n] for (h, r), n in substitutions.most_common(args.top)]
    summary["top_missing_chars"] = [[repr(c), n] for c, n in insertions.most_common(args.top)]
    summary["top_extra_chars"] = [[repr(c), n] for c, n in deletions.most_common(args.top)]
    wrong.sort(key=lambda example: example[0])
    summary["examples"] = {
        "correct": [{"franco": s, "hyp": h} for _, s, h, _ in correct[:: max(1, len(correct) // args.examples)][: args.examples]],
        "wrong": [{"franco": s, "hyp": h, "ref": r, "edits": e} for e, s, h, r in wrong[:: max(1, len(wrong) // args.examples)][: args.examples]],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
