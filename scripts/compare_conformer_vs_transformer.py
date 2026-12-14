import argparse
import csv
import json
import os
from collections import Counter

import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from franco import data as D
from franco import text as T
from franco.metrics import score
from scripts.analyze_errors import line_triples, orthographic
from scripts.eda_special_cases import flags


def analyze_hyps(records: list[dict], hyps_map: dict[int, str]) -> dict:
    groups: dict[str, Counter] = {}
    substitutions, insertions, deletions = Counter(), Counter(), Counter()
    newline_edits = 0
    lines = Counter()
    folded = Counter()
    for record in records:
        rid = record["id"]
        ref = record["egyptian"]
        hyp = hyps_map[rid]
        _, mode = D.align_lines(D.Record(rid, record["franco"], ref))
        group = groups.setdefault(mode, Counter())
        edits = Levenshtein.distance(hyp, ref)
        group.update(records=1, edits=edits, ref_chars=len(ref))
        folded.update(
            edits=Levenshtein.distance(orthographic(hyp), orthographic(ref)),
            ref_chars=len(orthographic(ref)),
        )
        if mode == "misaligned":
            continue
        for _, hyp_line, ref_line in line_triples(record["franco"], hyp, ref):
            line_edits = Levenshtein.distance(hyp_line, ref_line)
            lines.update(lines=1, exact=line_edits == 0, edits=line_edits, ref_chars=len(ref_line))
        for op in Levenshtein.editops(hyp, ref):
            if op.tag == "replace":
                substitutions[(hyp[op.src_pos], ref[op.dest_pos])] += 1
            elif op.tag == "insert":
                insertions[ref[op.dest_pos]] += 1
            else:
                deletions[hyp[op.src_pos]] += 1
            newline_edits += (op.tag != "insert" and hyp[op.src_pos] == "\n") or (
                op.tag != "delete" and ref[op.dest_pos] == "\n"
            )

    total_edits = sum(g["edits"] for g in groups.values())
    total_chars = sum(g["ref_chars"] for g in groups.values())
    return {
        "cer_pooled": total_edits / total_chars,
        "cer_pooled_orthography_folded": folded["edits"] / folded["ref_chars"],
        "by_alignment": {
            mode: {
                "records": g["records"],
                "cer_pooled": g["edits"] / g["ref_chars"],
                "share_of_edits": g["edits"] / total_edits,
                "share_of_ref_chars": g["ref_chars"] / total_chars,
            }
            for mode, g in sorted(groups.items())
        },
        "aligned_lines": {
            "lines": lines["lines"],
            "exact_match": lines["exact"] / max(1, lines["lines"]),
            "cer_pooled": lines["edits"] / max(1, lines["ref_chars"]),
        },
        "edit_types_aligned_records": {
            "substitutions": sum(substitutions.values()),
            "insertions": sum(insertions.values()),
            "deletions": sum(deletions.values()),
            "involving_newline": newline_edits,
        },
        "top_substitutions_hyp_to_ref": [
            [f"{h!r}->{r!r}", n] for (h, r), n in substitutions.most_common(15)
        ],
    }


def special_case_breakdown(records: list[dict], hyps_map: dict[int, str]) -> dict:
    rows, errors, chars = Counter(), Counter(), Counter()
    cutoff_ids: set[int] = set()
    for record in records:
        rid = record["id"]
        ref, hyp = record["egyptian"].strip(), hyps_map[rid].strip()
        f = flags(record["franco"], record["egyptian"])
        is_cut = len(ref) > 1.1 * len(hyp)
        if is_cut:
            cutoff_ids.add(rid)
        f["cut_off"] = is_cut
        f["non_cut_off"] = not is_cut
        f["all"] = True
        e = Levenshtein.distance(hyp, ref)
        for name, on in f.items():
            if on:
                rows[name] += 1
                errors[name] += e
                chars[name] += len(ref)

    total_rows, total_errors = rows["all"], errors["all"]
    clusters = {
        name: {
            "rows": rows[name],
            "row_share": rows[name] / total_rows,
            "error_share": errors[name] / total_errors,
            "cer": errors[name] / max(1, chars[name]),
        }
        for name in rows
    }
    return {"clusters": clusters, "cutoff_ids": sorted(cutoff_ids)}


def subset_metrics(records: list[dict], hyps_map: dict[int, str], ids: set[int]) -> dict:
    sub = [r for r in records if r["id"] in ids]
    return score([hyps_map[r["id"]] for r in sub], [r["egyptian"] for r in sub])


def paired_stats(records: list[dict], base_map: dict[int, str], new_map: dict[int, str], ids: set[int]) -> dict:
    wins = ties = losses = 0
    base_edits = new_edits = ref_chars = 0
    for r in records:
        if r["id"] not in ids:
            continue
        ref = r["egyptian"]
        eb = Levenshtein.distance(base_map[r["id"]], ref)
        en = Levenshtein.distance(new_map[r["id"]], ref)
        base_edits += eb
        new_edits += en
        ref_chars += len(ref)
        if en < eb:
            wins += 1
        elif en > eb:
            losses += 1
        else:
            ties += 1
    n = wins + ties + losses
    return {
        "records": n,
        "conformer_wins": wins,
        "ties": ties,
        "transformer_wins": losses,
        "conformer_win_rate": wins / max(1, n),
        "conformer_win_rate_ex_ties": wins / max(1, wins + losses),
        "edits_saved": base_edits - new_edits,
        "base_edits": base_edits,
        "new_edits": new_edits,
        "ref_chars": ref_chars,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--transformer-csv", required=True)
    parser.add_argument("--conformer-hyps", required=True)
    parser.add_argument("--transformer-dev-json", required=True)
    parser.add_argument("--transformer-test-summary", required=True)
    parser.add_argument("--conformer-dev-json", required=True)
    parser.add_argument("--conformer-test-json", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records = [
        r
        for r in pq.read_table(args.records).to_pylist()
        if T.is_testlike(r["franco"], r["egyptian"])
    ]
    with open(args.transformer_csv, encoding="utf-8") as fh:
        tf_hyps = {int(row["ID"]): row["Egyptian"] for row in csv.DictReader(fh)}
    with open(args.conformer_hyps, encoding="utf-8") as fh:
        cf_hyps = {row["id"]: row["hyp"] for row in map(json.loads, fh)}

    all_ids = {r["id"] for r in records}
    assert set(tf_hyps) == all_ids, "Transformer CSV IDs do not match test-like records"
    assert set(cf_hyps) == all_ids, "Conformer JSONL IDs do not match test-like records"

    tf_dev = json.load(open(args.transformer_dev_json))
    tf_test_sum = json.load(open(args.transformer_test_summary))["ens_ft4_w2211"]
    cf_dev = json.load(open(args.conformer_dev_json))
    cf_test = json.load(open(args.conformer_test_json))

    total_src_chars = sum(len(r["franco"]) for r in records)
    tf_all = score([tf_hyps[r["id"]] for r in records], [r["egyptian"] for r in records])
    cf_all = score([cf_hyps[r["id"]] for r in records], [r["egyptian"] for r in records])

    tf_sc = special_case_breakdown(records, tf_hyps)
    cf_sc = special_case_breakdown(records, cf_hyps)

    tf_cut = set(tf_sc["cutoff_ids"])
    cf_cut = set(cf_sc["cutoff_ids"])
    tf_noncut = all_ids - tf_cut
    cf_noncut = all_ids - cf_cut
    shared_noncut = all_ids - (tf_cut | cf_cut)

    tf_err = analyze_hyps(records, tf_hyps)
    cf_err = analyze_hyps(records, cf_hyps)

    report = {
        "counts": {
            "dev_testlike": cf_dev["records"],
            "test_testlike": len(records),
            "test_total_src_chars": total_src_chars,
            "tf_cutoff_count": len(tf_cut),
            "cf_cutoff_count": len(cf_cut),
            "cutoff_overlap_count": len(tf_cut & cf_cut),
            "shared_noncut_count": len(shared_noncut),
        },
        "dev": {
            "transformer_ens4": {k: tf_dev[k] for k in ("cer_pooled", "cer_mean", "wer_pooled", "wer_mean", "exact_match", "seconds")},
            "conformer_p2_best": {k: cf_dev[k] for k in ("cer_pooled", "cer_mean", "wer_pooled", "wer_mean", "exact_match", "seconds")},
        },
        "heldout_all": {
            "transformer_ens4": {**tf_all, "seconds": tf_test_sum["seconds"], "chars_per_second": round(total_src_chars / tf_test_sum["seconds"], 1)},
            "conformer_p2_best": {**cf_all, "seconds": cf_test["seconds"], "chars_per_second": round(total_src_chars / cf_test["seconds"], 1)},
        },
        "heldout_non_cutoff_own": {
            "transformer_ens4": subset_metrics(records, tf_hyps, tf_noncut),
            "conformer_p2_best": subset_metrics(records, cf_hyps, cf_noncut),
        },
        "heldout_non_cutoff_tf_mask_1735": {
            "transformer_ens4": subset_metrics(records, tf_hyps, tf_noncut),
            "conformer_p2_best": subset_metrics(records, cf_hyps, tf_noncut),
        },
        "heldout_non_cutoff_shared": {
            "transformer_ens4": subset_metrics(records, tf_hyps, shared_noncut),
            "conformer_p2_best": subset_metrics(records, cf_hyps, shared_noncut),
        },
        "special_cases": {
            "transformer_ens4": tf_sc["clusters"],
            "conformer_p2_best": cf_sc["clusters"],
        },
        "error_analysis": {
            "transformer_ens4": tf_err,
            "conformer_p2_best": cf_err,
        },
        "paired": {
            "all_1835": paired_stats(records, tf_hyps, cf_hyps, all_ids),
            "tf_noncut_1735": paired_stats(records, tf_hyps, cf_hyps, tf_noncut),
            "shared_noncut": paired_stats(records, tf_hyps, cf_hyps, shared_noncut),
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    # Print clean summary tables
    print("=== 1. Headline Comparison (Test-Shaped Records) ===")
    print(f"{'Split / Subset':<46} {'TF-Ens4 CER':>11} {'CF-v2 CER':>11} {'Delta CER':>10} | {'TF-Ens4 WER':>11} {'CF-v2 WER':>11} {'Delta WER':>10}")
    rows_print = [
        ("Dev (1,887 records)", report["dev"]["transformer_ens4"], report["dev"]["conformer_p2_best"]),
        ("Held-out all (1,835 records)", report["heldout_all"]["transformer_ens4"], report["heldout_all"]["conformer_p2_best"]),
        (f"Held-out non-cut-off (own mask: {len(tf_noncut)}/{len(cf_noncut)})", report["heldout_non_cutoff_own"]["transformer_ens4"], report["heldout_non_cutoff_own"]["conformer_p2_best"]),
        (f"Held-out non-cut-off (TF mask, {len(tf_noncut)} recs)", report["heldout_non_cutoff_tf_mask_1735"]["transformer_ens4"], report["heldout_non_cutoff_tf_mask_1735"]["conformer_p2_best"]),
        (f"Held-out non-cut-off (shared, {len(shared_noncut)} recs)", report["heldout_non_cutoff_shared"]["transformer_ens4"], report["heldout_non_cutoff_shared"]["conformer_p2_best"]),
    ]
    for label, a, b in rows_print:
        dc = (b["cer_pooled"] - a["cer_pooled"]) * 100
        dw = (b["wer_pooled"] - a["wer_pooled"]) * 100
        print(f"{label:<46} {a['cer_pooled']*100:>10.2f}% {b['cer_pooled']*100:>10.2f}% {dc:>+9.2f} | {a['wer_pooled']*100:>10.2f}% {b['wer_pooled']*100:>10.2f}% {dw:>+9.2f}")

    print("\n=== 2. Speed & Efficiency on T4 (1,835 Held-Out Records) ===")
    print(f"  TF 4-Model Ensemble (333.3M, beam 4 + MBR): {tf_test_sum['seconds']:.1f}s ({tf_test_sum['seconds']/60:.1f} min) | {report['heldout_all']['transformer_ens4']['chars_per_second']:.0f} src chars/s")
    print(f"  Conformer v2 Single (127.4M, greedy)      : {cf_test['seconds']:.1f}s ({cf_test['seconds']/60:.1f} min) | {report['heldout_all']['conformer_p2_best']['chars_per_second']:.0f} src chars/s")
    print(f"  Speedup: {tf_test_sum['seconds'] / cf_test['seconds']:.2f}x faster | {333.3 / 127.4:.2f}x fewer params")

    print("\n=== 3. Special-Case Error Breakdown (1,835 Held-Out Records) ===")
    order = [
        "all", "cut_off", "non_cut_off", "lines_misaligned", "lines_match_exactly",
        "lines_match_without_blanks", "bullets_or_numbered_lists", "indic_digits",
        "numbers_as_words", "english_sentences", "emoji_or_symbols",
    ]
    print(f"{'Group':<28} {'TF Rows%':>8} {'TF Err%':>8} {'TF CER':>8} | {'CF Rows%':>8} {'CF Err%':>8} {'CF CER':>8} {'Delta':>8}")
    for g in order:
        ta = tf_sc["clusters"][g]
        ca = cf_sc["clusters"][g]
        print(f"{g:<28} {ta['row_share']*100:>7.1f}% {ta['error_share']*100:>7.1f}% {ta['cer']*100:>7.2f}% | "
              f"{ca['row_share']*100:>7.1f}% {ca['error_share']*100:>7.1f}% {ca['cer']*100:>7.2f}% {(ca['cer']-ta['cer'])*100:>+7.2f}")

    print("\n=== 4. Alignment, Orthography-Folded & Line-Level Metrics (Held-Out) ===")
    print(f"  Orthography-folded CER : TF={tf_err['cer_pooled_orthography_folded']*100:.2f}% | CF={cf_err['cer_pooled_orthography_folded']*100:.2f}% ({(cf_err['cer_pooled_orthography_folded']-tf_err['cer_pooled_orthography_folded'])*100:+.2f} pp)")
    print(f"  Aligned lines ({tf_err['aligned_lines']['lines']:,}): "
          f"Exact TF={tf_err['aligned_lines']['exact_match']*100:.2f}% vs CF={cf_err['aligned_lines']['exact_match']*100:.2f}% | "
          f"Line CER TF={tf_err['aligned_lines']['cer_pooled']*100:.2f}% vs CF={cf_err['aligned_lines']['cer_pooled']*100:.2f}%")
    for m in ("exact", "nonblank", "misaligned"):
        ta = tf_err["by_alignment"][m]
        ca = cf_err["by_alignment"][m]
        print(f"  Alignment={m:<10} ({ta['records']:4d} recs): TF CER={ta['cer_pooled']*100:.2f}% vs CF CER={ca['cer_pooled']*100:.2f}% ({(ca['cer_pooled']-ta['cer_pooled'])*100:+.2f} pp)")

    print("\n=== 5. Record-Level Paired Comparison (Conformer v2 vs TF 4-Model Ensemble) ===")
    for k, p in report["paired"].items():
        print(f"  {k:<16} ({p['records']} recs): CF wins={p['conformer_wins']} ({p['conformer_win_rate']*100:.1f}%), "
              f"ties={p['ties']}, TF wins={p['transformer_wins']} | "
              f"win rate ex-ties={p['conformer_win_rate_ex_ties']*100:.1f}% | edits saved={p['edits_saved']:,}")


if __name__ == "__main__":
    main()
