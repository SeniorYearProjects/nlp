import argparse
import csv
import json
import sys
import time
import unicodedata

from franco.inference import Transliterator, load_vocabs
from franco.metrics import score
from franco.models import load_model

csv.field_size_limit(sys.maxsize)
ARABIC_DIGITS = str.maketrans("0123456789۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩" * 2)
ARABIC_PUNCT = str.maketrans(",?;%", "،؟؛٪")


def find_column(header: list[str], wanted: str, fallback: int) -> int:
    lowered = [h.strip().lstrip("\ufeff").lower() for h in header]
    return lowered.index(wanted) if wanted in lowered else fallback


def read_rows(path: str, id_col: str, text_col: str) -> tuple[list[str], list[str], list[str] | None]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        i_id, i_text = find_column(header, id_col, 0), find_column(header, text_col, 1)
        i_ref = find_column(header, "egyptian", -1)
        ids, texts, refs = [], [], []
        for row in reader:
            ids.append(row[i_id])
            texts.append(row[i_text] if i_text < len(row) else "")
            refs.append(row[i_ref] if 0 <= i_ref < len(row) else None)
    return ids, texts, refs if all(r is not None for r in refs) and i_ref >= 0 else None


def write_rows(path: str, header: list[str], rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def merge(parts: list[str], output: str) -> None:
    rows = []
    for part in parts:
        with open(part, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader)
            rows.extend(reader)
    rows.sort(key=lambda r: int(r[0]))
    write_rows(output, ["ID", "Egyptian"], ((r[1], r[2]) for r in rows))
    print(f"merged {len(parts)} parts into {output}: {len(rows):,} rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transliterate a Franco CSV (ID, Franco) into an ID, Egyptian CSV.")
    parser.add_argument("--input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", nargs="+", help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble weight per checkpoint (default: equal)")
    parser.add_argument("--vocab", nargs="+",
                        help="one shared vocab.json or one per --checkpoint (first vocab is the primary output vocab)")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--mbr", action="store_true", help="rerank the beam by expected edit distance")
    parser.add_argument("--mbr-temp", type=float, default=1.0, help="temperature for MBR posterior weighting")
    parser.add_argument("--diversity-groups", type=int, default=1, help="number of diverse beam groups (must divide --beam)")
    parser.add_argument("--diversity-penalty", type=float, default=0.0, help="Hamming diversity penalty across beam groups")
    parser.add_argument("--chunk-mbr", action="store_true", help="decode long lines under shifted chunk boundaries and pick MBR consensus")
    parser.add_argument("--chunk-views", type=int, default=3, help="number of boundary views when --chunk-mbr is set")
    parser.add_argument("--prob-avg", action="store_true", help="average ensemble probabilities instead of log-probabilities")
    parser.add_argument("--pack-lines", action="store_true", help="pack consecutive sentences within a line up to --max-len")
    parser.add_argument("--rerank", nargs="+", help="right-to-left checkpoints that rescore the beam (needs --mbr)")
    parser.add_argument("--rerank-vocab", nargs="+", help="optional vocab(s) for --rerank checkpoints (default: primary vocab)")
    parser.add_argument("--rerank-weight", type=float, default=0.5)
    parser.add_argument("--arabic-only", action="store_true", help="never emit Latin letters")
    parser.add_argument("--arabic-digits", action="store_true",
                        help="write every digit as Arabic-Indic (٠-٩), as the test answers do; references are "
                             "converted the same way before scoring")
    parser.add_argument("--arabic-punct", action="store_true",
                        help="write , ? ; %% as ، ؟ ؛ ٪ (the decimal point stays); references are converted too")
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=240_000)
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--text-col", default="franco")
    parser.add_argument("--shard", help="i/n: process every n-th row starting at row i; merge parts with --merge")
    parser.add_argument("--merge", nargs="+", help="shard outputs to combine into --output")
    args = parser.parse_args()

    if args.merge:
        merge(args.merge, args.output)
        return

    ids, texts, refs = read_rows(args.input, args.id_col, args.text_col)
    rows = list(range(len(ids)))
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        rows = rows[i::n]
    print(f"{len(ids):,} rows in {args.input}; processing {len(rows):,}", flush=True)

    models = [load_model(path)[0] for path in args.checkpoint]
    primary_vocab, model_vocabs = load_vocabs(args.vocab, len(models))
    rerankers = [load_model(path)[0] for path in args.rerank or []]
    rerank_vocabs = load_vocabs(args.rerank_vocab, len(rerankers))[1] if (rerankers and args.rerank_vocab) else None
    transliterator = Transliterator(models, primary_vocab, beam=args.beam, alpha=args.alpha,
                                    max_len=args.max_len, batch_tokens=args.batch_tokens, weights=args.weights,
                                    mbr=args.mbr, mbr_temp=args.mbr_temp, prob_avg=args.prob_avg,
                                    pack_lines=args.pack_lines, arabic_only=args.arabic_only,
                                    rerankers=rerankers, rerank_weight=args.rerank_weight,
                                    model_vocabs=model_vocabs, rerank_vocabs=rerank_vocabs,
                                    diversity_groups=args.diversity_groups, diversity_penalty=args.diversity_penalty,
                                    chunk_mbr=args.chunk_mbr, chunk_views=args.chunk_views)
    start = time.time()
    outputs = [unicodedata.normalize("NFC", h) for h in transliterator.records([texts[r] for r in rows])]
    elapsed = time.time() - start
    for flag, table in ((args.arabic_digits, ARABIC_DIGITS), (args.arabic_punct, ARABIC_PUNCT)):
        if flag:
            outputs = [out.translate(table) for out in outputs]
            refs = [ref.translate(table) for ref in refs] if refs is not None else None

    empty = sum(1 for r, out in zip(rows, outputs) if texts[r].strip() and not out.strip())
    if args.shard:
        write_rows(args.output, ["row", "ID", "Egyptian"], ((r, ids[r], out) for r, out in zip(rows, outputs)))
    else:
        write_rows(args.output, ["ID", "Egyptian"], ((ids[r], out) for r, out in zip(rows, outputs)))
    summary = {"rows": len(rows), "empty_outputs_for_nonempty_inputs": empty, "seconds": round(elapsed, 1),
               "chars_per_second": round(sum(len(texts[r]) for r in rows) / max(elapsed, 1e-9))}
    if refs is not None:
        summary["scores"] = score(outputs, [refs[r] for r in rows])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
