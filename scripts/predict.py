import argparse
import csv
import json
import sys
import time
import unicodedata

from franco import text as T
from franco.inference import Transliterator
from franco.metrics import score
from franco.models import load_model
from franco.vocab import CharVocab

csv.field_size_limit(sys.maxsize)
ARABIC_DIGITS = T.ARABIC_DIGITS
ARABIC_PUNCT = T.ARABIC_PUNCT


def make_postproc(arabic_digits: bool = False, arabic_punct: bool = False, keep_numeric_comma: bool = False):
    if not arabic_digits and not arabic_punct:
        return None

    def fn(text: str) -> str:
        if arabic_digits:
            text = T.to_arabic_digits(text)
        if arabic_punct:
            text = T.to_arabic_punct(text, keep_numeric_comma=keep_numeric_comma)
        return text

    return fn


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


def merge(parts: list[str], output: str, input_csv: str | None = None, id_col: str = "id", text_col: str = "franco",
          postproc=None) -> None:
    rows = []
    for part in parts:
        with open(part, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader)
            rows.extend(reader)
    rows.sort(key=lambda r: int(r[0]))
    write_rows(output, ["ID", "Egyptian"], ((r[1], r[2]) for r in rows))
    print(f"merged {len(parts)} parts into {output}: {len(rows):,} rows", flush=True)
    if input_csv:
        ids, texts, refs = read_rows(input_csv, id_col, text_col)
        outputs = [r[2] for r in rows]
        if [r[1] for r in rows] != ids:
            raise ValueError("merged IDs do not match input CSV order")
        empty = sum(1 for t, out in zip(texts, outputs) if t.strip() and not out.strip())
        summary = {"rows": len(rows), "empty_outputs_for_nonempty_inputs": empty}
        if refs is not None:
            if postproc is not None:
                refs = [postproc(ref) for ref in refs]
            summary["scores"] = score(outputs, refs)
        print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transliterate a Franco CSV (ID, Franco) into an ID, Egyptian CSV.")
    parser.add_argument("--input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", nargs="+", help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble weight per checkpoint (default: equal)")
    parser.add_argument("--vocab")
    parser.add_argument("--aux-checkpoint", nargs="+",
                        help="extra checkpoints with a different character vocab (e.g. Stage 2 Transformers) to step-ensemble")
    parser.add_argument("--aux-vocab", help="CharVocab JSON for --aux-checkpoint (e.g. final/vocab.json)")
    parser.add_argument("--aux-weights", type=float, nargs="+", help="ensemble weight per --aux-checkpoint")
    parser.add_argument("--aux-max-len", type=int, default=0,
                        help="if > 0, apply --aux-checkpoint only on pieces up to this length (e.g. 400)")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--mbr", action="store_true", help="rerank the beam by expected edit distance")
    parser.add_argument("--mbr-temp", type=float, default=1.0, help="temperature for MBR posterior weighting")
    parser.add_argument("--mbr-length-norm", action="store_true",
                        help="apply --alpha GNMT length normalization to beam scores before MBR weighting")
    parser.add_argument("--prob-avg", action="store_true", help="average ensemble probabilities instead of log-probabilities")
    parser.add_argument("--pack-lines", action="store_true", help="pack consecutive sentences within a line up to --max-len")
    parser.add_argument("--arabic-only", action="store_true", help="never emit Latin letters")
    parser.add_argument("--arabic-digits", action="store_true",
                        help="write every digit as Arabic-Indic (٠-٩), as the test answers do; references are "
                             "converted the same way before scoring")
    parser.add_argument("--arabic-punct", action="store_true",
                        help="write , ? ; %% as ، ؟ ؛ ٪ (the decimal point stays); references are converted too")
    parser.add_argument("--keep-numeric-comma", action="store_true",
                        help="with --arabic-punct, keep ASCII ',' between digits (e.g. 17,000 -> ١٧,٠٠٠)")
    parser.add_argument("--hybrid-beam", action="store_true",
                        help="decode fast greedy first and re-decode only flagged / uncertain pieces with --beam")
    parser.add_argument("--hybrid-frac", type=float, default=0.15,
                        help="fraction of pieces to re-decode with beam search under --hybrid-beam")
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=240_000)
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--text-col", default="franco")
    parser.add_argument("--shard", help="i/n: process every n-th row starting at row i; merge parts with --merge")
    parser.add_argument("--merge", nargs="+", help="shard outputs to combine into --output")
    args = parser.parse_args()

    postproc = make_postproc(args.arabic_digits, args.arabic_punct, args.keep_numeric_comma)
    if args.merge:
        merge(args.merge, args.output, args.input, args.id_col, args.text_col, postproc=postproc)
        return

    ids, texts, refs = read_rows(args.input, args.id_col, args.text_col)
    rows = list(range(len(ids)))
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        rows = rows[i::n]
    print(f"{len(ids):,} rows in {args.input}; processing {len(rows):,}", flush=True)

    models = [load_model(path)[0] for path in args.checkpoint]
    aux_models = [load_model(path)[0] for path in args.aux_checkpoint or []]
    aux_vocab = CharVocab.load(args.aux_vocab) if args.aux_vocab else None
    transliterator = Transliterator(models, CharVocab.load(args.vocab), beam=args.beam, alpha=args.alpha,
                                    max_len=args.max_len, batch_tokens=args.batch_tokens, weights=args.weights,
                                    mbr=args.mbr, mbr_temp=args.mbr_temp, mbr_length_norm=args.mbr_length_norm,
                                    mbr_canonicalize=postproc, prob_avg=args.prob_avg, pack_lines=args.pack_lines,
                                    arabic_only=args.arabic_only, hybrid_beam=args.hybrid_beam,
                                    hybrid_frac=args.hybrid_frac, aux_models=aux_models, aux_vocab=aux_vocab,
                                    aux_weights=args.aux_weights, aux_max_len=args.aux_max_len)
    start = time.time()
    outputs = [unicodedata.normalize("NFC", h) for h in transliterator.records([texts[r] for r in rows])]
    elapsed = time.time() - start
    if postproc is not None:
        outputs = [postproc(out) for out in outputs]
        refs = [postproc(ref) for ref in refs] if refs is not None else None

    empty = sum(1 for r, out in zip(rows, outputs) if texts[r].strip() and not out.strip())
    if args.shard:
        write_rows(args.output, ["row", "ID", "Egyptian"], ((r, ids[r], out) for r, out in zip(rows, outputs)))
    else:
        write_rows(args.output, ["ID", "Egyptian"], ((ids[r], out) for r, out in zip(rows, outputs)))
    summary = {"rows": len(rows), "empty_outputs_for_nonempty_inputs": empty, "seconds": round(elapsed, 1),
               "chars_per_second": round(sum(len(texts[r]) for r in rows) / max(elapsed, 1e-9))}
    if args.hybrid_beam:
        summary["hybrid_redecoded_pieces"] = transliterator.hybrid_redecoded
    if refs is not None:
        summary["scores"] = score(outputs, [refs[r] for r in rows])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
