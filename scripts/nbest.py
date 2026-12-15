import argparse
import json
import os
import pickle
import time
import unicodedata

from franco import text as T
from franco.inference import Transliterator, assemble_records, layout_records
from franco.metrics import score
from franco.models import load_model
from franco.vocab import CharVocab, PieceVocab
from scripts.predict import make_postproc, read_rows


def load_input(path: str, id_col: str, text_col: str, testlike: bool = False
               ) -> tuple[list[str], list[str], list[str] | None]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        records = pq.read_table(path).to_pylist()
        if testlike:
            records = [r for r in records if T.is_testlike(r["franco"], r["egyptian"])]
        return ([str(r["id"]) for r in records], [r["franco"] for r in records],
                [r["egyptian"] for r in records])
    ids, texts, refs = read_rows(path, id_col, text_col)
    if testlike and refs is not None:
        keep = [i for i, (s, r) in enumerate(zip(texts, refs)) if T.is_testlike(s, r)]
        ids, texts, refs = [ids[i] for i in keep], [texts[i] for i in keep], [refs[i] for i in keep]
    return ids, texts, refs


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode a CSV or parquet with one system (a model or a same-vocabulary "
                                                 "ensemble) and keep every piece's n-best list for combine.py / rescore.py.")
    parser.add_argument("--input", required=True, help="CSV or parquet records file")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--vocab", default="final/vocab.json")
    parser.add_argument("--aux-checkpoint", nargs="+",
                        help="extra checkpoints with a different character vocab to step-ensemble")
    parser.add_argument("--aux-vocab", help="CharVocab JSON for --aux-checkpoint")
    parser.add_argument("--aux-weights", nargs="+", type=float)
    parser.add_argument("--aux-max-len", type=int, default=0)
    parser.add_argument("--pieces", help="pieces.model of word-piece checkpoints")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--mbr-temp", type=float, default=1.0)
    parser.add_argument("--mbr-length-norm", action="store_true")
    parser.add_argument("--prob-avg", action="store_true")
    parser.add_argument("--pack-lines", action="store_true")
    parser.add_argument("--arabic-digits", action="store_true")
    parser.add_argument("--arabic-punct", action="store_true")
    parser.add_argument("--keep-numeric-comma", action="store_true")
    parser.add_argument("--testlike", action="store_true")
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=240_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--text-col", default="Franco")
    parser.add_argument("--out", required=True, help=".pkl with the layout, n-best lists, lengths and the system's output")
    args = parser.parse_args()

    ids, texts, refs = load_input(args.input, args.id_col, args.text_col, testlike=args.testlike)
    ids, texts = ids[:args.limit], texts[:args.limit]
    refs = refs[:args.limit] if refs else None
    postproc = make_postproc(args.arabic_digits, args.arabic_punct, args.keep_numeric_comma)
    models = [load_model(p)[0] for p in args.checkpoints]
    aux_models = [load_model(p)[0] for p in args.aux_checkpoint or []]
    aux_vocab = CharVocab.load(args.aux_vocab) if args.aux_vocab else None
    transliterator = Transliterator(models, CharVocab.load(args.vocab), beam=args.beam, alpha=args.alpha, mbr=True,
                                    mbr_temp=args.mbr_temp, mbr_length_norm=args.mbr_length_norm,
                                    mbr_canonicalize=postproc, prob_avg=args.prob_avg, pack_lines=args.pack_lines,
                                    arabic_only=True, max_len=args.max_len, batch_tokens=args.batch_tokens,
                                    weights=args.weights, aux_models=aux_models, aux_vocab=aux_vocab,
                                    aux_weights=args.aux_weights, aux_max_len=args.aux_max_len,
                                    tgt_vocab=PieceVocab(args.pieces) if args.pieces else None, keep_nbest=True)
    layout, pieces = layout_records(texts, args.max_len, pack_lines=args.pack_lines)
    start = time.time()
    outputs = transliterator.pieces(pieces)
    seconds = time.time() - start
    hyps = [unicodedata.normalize("NFC", h) for h in assemble_records(layout, outputs)]
    scored_hyps = [postproc(h) for h in hyps] if postproc else hyps
    scored_refs = [postproc(r) for r in refs] if (postproc and refs is not None) else refs
    info = {"checkpoints": args.checkpoints, "weights": args.weights, "beam": args.beam,
            "pack_lines": args.pack_lines, "max_len": args.max_len, "rows": len(ids),
            "pieces": len(pieces), "seconds": round(seconds, 1)}
    if scored_refs is not None:
        info["scores"] = score(scored_hyps, scored_refs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump({"info": info, "ids": ids, "refs": refs, "layout": layout, "nbest": transliterator.nbest,
                     "lengths": transliterator.nbest_lengths, "hyps": hyps}, fh)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
