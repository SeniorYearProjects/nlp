import argparse
import json
import os
import pickle
import time
import unicodedata

from franco.inference import Transliterator, assemble_records, layout_records, load_vocabs
from franco.metrics import score
from franco.models import load_model
from franco.vocab import PieceVocab
from scripts.predict import read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode a CSV with one system (a model or an ensemble) and keep "
                                                 "every piece's n-best list for combine.py.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--vocab", nargs="+", default=["final/vocab.json"])
    parser.add_argument("--pieces", help="pieces.model of word-piece checkpoints")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--mbr-temp", type=float, default=1.0)
    parser.add_argument("--prob-avg", action="store_true")
    parser.add_argument("--pack-lines", action="store_true")
    parser.add_argument("--diversity-groups", type=int, default=1)
    parser.add_argument("--diversity-penalty", type=float, default=0.0)
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=240_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--text-col", default="Franco")
    parser.add_argument("--out", required=True, help=".pkl with the layout, n-best lists and the system's own output")
    args = parser.parse_args()

    ids, texts, refs = read_rows(args.input, args.id_col, args.text_col)
    ids, texts = ids[:args.limit], texts[:args.limit]
    refs = refs[:args.limit] if refs else None
    models = [load_model(p)[0] for p in args.checkpoints]
    primary_vocab, model_vocabs = load_vocabs(args.vocab, len(models))
    transliterator = Transliterator(models, primary_vocab, beam=args.beam, alpha=args.alpha, mbr=True,
                                    mbr_temp=args.mbr_temp, prob_avg=args.prob_avg, pack_lines=args.pack_lines,
                                    arabic_only=True, max_len=args.max_len, batch_tokens=args.batch_tokens,
                                    weights=args.weights, tgt_vocab=PieceVocab(args.pieces) if args.pieces else None,
                                    keep_nbest=True, model_vocabs=model_vocabs,
                                    diversity_groups=args.diversity_groups, diversity_penalty=args.diversity_penalty)
    layout, pieces = layout_records(texts, args.max_len, pack_lines=args.pack_lines)
    start = time.time()
    outputs = transliterator.pieces(pieces)
    seconds = time.time() - start
    hyps = [unicodedata.normalize("NFC", h) for h in assemble_records(layout, outputs)]
    info = {"checkpoints": args.checkpoints, "weights": args.weights, "beam": args.beam, "rows": len(ids),
            "pieces": len(pieces), "seconds": round(seconds, 1)}
    if refs is not None:
        info["scores"] = score(hyps, refs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump({"info": info, "ids": ids, "refs": refs, "layout": layout, "nbest": transliterator.nbest,
                     "hyps": hyps}, fh)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
