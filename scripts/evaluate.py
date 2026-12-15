import argparse
import json
import time

import pyarrow.parquet as pq

from franco import text as T
from franco.inference import Transliterator
from franco.metrics import score
from franco.models import load_model
from franco.vocab import CharVocab
from scripts.predict import make_postproc


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one checkpoint or an ensemble on full held-out records, the way the test set is scored.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble weight per checkpoint (default: equal)")
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--aux-checkpoint", nargs="+",
                        help="extra checkpoints with a different character vocab (e.g. Stage 2 Transformers) to step-ensemble")
    parser.add_argument("--aux-vocab", help="CharVocab JSON for --aux-checkpoint (e.g. final/vocab.json)")
    parser.add_argument("--aux-weights", type=float, nargs="+", help="ensemble weight per --aux-checkpoint")
    parser.add_argument("--aux-max-len", type=int, default=0,
                        help="if > 0, apply --aux-checkpoint only on pieces up to this length (e.g. 400)")
    parser.add_argument("--records", required=True, help="parquet with id, franco, egyptian columns")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--mbr", action="store_true", help="rerank the beam by expected edit distance")
    parser.add_argument("--mbr-temp", type=float, default=1.0, help="temperature for MBR posterior weighting")
    parser.add_argument("--mbr-length-norm", action="store_true",
                        help="apply --alpha GNMT length normalization to beam scores before MBR weighting")
    parser.add_argument("--prob-avg", action="store_true", help="average ensemble probabilities instead of log-probabilities")
    parser.add_argument("--pack-lines", action="store_true", help="pack consecutive sentences within a line up to --max-len")
    parser.add_argument("--arabic-only", action="store_true", help="never emit Latin letters")
    parser.add_argument("--arabic-digits", action="store_true",
                        help="convert digits to Arabic-Indic (٠-٩) before MBR and scoring (refs converted too)")
    parser.add_argument("--arabic-punct", action="store_true",
                        help="convert , ? ; %% to ، ؟ ؛ ٪ before MBR and scoring (refs converted too)")
    parser.add_argument("--keep-numeric-comma", action="store_true",
                        help="with --arabic-punct, keep ASCII ',' between digits")
    parser.add_argument("--hybrid-beam", action="store_true",
                        help="decode fast greedy first and re-decode only flagged / uncertain pieces with --beam")
    parser.add_argument("--hybrid-frac", type=float, default=0.15,
                        help="fraction of pieces to re-decode with beam search under --hybrid-beam")
    parser.add_argument("--testlike", action="store_true",
                        help="score only records shaped like the hidden test set: no Arabic in the input, no Latin "
                             "in the reference")
    parser.add_argument("--rerank", nargs="+", help="right-to-left checkpoints that rescore the beam (needs --mbr)")
    parser.add_argument("--rerank-weight", type=float, default=0.5)
    parser.add_argument("--rerank-sweep", type=float, nargs="+",
                        help="also score these rerank weights from the same decoding pass (into --out's sweep key)")
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=60_000)
    parser.add_argument("--out", help="write metrics JSON here")
    parser.add_argument("--hyps", help="write id/hypothesis JSONL here")
    args = parser.parse_args()

    models, steps = [], []
    for path in args.checkpoint:
        model, checkpoint = load_model(path)
        models.append(model)
        steps.append(checkpoint.get("step"))
    aux_models = [load_model(path)[0] for path in args.aux_checkpoint or []]
    aux_vocab = CharVocab.load(args.aux_vocab) if args.aux_vocab else None
    rerankers = [load_model(path)[0] for path in args.rerank or []]
    records = pq.read_table(args.records).to_pylist()
    if args.testlike:
        records = [r for r in records if T.is_testlike(r["franco"], r["egyptian"])]
    records = records[: args.limit]
    postproc = make_postproc(args.arabic_digits, args.arabic_punct, args.keep_numeric_comma)
    start = time.time()
    transliterator = Transliterator(models, CharVocab.load(args.vocab), beam=args.beam, alpha=args.alpha,
                                    max_len=args.max_len, batch_tokens=args.batch_tokens, weights=args.weights,
                                    mbr=args.mbr, mbr_temp=args.mbr_temp, mbr_length_norm=args.mbr_length_norm,
                                    mbr_canonicalize=postproc, prob_avg=args.prob_avg, pack_lines=args.pack_lines,
                                    arabic_only=args.arabic_only, hybrid_beam=args.hybrid_beam,
                                    hybrid_frac=args.hybrid_frac, aux_models=aux_models, aux_vocab=aux_vocab,
                                    aux_weights=args.aux_weights, aux_max_len=args.aux_max_len,
                                    rerankers=rerankers, rerank_weight=args.rerank_weight,
                                    rerank_sweep=args.rerank_sweep)
    hypotheses = transliterator.records([r["franco"] for r in records])
    references = [r["egyptian"] for r in records]
    if postproc is not None:
        hypotheses = [postproc(h) for h in hypotheses]
        references = [postproc(r) for r in references]
    metrics = score(hypotheses, references)
    metrics.update(seconds=round(time.time() - start, 1), beam=args.beam, alpha=args.alpha, mbr=args.mbr,
                   mbr_temp=args.mbr_temp, mbr_length_norm=args.mbr_length_norm, prob_avg=args.prob_avg,
                   pack_lines=args.pack_lines, max_len=args.max_len, arabic_only=args.arabic_only,
                   arabic_digits=args.arabic_digits, arabic_punct=args.arabic_punct,
                   keep_numeric_comma=args.keep_numeric_comma, hybrid_beam=args.hybrid_beam,
                   hybrid_frac=args.hybrid_frac if args.hybrid_beam else None,
                   hybrid_redecoded=transliterator.hybrid_redecoded if args.hybrid_beam else None,
                   testlike=args.testlike, steps=steps, checkpoints=args.checkpoint,
                   weights=args.weights, aux_checkpoints=args.aux_checkpoint, aux_weights=args.aux_weights,
                   aux_max_len=args.aux_max_len if args.aux_checkpoint else None,
                   rerank=args.rerank, rerank_weight=args.rerank_weight if args.rerank else None)
    if transliterator.sweep_outputs:
        metrics["sweep"] = {
            str(w): score([postproc(o) for o in outs] if postproc else outs, references)
            for w, outs in transliterator.sweep_outputs.items()
        }
    print(json.dumps(metrics, indent=2), flush=True)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(metrics, fh, indent=2)
    if args.hyps:
        with open(args.hyps, "w", encoding="utf-8") as fh:
            for record, hypothesis in zip(records, hypotheses):
                fh.write(json.dumps({"id": record["id"], "hyp": hypothesis}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
