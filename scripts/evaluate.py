import argparse
import json
import time

import pyarrow.parquet as pq

from franco import text as T
from franco.inference import Transliterator, load_vocabs
from franco.metrics import score
from franco.models import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one checkpoint or an ensemble on full held-out records, the way the test set is scored.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble weight per checkpoint (default: equal)")
    parser.add_argument("--vocab", nargs="+", required=True,
                        help="one shared vocab.json or one per --checkpoint (first vocab is the primary output vocab)")
    parser.add_argument("--records", required=True, help="parquet with id, franco, egyptian columns")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--mbr", action="store_true", help="rerank the beam by expected edit distance")
    parser.add_argument("--mbr-temp", type=float, default=1.0, help="temperature for MBR posterior weighting")
    parser.add_argument("--diversity-groups", type=int, default=1, help="number of diverse beam groups (must divide --beam)")
    parser.add_argument("--diversity-penalty", type=float, default=0.0, help="Hamming diversity penalty across beam groups")
    parser.add_argument("--chunk-mbr", action="store_true", help="decode long lines under shifted chunk boundaries and pick MBR consensus")
    parser.add_argument("--chunk-views", type=int, default=3, help="number of boundary views when --chunk-mbr is set")
    parser.add_argument("--prob-avg", action="store_true", help="average ensemble probabilities instead of log-probabilities")
    parser.add_argument("--pack-lines", action="store_true", help="pack consecutive sentences within a line up to --max-len")
    parser.add_argument("--arabic-only", action="store_true", help="never emit Latin letters")
    parser.add_argument("--testlike", action="store_true",
                        help="score only records shaped like the hidden test set: no Arabic in the input, no Latin "
                             "in the reference")
    parser.add_argument("--rerank", nargs="+", help="right-to-left checkpoints that rescore the beam (needs --mbr)")
    parser.add_argument("--rerank-vocab", nargs="+", help="optional vocab(s) for --rerank checkpoints (default: primary vocab)")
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
    primary_vocab, model_vocabs = load_vocabs(args.vocab, len(models))
    rerankers = [load_model(path)[0] for path in args.rerank or []]
    rerank_vocabs = load_vocabs(args.rerank_vocab, len(rerankers))[1] if (rerankers and args.rerank_vocab) else None
    records = pq.read_table(args.records).to_pylist()
    if args.testlike:
        records = [r for r in records if T.is_testlike(r["franco"], r["egyptian"])]
    records = records[: args.limit]
    start = time.time()
    transliterator = Transliterator(models, primary_vocab, beam=args.beam, alpha=args.alpha,
                                    max_len=args.max_len, batch_tokens=args.batch_tokens, weights=args.weights,
                                    mbr=args.mbr, mbr_temp=args.mbr_temp, prob_avg=args.prob_avg,
                                    pack_lines=args.pack_lines, arabic_only=args.arabic_only, rerankers=rerankers,
                                    rerank_weight=args.rerank_weight, rerank_sweep=args.rerank_sweep,
                                    model_vocabs=model_vocabs, rerank_vocabs=rerank_vocabs,
                                    diversity_groups=args.diversity_groups, diversity_penalty=args.diversity_penalty,
                                    chunk_mbr=args.chunk_mbr, chunk_views=args.chunk_views)
    hypotheses = transliterator.records([r["franco"] for r in records])
    metrics = score(hypotheses, [r["egyptian"] for r in records])
    metrics.update(seconds=round(time.time() - start, 1), beam=args.beam, alpha=args.alpha, mbr=args.mbr,
                   mbr_temp=args.mbr_temp, prob_avg=args.prob_avg, pack_lines=args.pack_lines, max_len=args.max_len,
                   diversity_groups=args.diversity_groups, diversity_penalty=args.diversity_penalty,
                   chunk_mbr=args.chunk_mbr, chunk_views=args.chunk_views if args.chunk_mbr else 1,
                   arabic_only=args.arabic_only, testlike=args.testlike, steps=steps, checkpoints=args.checkpoint,
                   vocabs=args.vocab, weights=args.weights, rerank=args.rerank,
                   rerank_weight=args.rerank_weight if args.rerank else None)
    references = [r["egyptian"] for r in records]
    if transliterator.sweep_outputs:
        metrics["sweep"] = {str(w): score(outs, references) for w, outs in transliterator.sweep_outputs.items()}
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
