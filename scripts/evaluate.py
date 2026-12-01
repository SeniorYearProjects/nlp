import argparse
import json
import time

import pyarrow.parquet as pq

from franco import text as T
from franco.inference import Transliterator
from franco.metrics import score
from franco.models import load_model
from franco.vocab import CharVocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one checkpoint or an ensemble on full held-out records, the way the test set is scored.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble weight per checkpoint (default: equal)")
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--records", required=True, help="parquet with id, franco, egyptian columns")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--mbr", action="store_true", help="rerank the beam by expected edit distance")
    parser.add_argument("--arabic-only", action="store_true", help="never emit Latin letters")
    parser.add_argument("--testlike", action="store_true",
                        help="score only records shaped like the hidden test set: no Arabic in the input, no Latin "
                             "in the reference")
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
    records = pq.read_table(args.records).to_pylist()
    if args.testlike:
        records = [r for r in records if T.is_testlike(r["franco"], r["egyptian"])]
    records = records[: args.limit]
    start = time.time()
    transliterator = Transliterator(models, CharVocab.load(args.vocab), beam=args.beam, alpha=args.alpha,
                                    max_len=args.max_len, batch_tokens=args.batch_tokens, weights=args.weights,
                                    mbr=args.mbr, arabic_only=args.arabic_only)
    hypotheses = transliterator.records([r["franco"] for r in records])
    metrics = score(hypotheses, [r["egyptian"] for r in records])
    metrics.update(seconds=round(time.time() - start, 1), beam=args.beam, alpha=args.alpha, mbr=args.mbr,
                   arabic_only=args.arabic_only, testlike=args.testlike, steps=steps, checkpoints=args.checkpoint,
                   weights=args.weights)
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
