import argparse
import itertools
import json
import pickle
import unicodedata
from multiprocessing import Pool

from franco.inference import assemble_records, pooled_choice
from franco.metrics import score
from scripts.predict import write_rows

_NBESTS: list = []


def _choose(args: tuple[int, tuple[float, ...]]) -> str:
    i, weights = args
    return pooled_choice([nbest[i] for nbest in _NBESTS], list(weights))


def combine(weights: tuple[float, ...], pieces: int, pool: Pool) -> list[str]:
    return pool.map(_choose, ((i, weights) for i in range(pieces)), chunksize=256)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool several systems' n-best lists (from nbest.py, same input) and "
                                                 "pick each piece by MBR over the pool.")
    parser.add_argument("--nbest", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, help="one per system (default equal)")
    parser.add_argument("--sweep", nargs="+", type=float,
                        help="instead of --weights, score every combination of these per-system weights")
    parser.add_argument("--out", help="submission CSV for --weights")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    global _NBESTS
    dumps = [pickle.load(open(p, "rb")) for p in args.nbest]
    if any(d["ids"] != dumps[0]["ids"] or len(d["nbest"]) != len(dumps[0]["nbest"]) for d in dumps):
        parser.error("the n-best files come from different inputs")
    _NBESTS = [d["nbest"] for d in dumps]
    layout, refs, ids, pieces = dumps[0]["layout"], dumps[0]["refs"], dumps[0]["ids"], len(_NBESTS[0])
    for path, d in zip(args.nbest, dumps):
        print(path, json.dumps(d["info"].get("scores", {})), flush=True)

    grid = ([tuple(args.weights or [1.0] * len(dumps))] if not args.sweep
            else [w for w in itertools.product(args.sweep, repeat=len(dumps)) if any(w)])
    with Pool(args.workers) as pool:
        for weights in grid:
            hyps = [unicodedata.normalize("NFC", h) for h in assemble_records(layout, combine(weights, pieces, pool))]
            if refs is not None:
                print(json.dumps({"weights": weights, **score(hyps, refs)}), flush=True)
            if args.out and not args.sweep:
                write_rows(args.out, ["ID", "Egyptian"], zip(ids, hyps))


if __name__ == "__main__":
    main()
