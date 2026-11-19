import argparse
import json
import os
import time
from collections.abc import Iterator

import pyarrow.parquet as pq

from franco import data as D
from franco.baselines import LexiconTransliterator, RuleTransliterator
from franco.metrics import score


def iter_pairs(path: str, limit: int) -> Iterator[tuple[str, str]]:
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=["src", "tgt"]):
        for src, tgt in zip(batch.column("src").to_pylist(), batch.column("tgt").to_pylist()):
            yield src, tgt
            seen += 1
            if seen >= limit:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="Score identity, rule-based and lexicon baselines on held-out records.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--lexicon-pairs", type=int, default=2_000_000)
    parser.add_argument("--show", type=int, default=3, help="example lines to print per system")
    parser.add_argument("--out")
    args = parser.parse_args()

    records = pq.read_table(os.path.join(args.data, f"{args.split}_records.parquet")).to_pylist()
    references = [r["egyptian"] for r in records]

    start = time.time()
    lexicon = LexiconTransliterator.train(iter_pairs(os.path.join(args.data, "train_segments.parquet"), args.lexicon_pairs))
    print(f"lexicon: {len(lexicon.lexicon):,} entries learned in {time.time() - start:.0f}s", flush=True)

    systems = {"identity": lambda line: line, "rules": RuleTransliterator().line, "lexicon+rules": lexicon.line}
    sample_src = [line for line in records[0]["franco"].split("\n") if line.strip()][: args.show]
    sample_ref = [line for line in records[0]["egyptian"].split("\n") if line.strip()][: args.show]
    results = {}
    for name, line_fn in systems.items():
        hypotheses = [D.map_lines(r["franco"], line_fn) for r in records]
        results[name] = score(hypotheses, references)
        print(f"\n== {name}: " + json.dumps({k: round(v, 4) for k, v in results[name].items()}), flush=True)
        for src, ref in zip(sample_src, sample_ref):
            print(f"  src: {src[:110]}\n  hyp: {line_fn(src)[:110]}\n  ref: {ref[:110]}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
