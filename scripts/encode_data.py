import argparse
import itertools
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq

from franco.corpus import EncodedCorpus
from franco.vocab import UNK, CharVocab


def sample_texts(path: str, rows: int):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=["src", "tgt"]):
        for side in ("src", "tgt"):
            yield from batch.column(side).to_pylist()
        rows -= batch.num_rows
        if rows <= 0:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the character vocabulary and encode prepared segments to id arrays.")
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vocab-rows", type=int, default=3_000_000)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--vocab", help="reuse this vocab.json (e.g. the trained models') instead of building one")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    if args.vocab:
        vocab = CharVocab.load(args.vocab)
    else:
        vocab = CharVocab.build(sample_texts(os.path.join(args.prepared, "train_segments.parquet"), args.vocab_rows),
                                args.min_count)
    vocab.save(os.path.join(args.out, "vocab.json"))
    print(f"vocab: {len(vocab)} symbols ({time.time() - start:.0f}s)", flush=True)

    summary = {"vocab_size": len(vocab)}
    for split in ("train", "dev", "test"):
        corpus = EncodedCorpus.from_parquet(os.path.join(args.prepared, f"{split}_segments.parquet"), vocab)
        corpus.save(os.path.join(args.out, split))
        unk = {side: float(np.mean(getattr(corpus, f"{side}_ids") == UNK)) for side in ("src", "tgt")}
        summary[split] = {"segments": len(corpus), "src_chars": int(len(corpus.src_ids)), "tgt_chars": int(len(corpus.tgt_ids)), "unk_rate": unk}
        print(split, json.dumps(summary[split]), f"({time.time() - start:.0f}s)", flush=True)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
