import argparse
import json
import os
import shutil
import time

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

from franco.corpus import EncodedCorpus
from franco.vocab import UNK, PieceVocab


def targets(path: str, limit: int | None = None):
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=["tgt"]):
        texts = batch.column("tgt").to_pylist()
        if limit is not None:
            texts = texts[:limit - seen]
        seen += len(texts)
        yield texts
        if limit is not None and seen >= limit:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a SentencePiece model on the Arabic targets and re-encode a "
                                                 "character cache's targets as pieces (sources stay characters).")
    parser.add_argument("--cache", required=True, help="character cache written by encode_data.py")
    parser.add_argument("--prepared", required=True, help="directory written by prepare_data.py (same segments)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--sample-rows", type=int, default=3_000_000)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    model = os.path.join(args.out, "pieces.model")
    if not os.path.exists(model):
        sample = (t for texts in targets(os.path.join(args.prepared, "train_segments.parquet"), args.sample_rows)
                  for t in texts)
        spm.SentencePieceTrainer.train(
            sentence_iterator=sample, model_prefix=model[:-len(".model")], vocab_size=args.vocab_size,
            model_type="unigram", character_coverage=0.9999, byte_fallback=True,
            pad_id=0, bos_id=1, eos_id=2, unk_id=3, normalization_rule_name="identity",
            remove_extra_whitespaces=False, max_sentence_length=16384, num_threads=os.cpu_count(),
            input_sentence_size=args.sample_rows, shuffle_input_sentence=True)
    pieces = PieceVocab(model)
    shutil.copy(os.path.join(args.cache, "vocab.json"), args.out)
    print(f"pieces: {len(pieces)} ({time.time() - start:.0f}s)", flush=True)

    summary = {"pieces": len(pieces)}
    for split in ("train", "dev", "test"):
        chars = EncodedCorpus.load(os.path.join(args.cache, split))
        ids, lengths = [], []
        for texts in targets(os.path.join(args.prepared, f"{split}_segments.parquet")):
            i, n = pieces.encode_many(texts)
            ids.append(i)
            lengths.append(n)
        lengths = np.concatenate(lengths)
        if len(lengths) != len(chars):
            raise ValueError(f"{split}: {len(lengths)} targets but {len(chars)} cached segments")
        corpus = EncodedCorpus(chars.src_ids, chars.src_offsets, np.concatenate(ids),
                               np.concatenate([[0], np.cumsum(lengths)]))
        corpus.save(os.path.join(args.out, split))
        summary[split] = {"segments": len(corpus), "tgt_pieces": int(len(corpus.tgt_ids)),
                          "tgt_chars": int(len(chars.tgt_ids)), "unk_rate": float(np.mean(corpus.tgt_ids == UNK))}
        print(split, json.dumps(summary[split]), f"({time.time() - start:.0f}s)", flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
