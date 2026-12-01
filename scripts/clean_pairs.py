import argparse
import json
import os
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from franco import text as T


def segment_flags(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per segment, in file order: source has Arabic script, target has Latin letters, source length."""
    arabic_src, latin_tgt, src_len = [], [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=500_000, columns=["src", "tgt"]):
        src, tgt = batch.column("src"), batch.column("tgt")
        arabic_src.append(pc.match_substring_regex(src, f"[{T.ARABIC_SCRIPT}]").to_numpy(zero_copy_only=False))
        latin_tgt.append(pc.match_substring_regex(tgt, f"[{T.LATIN_LETTERS}]").to_numpy(zero_copy_only=False))
        src_len.append(pc.utf8_length(src).to_numpy())
    return np.concatenate(arabic_src), np.concatenate(latin_tgt), np.concatenate(src_len)


def drop_noisiest(candidates: np.ndarray, scores: np.ndarray, lengths: np.ndarray, drop: float,
                  buckets: int) -> np.ndarray:
    """Drops the `drop` fraction with the highest loss within each source-length bucket; one global threshold
    would mostly drop short segments, whose per-character loss is higher for lack of context."""
    edges = np.quantile(lengths[candidates], np.linspace(0, 1, buckets + 1)[1:-1])
    bucket = np.digitize(lengths[candidates], edges)
    kept = []
    for b in range(buckets):
        members = candidates[bucket == b]
        if len(members):
            kept.append(members[scores[members] <= np.nanquantile(scores[members], 1 - drop)])
    return np.sort(np.concatenate(kept))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep lists of segments shaped like the hidden test set (Latin-script input, Arabic-script "
                    "output), optionally also dropping the noisiest pairs by model loss.")
    parser.add_argument("--prepared", required=True, help="directory written by prepare_data.py")
    parser.add_argument("--scores", help="scores.npy from score_pairs.py, aligned with the training segments")
    parser.add_argument("--drop", type=float, default=0.05, help="fraction of highest-loss pairs to drop per length bucket")
    parser.add_argument("--buckets", type=int, default=10)
    parser.add_argument("--out", required=True, help="directory for keep.npy, dev_keep.npy and summary.json")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    summary = {}
    for split, name in (("train", "keep.npy"), ("dev", "dev_keep.npy")):
        arabic_src, latin_tgt, src_len = segment_flags(os.path.join(args.prepared, f"{split}_segments.parquet"))
        keep = np.flatnonzero(~(arabic_src | latin_tgt))
        stats = {"segments": len(src_len), "arabic_in_source": int(arabic_src.sum()),
                 "latin_in_target": int(latin_tgt.sum()), "script_clean": len(keep)}
        if split == "train" and args.scores:
            scores = np.load(args.scores)
            if len(scores) != len(src_len):
                raise ValueError(f"{len(scores)} scores for {len(src_len)} training segments")
            keep = drop_noisiest(keep, scores, src_len, args.drop, args.buckets)
        stats["kept"] = len(keep)
        np.save(os.path.join(args.out, name), keep.astype(np.int64))
        summary[split] = stats
        print(split, json.dumps(stats), f"({time.time() - start:.0f}s)", flush=True)

    summary.update(scores=args.scores, drop=args.drop if args.scores else 0.0, buckets=args.buckets)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
