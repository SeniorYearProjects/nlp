import argparse
import json
import os
import time

import re
from multiprocessing import Pool

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from franco import text as T
from franco.baselines import RuleTransliterator

_RULES = RuleTransliterator()
_DIACRITICS = re.compile("[\u064B-\u0652\u0640]")
_VOWELS = re.compile("[اوي]")
_NON_LETTER = re.compile("[^\u0621-\u064A]")
_FOLD = str.maketrans("أإآىةؤئ", "ااايهوي")


def skeleton(text: str) -> str:
    """Consonant skeleton of Arabic text: drops diacritics, long vowels and hamza/ta-marbuta spelling variants, so
    two spellings of the same word compare equal and a different word (a translation) does not."""
    return _NON_LETTER.sub("", _VOWELS.sub("", _DIACRITICS.sub("", text).translate(_FOLD)))


def skeleton_distance(pair: tuple[str, str]) -> float:
    """Edit distance between the skeletons of the rule-based transliteration of the source and of the target,
    relative to the target's. Faithful transliterations score low (90% under 0.3); MSA rewrites and translations
    such as `lazem te5od` -> `يجب عليك الحصول` score high."""
    ref = skeleton(pair[1])
    if not ref:
        return 0.0
    return Levenshtein.distance(skeleton(_RULES.line(pair[0])), ref) / len(ref)


def skeleton_distances(path: str, indices: np.ndarray, workers: int) -> np.ndarray:
    table = pq.read_table(path, columns=["src", "tgt"]).take(indices)
    pairs = zip(table.column("src").to_pylist(), table.column("tgt").to_pylist())
    with Pool(workers) as pool:
        return np.fromiter(pool.imap(skeleton_distance, pairs, chunksize=20_000), dtype=np.float32, count=len(indices))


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
    parser.add_argument("--skeleton-max", type=float,
                        help="drop training pairs whose skeleton distance (rewrite/translation score) is at least this")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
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
        if split == "train" and args.skeleton_max is not None:
            distance = skeleton_distances(os.path.join(args.prepared, "train_segments.parquet"), keep, args.workers)
            stats["skeleton_dropped"] = int((distance >= args.skeleton_max).sum())
            keep = keep[distance < args.skeleton_max]
        stats["kept"] = len(keep)
        np.save(os.path.join(args.out, name), keep.astype(np.int64))
        summary[split] = stats
        print(split, json.dumps(stats), f"({time.time() - start:.0f}s)", flush=True)

    summary.update(scores=args.scores, drop=args.drop if args.scores else 0.0, buckets=args.buckets,
                   skeleton_max=args.skeleton_max)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
