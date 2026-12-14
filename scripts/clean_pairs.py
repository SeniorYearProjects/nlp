import argparse
import functools
import json
import os
import re
import time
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
_FOLD_V1 = str.maketrans("أإآىةؤئ", "ااايهوي")
# Egyptian Arabizi consonant equivalences: fold emphatic/interdental/uvular/guttural pairs that share Latin spellings.
_FOLD_V2 = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ء": "ا",
    "ة": "ه", "ح": "ه", "خ": "ه",
    "ط": "ت", "ث": "س", "ص": "س",
    "ض": "د", "ذ": "ز", "ظ": "ز",
    "ق": "ك", "غ": "ج",
})


def skeleton(text: str, v2: bool = False) -> str:
    """Consonant skeleton of Arabic text: drops diacritics, long vowels and hamza/ta-marbuta spelling variants
    (plus Egyptian Arabizi consonant equivalences with v2=True), so two spellings of the same word compare equal
    and a different word (a translation or MSA rewrite) does not."""
    fold = _FOLD_V2 if v2 else _FOLD_V1
    return _NON_LETTER.sub("", _VOWELS.sub("", _DIACRITICS.sub("", text).translate(fold)))


def skeleton_distance(pair: tuple[str, str], v2: bool = False, min_len: int = 0) -> float:
    """Edit distance between the skeletons of the rule-based transliteration of the source and of the target,
    relative to the target's. Faithful transliterations score low; MSA rewrites and translations score high.
    Pairs whose target skeleton is shorter than min_len return 0.0 (kept)."""
    ref = skeleton(pair[1], v2=v2)
    if not ref or len(ref) < min_len:
        return 0.0
    return Levenshtein.distance(skeleton(_RULES.line(pair[0]), v2=v2), ref) / len(ref)


def skeleton_distances(path: str, indices: np.ndarray, workers: int, v2: bool = False, min_len: int = 0) -> np.ndarray:
    table = pq.read_table(path, columns=["src", "tgt"]).take(indices)
    pairs = zip(table.column("src").to_pylist(), table.column("tgt").to_pylist())
    fn = functools.partial(skeleton_distance, v2=v2, min_len=min_len)
    with Pool(workers) as pool:
        return np.fromiter(pool.imap(fn, pairs, chunksize=20_000), dtype=np.float32, count=len(indices))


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
    valid = candidates[np.isfinite(scores[candidates])]
    edges = np.quantile(lengths[valid], np.linspace(0, 1, buckets + 1)[1:-1])
    bucket = np.digitize(lengths[valid], edges)
    kept = []
    for b in range(buckets):
        members = valid[bucket == b]
        if len(members):
            kept.append(members[scores[members] <= np.nanquantile(scores[members], 1 - drop)])
    return np.sort(np.concatenate(kept)) if kept else valid[:0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep lists of segments shaped like the hidden test set (Latin-script input, Arabic-script "
                    "output), optionally also dropping MSA rewrites/translations and the noisiest pairs by model loss.")
    parser.add_argument("--prepared", required=True, help="directory written by prepare_data.py")
    parser.add_argument("--scores", help="scores.npy from score_pairs.py, aligned with the training segments")
    parser.add_argument("--drop", type=float, default=0.05, help="fraction of highest-loss pairs to drop per length bucket")
    parser.add_argument("--buckets", type=int, default=10)
    parser.add_argument("--skeleton-max", type=float,
                        help="drop training pairs whose skeleton distance (rewrite/translation score) is at least this")
    parser.add_argument("--skeleton-v2", action="store_true",
                        help="use expanded Egyptian Arabizi consonant equivalences for the skeleton filter")
    parser.add_argument("--min-skeleton-len", type=int, default=0,
                        help="skip the skeleton filter on pairs whose target skeleton is shorter than this")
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
        if split == "train" and args.skeleton_max is not None:
            distance = skeleton_distances(os.path.join(args.prepared, "train_segments.parquet"), keep, args.workers,
                                          v2=args.skeleton_v2, min_len=args.min_skeleton_len)
            stats["skeleton_dropped"] = int((distance >= args.skeleton_max).sum())
            keep = keep[distance < args.skeleton_max]
        if split == "train" and args.scores:
            scores = np.load(args.scores)
            if len(scores) != len(src_len):
                raise ValueError(f"{len(scores)} scores for {len(src_len)} training segments")
            before = len(keep)
            keep = drop_noisiest(keep, scores, src_len, args.drop, args.buckets)
            stats["loss_dropped"] = before - len(keep)
        stats["kept"] = len(keep)
        np.save(os.path.join(args.out, name), keep.astype(np.int64))
        summary[split] = stats
        print(split, json.dumps(stats), f"({time.time() - start:.0f}s)", flush=True)

    summary.update(scores=args.scores, drop=args.drop if args.scores else 0.0, buckets=args.buckets,
                   skeleton_max=args.skeleton_max, skeleton_v2=args.skeleton_v2,
                   min_skeleton_len=args.min_skeleton_len)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
