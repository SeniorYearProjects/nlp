import argparse
import csv
import json
import os

import numpy as np

from franco import data as D
from franco import text as T
from franco.corpus import EncodedCorpus
from franco.vocab import CharVocab


def concat(parts: list[EncodedCorpus]) -> EncodedCorpus:
    arrays = []
    for side in ("src", "tgt"):
        arrays.append(np.concatenate([getattr(p, f"{side}_ids") for p in parts]))
        arrays.append(np.concatenate([[0], np.cumsum(np.concatenate([getattr(p, f"{side}_lens") for p in parts]))]))
    return EncodedCorpus(*arrays)


def pseudo_pairs(inputs: str, predictions: str, max_len: int) -> list[tuple[str, str]]:
    with open(predictions, newline="", encoding="utf-8-sig") as fh:
        preds = {row["ID"]: row["Egyptian"] for row in csv.DictReader(fh)}
    pairs = []
    with open(inputs, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            record = D.Record(0, row["Franco"], preds[row["ID"]])
            for src, tgt in D.align_lines(record)[0]:
                for s, t in D.segment_pair(T.nfc(src), tgt, max_len, pack_lines=True):
                    s, t = s.strip(), t.strip()
                    if not D.reject_reason(s, t, max_len):
                        pairs.append((s, t))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a training cache that mixes real training pairs with "
                                                 "pseudo-labelled pairs (unlabelled inputs + a system's predictions).")
    parser.add_argument("--cache", required=True, help="encode_data.py output whose vocab, dev and test are reused")
    parser.add_argument("--keep", help="training segment indices to sample the real pairs from")
    parser.add_argument("--real", type=int, default=50_000, help="number of real training pairs to sample")
    parser.add_argument("--pseudo", nargs=2, action="append", metavar=("INPUTS_CSV", "PREDICTIONS_CSV"), required=True,
                        help="ID,Franco inputs and the ID,Egyptian predictions for them (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, help="copies of the pseudo-labelled pairs")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    vocab = CharVocab.load(os.path.join(args.cache, "vocab.json"))
    pairs = [p for inputs, preds in args.pseudo for p in pseudo_pairs(inputs, preds, args.max_len)]
    src_ids, src_lens = vocab.encode_many([s for s, _ in pairs])
    tgt_ids, tgt_lens = vocab.encode_many([t for _, t in pairs])
    pseudo = EncodedCorpus(src_ids, np.concatenate([[0], np.cumsum(src_lens)]),
                           tgt_ids, np.concatenate([[0], np.cumsum(tgt_lens)]))

    train = EncodedCorpus.load(os.path.join(args.cache, "train"), mmap=True)
    pool = np.load(args.keep) if args.keep else np.arange(len(train))
    real = train.take(np.sort(np.random.default_rng(args.seed).choice(pool, args.real, replace=False)))

    os.makedirs(args.out, exist_ok=True)
    concat([real] + [pseudo] * args.repeat).save(os.path.join(args.out, "train"))
    for name in ("vocab.json", "dev", "test"):
        link = os.path.join(args.out, name)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(args.cache, name)), link)
    summary = {"real": len(real), "pseudo": len(pseudo), "repeat": args.repeat,
               "pseudo_src_chars": int(src_lens.sum()), "real_src_chars": int(real.src_lens.sum())}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
