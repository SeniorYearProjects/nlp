import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from franco.corpus import EncodedCorpus, collate
from franco.models import load_model
from franco.precision import amp_dtype
from franco.vocab import PAD
from scripts.train import sorted_batches


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Score every training pair by the model's per-character loss and write a keep list without the noisiest pairs.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True, help="directory for scores.npy, keep.npy and summary.json")
    parser.add_argument("--drop", type=float, default=0.05, help="fraction of highest-loss pairs to drop")
    parser.add_argument("--max-tokens", type=int, default=120_000)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model, _ = load_model(args.checkpoint)
    model.eval()
    train = EncodedCorpus.load(os.path.join(args.cache, "train"))
    scores = np.full(len(train), np.nan, dtype=np.float32)
    start = time.time()
    for n, idx in enumerate(sorted_batches(train, args.max_tokens, len(train)), 1):
        src, dec_in, dec_out = (t.to("cuda", non_blocking=True) for t in collate(train, idx, pin=True))
        with torch.autocast("cuda", dtype=amp_dtype()):
            logits = model(src, dec_in)
        loss = F.cross_entropy(logits.float().transpose(1, 2), dec_out, ignore_index=PAD, reduction="none")
        mask = dec_out.ne(PAD)
        scores[idx] = (loss.sum(1) / mask.sum(1)).cpu().numpy()
        if n % 2000 == 0:
            print(f"{n} batches | {np.isfinite(scores).sum():,} scored | {time.time() - start:.0f}s", flush=True)

    threshold = float(np.quantile(scores, 1 - args.drop))
    keep = np.flatnonzero(scores <= threshold).astype(np.int64)
    np.save(os.path.join(args.out, "scores.npy"), scores)
    np.save(os.path.join(args.out, "keep.npy"), keep)
    summary = {
        "checkpoint": args.checkpoint, "pairs": len(scores), "kept": len(keep), "drop": args.drop,
        "threshold_nll": threshold, "median_nll": float(np.median(scores)), "seconds": round(time.time() - start),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
