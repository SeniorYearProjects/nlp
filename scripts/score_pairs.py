import argparse
import gc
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
def score_corpus(checkpoint: str, train: EncodedCorpus, indices: np.ndarray, max_tokens: int,
                 device: str = "cuda") -> np.ndarray:
    model, _ = load_model(checkpoint, device=device)
    model.eval()
    scores = np.full(len(train), np.nan, dtype=np.float32)
    start = time.time()
    use_cuda = device.startswith("cuda")
    for n, idx in enumerate(sorted_batches(train, max_tokens, indices=indices), 1):
        src, dec_in, dec_out = (t.to(device, non_blocking=use_cuda) for t in collate(train, idx, pin=use_cuda))
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=use_cuda):
            logits = model(src, dec_in)
        loss = F.cross_entropy(logits.float().transpose(1, 2), dec_out, ignore_index=PAD, reduction="none")
        mask = dec_out.ne(PAD)
        scores[idx] = (loss.sum(1) / mask.sum(1)).cpu().numpy()
        if n % 2000 == 0:
            print(f"  {os.path.basename(checkpoint)} | {n} batches | {np.isfinite(scores).sum():,} scored | {time.time() - start:.0f}s", flush=True)
    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return scores


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Score every training pair (or a --keep subset) by one or more models' "
                                                 "average per-character NLL and write a keep list without the noisiest pairs.")
    parser.add_argument("--checkpoint", nargs="+", required=True,
                        help="one or more checkpoints; multiple checkpoints average per-character NLL")
    parser.add_argument("--weights", type=float, nargs="+", help="optional weights per checkpoint (default: equal)")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--keep", help="optional .npy of training segment indices to score (unscored rows remain NaN)")
    parser.add_argument("--out", required=True, help="directory for scores.npy, keep.npy and summary.json")
    parser.add_argument("--drop", type=float, default=0.05, help="fraction of highest-loss pairs to drop")
    parser.add_argument("--max-tokens", type=int, default=120_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    weights = args.weights or [1.0] * len(args.checkpoint)
    if len(weights) != len(args.checkpoint):
        parser.error(f"got {len(weights)} weights for {len(args.checkpoint)} checkpoints")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    os.makedirs(args.out, exist_ok=True)
    train = EncodedCorpus.load(os.path.join(args.cache, "train"))
    indices = np.load(args.keep).astype(np.int64) if args.keep else np.arange(len(train), dtype=np.int64)
    start = time.time()
    accum = np.zeros(len(indices), dtype=np.float64)
    per_model_medians = {}
    for ckpt, w in zip(args.checkpoint, weights):
        m_scores = score_corpus(ckpt, train, indices, args.max_tokens, device=args.device)
        vals = m_scores[indices]
        per_model_medians[ckpt] = float(np.nanmedian(vals))
        accum += w * vals.astype(np.float64)

    scores = np.full(len(train), np.nan, dtype=np.float32)
    scores[indices] = accum.astype(np.float32)
    scored_vals = scores[indices]
    threshold = float(np.nanquantile(scored_vals, 1 - args.drop))
    keep = indices[scored_vals <= threshold].astype(np.int64)
    np.save(os.path.join(args.out, "scores.npy"), scores)
    np.save(os.path.join(args.out, "keep.npy"), keep)
    summary = {
        "checkpoint": args.checkpoint[0] if len(args.checkpoint) == 1 else args.checkpoint,
        "checkpoints": args.checkpoint,
        "weights": weights,
        "per_model_median_nll": per_model_medians,
        "pairs": int(len(indices)), "kept": int(len(keep)), "drop": args.drop,
        "threshold_nll": threshold, "median_nll": float(np.nanmedian(scored_vals)), "seconds": round(time.time() - start),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
