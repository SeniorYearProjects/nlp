import argparse
import itertools
import json
import math
import pickle
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from franco.inference import assemble_records, layout_records, mbr_weighted
from franco.metrics import score
from franco.models import load_model
from franco.precision import amp_dtype
from franco.vocab import BOS, EOS, PAD, CharVocab, PieceVocab
from scripts.predict import read_rows, write_rows


@torch.no_grad()
def sequence_logprobs(models, weights, src_ids, tgt_ids, max_tokens: int) -> np.ndarray:
    """Weighted sum over models of each (source, target) pair's log-probability, EOS included."""
    mix = np.array(weights or [1.0] * len(models), dtype=np.float64)
    mix = mix / mix.sum()
    out = np.zeros(len(src_ids))
    lengths = np.array([max(len(s), len(t)) + 1 for s, t in zip(src_ids, tgt_ids)])
    order = np.argsort(lengths, kind="stable")
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end - start + 1) * lengths[order[end]] <= max_tokens:
            end += 1
        idx = order[start:end]
        start = end
        srcs, tgts = [src_ids[i] for i in idx], [tgt_ids[i] for i in idx]
        src = torch.full((len(idx), max(map(len, srcs)) + 1), PAD, dtype=torch.long)
        dec_in = torch.full((len(idx), max(map(len, tgts)) + 1), PAD, dtype=torch.long)
        dec_out = torch.full_like(dec_in, PAD)
        for row, (s, t) in enumerate(zip(srcs, tgts)):
            src[row, :len(s)], src[row, len(s)] = torch.as_tensor(s, dtype=torch.long), EOS
            dec_in[row, 0], dec_in[row, 1:len(t) + 1] = BOS, torch.as_tensor(t, dtype=torch.long)
            dec_out[row, :len(t)], dec_out[row, len(t)] = torch.as_tensor(t, dtype=torch.long), EOS
        src, dec_in, dec_out = src.cuda(), dec_in.cuda(), dec_out.cuda()
        total = torch.zeros(len(idx), dtype=torch.float64, device="cuda")
        for model, w in zip(models, mix):
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(src, dec_in)
            logp = F.log_softmax(logits.float(), -1).gather(-1, dec_out.unsqueeze(-1)).squeeze(-1)
            total += w * logp.masked_fill(dec_out.eq(PAD), 0.0).sum(1).double()
        out[idx] = total.cpu().numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the union of several n-best lists (nbest.py) under two systems "
                                                 "(a character ensemble and a word-piece ensemble), then pick each "
                                                 "piece by MBR over a log-linear mix of the two scores.")
    parser.add_argument("--input", required=True, help="the CSV the n-best lists were decoded from")
    parser.add_argument("--nbest", nargs="+", required=True)
    parser.add_argument("--char", nargs="+", required=True, help="character checkpoints")
    parser.add_argument("--char-weights", nargs="+", type=float)
    parser.add_argument("--piece", nargs="+", required=True, help="word-piece checkpoints")
    parser.add_argument("--piece-weights", nargs="+", type=float)
    parser.add_argument("--vocab", default="final/vocab.json")
    parser.add_argument("--pieces", required=True)
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=60_000)
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--text-col", default="Franco")
    parser.add_argument("--scores-out", help=".pkl for the candidates and both systems' scores")
    parser.add_argument("--sweep", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0],
                        help="weights of the word-piece score (the character score gets 1 - w)")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[1.0])
    parser.add_argument("--out", help="submission CSV for the first sweep weight and temperature")
    args = parser.parse_args()

    ids, texts, refs = read_rows(args.input, args.id_col, args.text_col)
    layout, sources = layout_records(texts, args.max_len)
    dumps = [pickle.load(open(p, "rb")) for p in args.nbest]
    if any(len(d["nbest"]) != len(sources) for d in dumps):
        parser.error("n-best lists do not match the input's pieces")
    candidates = [sorted({c for d in dumps for c in d["nbest"][i][0]}) for i in range(len(sources))]
    pairs = [(i, c) for i, cands in enumerate(candidates) for c in cands]
    print(f"{len(sources):,} pieces, {len(pairs):,} candidates", flush=True)

    vocab, pieces = CharVocab.load(args.vocab), PieceVocab(args.pieces)
    src_ids = [vocab.encode(sources[i]) for i, _ in pairs]
    systems = {}
    for name, paths, weights, encode in (
            ("char", args.char, args.char_weights, lambda c: vocab.encode(c)),
            ("piece", args.piece, args.piece_weights, lambda c: pieces.encode_many([c])[0])):
        models = [load_model(p)[0].eval() for p in paths]
        systems[name] = sequence_logprobs(models, weights, src_ids, [encode(c) for _, c in pairs], args.max_tokens)
        del models
        torch.cuda.empty_cache()
        print(f"scored under {name}", flush=True)
    if args.scores_out:
        with open(args.scores_out, "wb") as fh:
            pickle.dump({"candidates": candidates, "pairs": pairs, **systems}, fh)

    for w, temp in itertools.product(args.sweep, args.temperatures):
        mixed = ((1 - w) * systems["char"] + w * systems["piece"]) / temp
        outs, k = [], 0
        for cands in candidates:
            s = mixed[k:k + len(cands)]
            k += len(cands)
            top = s.max()
            outs.append(mbr_weighted(cands, [math.exp(x - top) for x in s]) if cands else "")
        hyps = [unicodedata.normalize("NFC", h) for h in assemble_records(layout, outs)]
        if refs is not None:
            print(json.dumps({"piece_weight": w, "temperature": temp, **score(hyps, refs)}), flush=True)
        if args.out and (w, temp) == (args.sweep[0], args.temperatures[0]):
            write_rows(args.out, ["ID", "Egyptian"], zip(ids, hyps))


if __name__ == "__main__":
    main()
