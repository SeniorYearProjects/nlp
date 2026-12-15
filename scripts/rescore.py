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
from scripts.nbest import load_input
from scripts.predict import make_postproc, write_rows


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


def _logaddexp(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _scores_from_nbest(dump: dict, candidates: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-candidate log-probs and lengths from a single nbest.py dump without re-running the base models."""
    raw_lens = dump.get("lengths")
    scores_out, lens_out = [], []
    for i, cands in enumerate(candidates):
        raw_cands, raw_scores = dump["nbest"][i]
        piece_lens = raw_lens[i] if raw_lens and i < len(raw_lens) else [len(c) + 1 for c in raw_cands]
        by_cand: dict[str, tuple[float, int]] = {}
        for c, s, ln in zip(raw_cands, raw_scores, piece_lens):
            if c in by_cand:
                prev_s, prev_l = by_cand[c]
                by_cand[c] = (_logaddexp(prev_s, s), prev_l)
            else:
                by_cand[c] = (s, ln)
        for c in cands:
            s, ln = by_cand[c]
            scores_out.append(s)
            lens_out.append(ln)
    return np.array(scores_out, dtype=np.float64), np.array(lens_out, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rescore n-best lists (from nbest.py) under a second system (a different-vocabulary character "
                    "ensemble like Stage 2 Transformers, or a word-piece ensemble), and/or sweep MBR temperature, "
                    "length normalization, and post-processing on CPU.")
    parser.add_argument("--input", required=True, help="CSV or parquet the n-best lists were decoded from")
    parser.add_argument("--nbest", nargs="+", required=True)
    parser.add_argument("--char", nargs="+", help="base character checkpoints (optional when using one --nbest file)")
    parser.add_argument("--char-weights", nargs="+", type=float)
    parser.add_argument("--alt", nargs="+", help="second-family character checkpoints (e.g. Stage 2 Transformers)")
    parser.add_argument("--alt-weights", nargs="+", type=float)
    parser.add_argument("--alt-vocab", help="CharVocab JSON for --alt checkpoints (e.g. final/vocab.json)")
    parser.add_argument("--piece", nargs="+", help="word-piece checkpoints (legacy)")
    parser.add_argument("--piece-weights", nargs="+", type=float)
    parser.add_argument("--vocab", default="final/vocab.json")
    parser.add_argument("--pieces", help="SentencePiece model for --piece checkpoints")
    parser.add_argument("--pack-lines", action="store_true")
    parser.add_argument("--testlike", action="store_true")
    parser.add_argument("--arabic-digits", action="store_true")
    parser.add_argument("--arabic-punct", action="store_true")
    parser.add_argument("--keep-numeric-comma", action="store_true")
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=60_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--id-col", default="ID")
    parser.add_argument("--text-col", default="Franco")
    parser.add_argument("--scores-out", help=".pkl for the candidates and both systems' scores")
    parser.add_argument("--sweep", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3],
                        help="weights of the second system score (base system gets 1 - w)")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[1.0])
    parser.add_argument("--mbr-alphas", nargs="+", type=float, default=[0.0],
                        help="GNMT length-normalization exponents to sweep before MBR")
    parser.add_argument("--out", help="submission CSV for the first sweep weight, temperature and alpha")
    args = parser.parse_args()

    ids, texts, refs = load_input(args.input, args.id_col, args.text_col, testlike=args.testlike)
    ids, texts = ids[:args.limit], texts[:args.limit]
    refs = refs[:args.limit] if refs is not None else None
    layout, sources = layout_records(texts, args.max_len, pack_lines=args.pack_lines)
    dumps = [pickle.load(open(p, "rb")) for p in args.nbest]
    if any(len(d["nbest"]) != len(sources) for d in dumps):
        parser.error("n-best lists do not match the input's pieces (check --pack-lines / --max-len / --testlike)")
    candidates = [sorted({c for d in dumps for c in d["nbest"][i][0]}) for i in range(len(sources))]
    pairs = [(i, c) for i, cands in enumerate(candidates) for c in cands]
    print(f"{len(sources):,} pieces, {len(pairs):,} candidates", flush=True)

    systems: dict[str, np.ndarray] = {}
    if args.char:
        vocab = CharVocab.load(args.vocab)
        src_ids = [vocab.encode(sources[i]) for i, _ in pairs]
        tgt_ids = [vocab.encode(c) for _, c in pairs]
        models = [load_model(p)[0].eval() for p in args.char]
        systems["char"] = sequence_logprobs(models, args.char_weights, src_ids, tgt_ids, args.max_tokens)
        cand_lengths = np.array([len(t) + 1 for t in tgt_ids], dtype=np.float64)
        del models
        torch.cuda.empty_cache()
        print("scored under char", flush=True)
    elif len(dumps) == 1:
        systems["char"], cand_lengths = _scores_from_nbest(dumps[0], candidates)
        print("reusing base log-probs from single --nbest dump", flush=True)
    else:
        parser.error("--char is required when pooling multiple --nbest files")

    second_name = None
    if args.alt:
        if not args.alt_vocab:
            parser.error("--alt requires --alt-vocab")
        alt_vocab = CharVocab.load(args.alt_vocab)
        alt_src = [alt_vocab.encode(sources[i]) for i, _ in pairs]
        alt_tgt = [alt_vocab.encode(c) for _, c in pairs]
        models = [load_model(p)[0].eval() for p in args.alt]
        systems["alt"] = sequence_logprobs(models, args.alt_weights, alt_src, alt_tgt, args.max_tokens)
        second_name = "alt"
        del models
        torch.cuda.empty_cache()
        print("scored under alt", flush=True)
    elif args.piece:
        if not args.pieces:
            parser.error("--piece requires --pieces")
        vocab, pieces = CharVocab.load(args.vocab), PieceVocab(args.pieces)
        src_ids = [vocab.encode(sources[i]) for i, _ in pairs]
        tgt_ids = [pieces.encode_many([c])[0] for _, c in pairs]
        models = [load_model(p)[0].eval() for p in args.piece]
        systems["piece"] = sequence_logprobs(models, args.piece_weights, src_ids, tgt_ids, args.max_tokens)
        second_name = "piece"
        del models
        torch.cuda.empty_cache()
        print("scored under piece", flush=True)

    if args.scores_out:
        with open(args.scores_out, "wb") as fh:
            pickle.dump({"candidates": candidates, "pairs": pairs, "lengths": cand_lengths, **systems}, fh)

    postproc = make_postproc(args.arabic_digits, args.arabic_punct, args.keep_numeric_comma)
    scored_refs = [postproc(r) for r in refs] if (postproc and refs is not None) else refs
    sweep = args.sweep if second_name else [0.0]

    for w, temp, alpha in itertools.product(sweep, args.temperatures, args.mbr_alphas):
        base_s = systems["char"]
        mixed = (1 - w) * base_s + w * systems[second_name] if second_name else base_s
        if alpha > 0.0:
            mixed = mixed / ((5.0 + cand_lengths) / 6.0) ** alpha
        mixed = mixed / temp
        outs, k = [], 0
        for cands in candidates:
            s = mixed[k:k + len(cands)]
            k += len(cands)
            if not cands:
                outs.append("")
                continue
            finite = s[np.isfinite(s)]
            if not len(finite):
                outs.append(postproc(cands[0]) if postproc else cands[0])
                continue
            top = finite.max()
            pool: dict[str, float] = {}
            for c, x in zip(cands, s):
                key = postproc(c) if postproc else c
                pool[key] = pool.get(key, 0.0) + (math.exp(float(x - top)) if np.isfinite(x) else 0.0)
            uniq = list(pool)
            outs.append(mbr_weighted(uniq, [pool[c] for c in uniq]))
        hyps = [unicodedata.normalize("NFC", h) for h in assemble_records(layout, outs)]
        if scored_refs is not None:
            key = f"{second_name}_weight" if second_name else "weight"
            print(json.dumps({key: w, "temperature": temp, "alpha": alpha, **score(hyps, scored_refs)}), flush=True)
        if args.out and (w, temp, alpha) == (sweep[0], args.temperatures[0], args.mbr_alphas[0]):
            write_rows(args.out, ["ID", "Egyptian"], zip(ids, hyps))


if __name__ == "__main__":
    main()
