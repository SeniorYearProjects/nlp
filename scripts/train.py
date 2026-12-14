import argparse
import json
import math
import os
import time
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from franco.corpus import EncodedCorpus, collate, prefetch, token_batches
from franco.metrics import score
from franco.models import build_model, save_checkpoint
from franco.precision import amp_dtype
from franco.vocab import PAD, CharVocab, PieceVocab


def model_config(args: argparse.Namespace, vocab: CharVocab, tgt_vocab: CharVocab | PieceVocab) -> dict:
    if args.model == "transformer":
        config = dict(vocab_size=len(vocab), dim=args.dim, heads=args.heads, enc_layers=args.enc_layers,
                      dec_layers=args.dec_layers, ff=args.ff, dropout=args.dropout)
        if tgt_vocab is not vocab:
            config["tgt_vocab_size"] = len(tgt_vocab)
        return config
    if tgt_vocab is not vocab:
        raise ValueError("word-piece targets need --model transformer")
    return dict(vocab_size=len(vocab), emb=args.emb, hidden=args.hidden, enc_layers=args.enc_layers,
                dec_layers=args.dec_layers, dropout=args.dropout, features=args.features,
                word_emb=args.word_emb, space_id=vocab.itos.index(" "))


def sorted_batches(corpus: EncodedCorpus, max_tokens: int, limit: int) -> Iterator[np.ndarray]:
    n = min(limit, len(corpus))
    lengths = np.maximum(corpus.src_lens[:n] + 1, corpus.tgt_lens[:n] + 1)
    batch: list[int] = []
    for i in np.argsort(lengths, kind="stable"):
        if batch and (len(batch) + 1) * lengths[i] > max_tokens:
            yield np.array(batch)
            batch = []
        batch.append(int(i))
    if batch:
        yield np.array(batch)


@torch.no_grad()
def evaluate(model, dev: EncodedCorpus, vocab: CharVocab | PieceVocab, args, device: str) -> tuple[dict, list[tuple[str, str]]]:
    model.eval()
    loss_sum, tokens = 0.0, 0
    for idx in sorted_batches(dev, args.max_tokens, args.dev_loss_segments):
        src, dec_in, dec_out = (t.to(device) for t in collate(dev, idx, reverse=args.reverse_target))
        with torch.autocast("cuda", dtype=amp_dtype()):
            logits = model(src, dec_in)
        loss_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), dec_out.view(-1), ignore_index=PAD, reduction="sum").item()
        tokens += int((dec_out != PAD).sum())
    hyps, refs = [], []
    for idx in sorted_batches(dev, args.max_tokens // 2, args.dev_decode_segments):
        src, _, _ = collate(dev, idx)
        with torch.autocast("cuda", dtype=amp_dtype()):
            out = model.greedy(src.to(device)).cpu().numpy()
        hyps += [vocab.decode(row)[::-1] if args.reverse_target else vocab.decode(row) for row in out]
        refs += [vocab.decode(dev.tgt(i)) for i in idx]
    model.train()
    scores = score(hyps, refs)
    metrics = {"dev_loss": loss_sum / max(1, tokens), "dev_cer": scores["cer_pooled"], "dev_wer": scores["wer_pooled"]}
    return metrics, list(zip(hyps[-3:], refs[-3:]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a character-level seq2seq transliteration model.")
    parser.add_argument("--cache", required=True, help="directory written by encode_data.py")
    parser.add_argument("--out", required=True, help="run directory for checkpoints and metrics")
    parser.add_argument("--model", choices=["transformer", "lstm"], default="transformer")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ff", type=int, default=2048)
    parser.add_argument("--emb", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--enc-layers", type=int, default=6)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=24_000)
    parser.add_argument("--accum", type=int, default=1,
                        help="micro-batches of --max-tokens per optimizer step (keeps the effective batch on small GPUs)")
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--max-steps", type=int, default=120_000)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--save-every-min", type=float, default=20.0)
    parser.add_argument("--dev-loss-segments", type=int, default=4000)
    parser.add_argument("--dev-decode-segments", type=int, default=600)
    parser.add_argument("--features", choices=["embed", "onehot", "ngram", "charword"], default="embed",
                        help="BiLSTM encoder input representation")
    parser.add_argument("--word-emb", type=int, default=128)
    parser.add_argument("--train-limit", type=int, help="use only the first N training segments (smoke tests, ablations)")
    parser.add_argument("--keep", help=".npy of training segment indices to train on (from score_pairs.py or clean_pairs.py)")
    parser.add_argument("--dev-keep", help=".npy of dev segment indices to evaluate on (from clean_pairs.py)")
    parser.add_argument("--init", help="start from this checkpoint's weights (fine-tuning) when not resuming")
    parser.add_argument("--ema", type=float, default=0.0,
                        help="decay of an exponential moving average of the weights; when set, the average is what "
                             "gets evaluated and saved as best.pt")
    parser.add_argument("--reverse-target", action="store_true",
                        help="train a right-to-left model (targets reversed), used to rerank the main models' beams")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    vocab = CharVocab.load(os.path.join(args.cache, "vocab.json"))
    pieces_path = os.path.join(args.cache, "pieces.model")
    tgt_vocab = PieceVocab(pieces_path) if os.path.exists(pieces_path) else vocab
    train = EncodedCorpus.load(os.path.join(args.cache, "train"))
    if args.train_limit:
        train = train.head(args.train_limit)
    dev = EncodedCorpus.load(os.path.join(args.cache, "dev"))
    if args.dev_keep:
        dev = dev.take(np.load(args.dev_keep))

    keep = np.load(args.keep) if args.keep else None
    if keep is not None and args.train_limit:
        keep = keep[keep < args.train_limit]
    model = build_model(args.model, **model_config(args, vocab, tgt_vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    step, epoch, best = 0, 0, float("inf")
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    checkpoint = {}
    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, epoch, best = checkpoint["step"], checkpoint["epoch"], checkpoint["best"]
        print(f"resumed from step {step}", flush=True)
    elif args.init:
        state, own = torch.load(args.init, map_location=device, weights_only=False)["state"], model.state_dict()
        matching = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(matching, strict=False)
        fresh = sorted(k for k in own if k not in matching)
        print(f"initialized weights from {args.init}" + (f"; trained from scratch: {fresh}" if fresh else ""), flush=True)
    weights = list(model.parameters())
    ema = None
    if args.ema:
        ema = checkpoint["ema"] if "ema" in checkpoint else [p.detach().clone() for p in weights]

    def swap_ema() -> None:
        for p, e in zip(weights, ema):
            p.data, e.data = e.data, p.data

    params = sum(p.numel() for p in model.parameters())
    n_train = len(train) if keep is None else len(keep)
    print(f"{args.model}: {params / 1e6:.1f}M params | vocab {len(vocab)} | {n_train:,} train segments", flush=True)
    with open(os.path.join(args.out, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    metrics_log = open(os.path.join(args.out, "metrics.jsonl"), "a")

    def lr_at(s: int) -> float:
        return args.lr * min(s / args.warmup, math.sqrt(args.warmup / s))

    # float16 (GPUs without native bfloat16) needs loss scaling; with bfloat16 the scaler is a no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype() == torch.float16)
    micro = 0
    model.train()
    last_save = log_start = time.time()
    loss_sum = torch.zeros((), device=device)
    token_sum = torch.zeros((), device=device, dtype=torch.long)
    while step < args.max_steps:
        rng = np.random.default_rng(args.seed * 1000 + epoch)
        batches = prefetch(collate(train, idx, pin=True, reverse=args.reverse_target) for idx in token_batches(train, args.max_tokens, rng, indices=keep))
        for src, dec_in, dec_out in batches:
            micro += 1
            src, dec_in, dec_out = (t.to(device, non_blocking=True) for t in (src, dec_in, dec_out))
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(src, dec_in)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), dec_out.view(-1),
                                   ignore_index=PAD, label_smoothing=args.label_smoothing)
            scaler.scale(loss / args.accum).backward()
            n_tokens = (dec_out != PAD).sum()
            loss_sum += loss.detach() * n_tokens
            token_sum += n_tokens
            if micro % args.accum:
                continue
            step += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(ema, weights, 1.0 - min(args.ema, (1 + step) / (10 + step)))

            if step % args.log_every == 0:
                tokens = token_sum.item()
                print(json.dumps({
                    "step": step, "epoch": epoch, "loss": round(loss_sum.item() / tokens, 4), "lr": round(lr_at(step), 7),
                    "tgt_tokens_per_s": int(tokens / (time.time() - log_start)),
                    "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                }), flush=True)
                loss_sum.zero_()
                token_sum.zero_()
                log_start = time.time()

            if step % args.eval_every == 0 or step == args.max_steps:
                if ema is not None:
                    swap_ema()
                metrics, examples = evaluate(model, dev, tgt_vocab, args, device)
                metrics.update(step=step, epoch=epoch, time=round(time.time()), ema=ema is not None)
                metrics_log.write(json.dumps(metrics) + "\n")
                metrics_log.flush()
                print("EVAL " + json.dumps(metrics), flush=True)
                for hyp, ref in examples:
                    print(f"  hyp: {hyp[:110]}\n  ref: {ref[:110]}", flush=True)
                if metrics["dev_cer"] < best:
                    best = metrics["dev_cer"]
                    save_checkpoint(best_path, model, args.model, step=step, dev_cer=best,
                                    reverse_target=args.reverse_target)
                if ema is not None:
                    swap_ema()
                log_start = time.time()

            if time.time() - last_save > args.save_every_min * 60 or step == args.max_steps:
                extra = {} if ema is None else {"ema": ema}
                save_checkpoint(last_path, model, args.model, optimizer=optimizer.state_dict(), step=step, epoch=epoch,
                                best=best, reverse_target=args.reverse_target, **extra)
                last_save = time.time()
            if step >= args.max_steps:
                break
        epoch += 1


if __name__ == "__main__":
    main()
