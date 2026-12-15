import argparse
import contextlib
import datetime
import glob
import json
import math
import os
import shutil
import time
from collections.abc import Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from franco import text as T
from franco.corpus import EncodedCorpus, collate, prefetch, token_batches
from franco.metrics import score
from franco.models import build_model, save_checkpoint
from franco.precision import amp_dtype
from franco.vocab import EOS, PAD, SPECIALS, CharVocab, PieceVocab


def model_config(args: argparse.Namespace, vocab: CharVocab, tgt_vocab: CharVocab | PieceVocab) -> dict:
    if args.model == "transformer":
        config = dict(vocab_size=len(vocab), dim=args.dim, heads=args.heads, enc_layers=args.enc_layers,
                      dec_layers=args.dec_layers, ff=args.ff, dropout=args.dropout, max_len=args.model_max_len)
        if tgt_vocab is not vocab:
            config["tgt_vocab_size"] = len(tgt_vocab)
        return config
    if args.model == "conformer":
        if tgt_vocab is not vocab:
            raise ValueError("word-piece targets need --model transformer")
        return dict(vocab_size=len(vocab), dim=args.dim, heads=args.heads, enc_layers=args.enc_layers,
                    dec_layers=args.dec_layers, ff=args.ff, dropout=args.dropout,
                    conv_kernel=args.conv_kernel, conv_layers=args.conv_layers,
                    qk_norm=args.qk_norm, max_len=args.model_max_len, encoder=args.encoder,
                    ctc=args.ctc_weight > 0)
    if tgt_vocab is not vocab:
        raise ValueError("word-piece targets need --model transformer")
    return dict(vocab_size=len(vocab), emb=args.emb, hidden=args.hidden, enc_layers=args.enc_layers,
                dec_layers=args.dec_layers, dropout=args.dropout, features=args.features,
                word_emb=args.word_emb, space_id=vocab.itos.index(" "))


def sorted_batches(corpus: EncodedCorpus, max_tokens: int, limit: int | None = None,
                   indices: np.ndarray | None = None, strided: bool = False) -> Iterator[np.ndarray]:
    if indices is None:
        total = len(corpus)
        n = total if limit is None else min(limit, total)
        if strided and n < total:
            indices = np.linspace(0, total - 1, n, dtype=np.int64)
        else:
            indices = np.arange(n, dtype=np.int64)
    elif limit is not None and limit < len(indices):
        if strided:
            indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=np.int64)]
        else:
            indices = indices[:limit]
    lengths = np.maximum(corpus.src_lens[indices] + 1, corpus.tgt_lens[indices] + 1)
    order = indices[np.argsort(lengths, kind="stable")]
    batch: list[int] = []
    for i in order:
        seg_len = int(max(corpus.src_lens[i] + 1, corpus.tgt_lens[i] + 1))
        if batch and (len(batch) + 1) * seg_len > max_tokens:
            yield np.array(batch, dtype=np.int64)
            batch = []
        batch.append(int(i))
    if batch:
        yield np.array(batch, dtype=np.int64)


def _sync_file(src: str, sync_dir: str | None) -> None:
    if not sync_dir:
        return
    os.makedirs(sync_dir, exist_ok=True)
    dst = os.path.join(sync_dir, os.path.basename(src))
    tmp = f"{dst}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _prune_snapshots(directory: str, keep_last_k: int) -> None:
    if keep_last_k <= 0 or not os.path.isdir(directory):
        return
    snaps = sorted(glob.glob(os.path.join(directory, "ckpt_*.pt")))
    for old in snaps[:-keep_last_k]:
        try:
            os.remove(old)
        except OSError:
            pass


def lr_schedule(step: int, args: argparse.Namespace) -> float:
    warmup = max(1, args.warmup)
    if args.schedule == "invsqrt":
        return args.lr * min(step / warmup, math.sqrt(warmup / max(1, step)))
    if step <= warmup:
        return args.lr * step / warmup
    if args.schedule == "cosine":
        progress = min(1.0, max(0.0, (step - warmup) / max(1, args.max_steps - warmup)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
    # wsd: warmup-stable-decay
    cooldown = max(1, args.cooldown_steps) if args.cooldown_steps > 0 else max(1, (args.max_steps - warmup) // 5)
    decay_start = max(warmup, args.max_steps - cooldown)
    if step <= decay_start:
        return args.lr
    progress = min(1.0, max(0.0, (step - decay_start) / max(1, args.max_steps - decay_start)))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, dev: EncodedCorpus, vocab: CharVocab | PieceVocab, args, device: str,
             banned: torch.Tensor | None = None) -> tuple[dict, list[tuple[str, str]]]:
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    model.eval()
    loss_sum, tokens = 0.0, 0
    for idx in sorted_batches(dev, args.max_tokens, limit=args.dev_loss_segments, strided=args.strided_dev):
        src, dec_in, dec_out = (t.to(device) for t in collate(dev, idx, reverse=args.reverse_target))
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=device.startswith("cuda")):
            logits = model(src, dec_in)
        loss_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), dec_out.view(-1), ignore_index=PAD, reduction="sum").item()
        tokens += int((dec_out != PAD).sum())
    hyps, refs = [], []
    greedy_kwargs = {"banned": banned} if (banned is not None and args.model in ("transformer", "conformer")) else {}
    for idx in sorted_batches(dev, args.max_tokens // 2, limit=args.dev_decode_segments, strided=args.strided_dev):
        src, _, _ = collate(dev, idx)
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=device.startswith("cuda")):
            out = raw_model.greedy(src.to(device), **greedy_kwargs).cpu().numpy()
        for row in out:
            text = vocab.decode(row)[::-1] if args.reverse_target else vocab.decode(row)
            hyps.append(T.strip_latin(text) if args.arabic_only_eval else text)
        refs += [vocab.decode(dev.tgt(i)) for i in idx]
    model.train()
    scores = score(hyps, refs)
    metrics = {"dev_loss": loss_sum / max(1, tokens), "dev_cer": scores["cer_pooled"], "dev_wer": scores["wer_pooled"]}
    return metrics, list(zip(hyps[-3:], refs[-3:]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a character-level seq2seq transliteration model.")
    parser.add_argument("--cache", required=True, help="directory written by encode_data.py")
    parser.add_argument("--out", required=True, help="run directory for checkpoints and metrics")
    parser.add_argument("--model", choices=["transformer", "conformer", "lstm"], default="transformer")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ff", type=int, default=2048)
    parser.add_argument("--conv-kernel", type=int, default=7, help="Conformer depthwise Conv1d kernel size")
    parser.add_argument("--conv-layers", type=int, default=6, help="number of lower Conformer encoder layers with depthwise Conv1d")
    parser.add_argument("--qk-norm", action="store_true", help="apply RMSNorm to queries and keys in Conformer attention")
    parser.add_argument("--encoder", choices=["conformer", "ebranchformer"], default="conformer",
                        help="Conformer encoder layer type; ebranchformer runs attention and a cgMLP in parallel "
                             "between half-step FFNs (every layer has the local branch, --conv-layers is ignored)")
    parser.add_argument("--ctc-weight", type=float, default=0.0,
                        help="joint CTC/attention training: weight of a CTC loss on the Conformer encoder (e.g. 0.3)")
    parser.add_argument("--model-max-len", type=int, default=1024, help="max sequence length for positional / RoPE tables")
    parser.add_argument("--emb", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--enc-layers", type=int, default=6)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=24_000)
    parser.add_argument("--accum", type=int, default=1,
                        help="micro-batches of --max-tokens per optimizer step (keeps the effective batch on small GPUs)")
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5, help="final learning rate for cosine / wsd schedules")
    parser.add_argument("--schedule", choices=["invsqrt", "cosine", "wsd"], default="invsqrt")
    parser.add_argument("--cooldown-steps", type=int, default=0, help="decay steps for --schedule wsd")
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--max-steps", type=int, default=120_000)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--rdrop", type=float, default=0.0,
                        help="R-Drop: weight of the symmetric KL between two dropout passes of each batch (e.g. 5)")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--save-every-min", type=float, default=20.0)
    parser.add_argument("--dev-loss-segments", type=int, default=4000)
    parser.add_argument("--dev-decode-segments", type=int, default=600)
    parser.add_argument("--strided-dev", action="store_true", help="evenly stride dev segments across the full dev set")
    parser.add_argument("--arabic-only-eval", action="store_true", help="ban Latin letters during dev greedy evaluation")
    parser.add_argument("--best-metric", choices=["cer", "wer", "loss"], default="cer")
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
    parser.add_argument("--compile", action="store_true", help="wrap model with torch.compile")
    parser.add_argument("--keep-last-k", type=int, default=0,
                        help="also save the last K evaluation snapshots (ckpt_XXXXXX.pt) for checkpoint souping")
    parser.add_argument("--sync-dir", help="optional backup directory (e.g. Google Drive) to mirror checkpoints and logs")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    # Under torchrun, --max-tokens stays the global batch: each rank takes max_tokens / world_size
    # from its own shard, so the recipe (batch, steps, schedule) matches single-GPU training.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()
        torch.cuda.set_device(local_rank)
        dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"), timeout=datetime.timedelta(hours=2))
    is_main = rank == 0
    rank_tokens = args.max_tokens // world

    if is_main:
        os.makedirs(args.out, exist_ok=True)
        if args.sync_dir:
            os.makedirs(args.sync_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{local_rank}" if distributed else ("cuda" if torch.cuda.is_available() else "cpu")

    vocab = CharVocab.load(os.path.join(args.cache, "vocab.json"))
    pieces_path = os.path.join(args.cache, "pieces.model")
    tgt_vocab = PieceVocab(pieces_path) if os.path.exists(pieces_path) else vocab
    latin = [i for i, ch in enumerate(tgt_vocab.itos) if i >= len(SPECIALS) and T.has_latin(ch)]
    banned = torch.tensor(latin, device=device) if args.arabic_only_eval and latin else None

    train = EncodedCorpus.load(os.path.join(args.cache, "train"))
    if args.train_limit:
        train = train.head(args.train_limit)
    dev = EncodedCorpus.load(os.path.join(args.cache, "dev"))
    if args.dev_keep:
        dev = dev.take(np.load(args.dev_keep))

    keep = np.load(args.keep) if args.keep else None
    if keep is not None and args.train_limit:
        keep = keep[keep < args.train_limit]
    n_train = len(train) if keep is None else len(keep)
    shard = np.arange(len(train), dtype=np.int64) if keep is None else keep
    shard = shard[rank::world] if distributed else keep
    raw_model = build_model(args.model, **model_config(args, vocab, tgt_vocab)).to(device)
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9,
                                  weight_decay=args.weight_decay)
    step, epoch, best = 0, 0, float("inf")
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    checkpoint = {}
    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(checkpoint["state"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, epoch, best = checkpoint["step"], checkpoint["epoch"], checkpoint["best"]
        print(f"resumed from step {step}", flush=True)
    elif args.init:
        state, own = torch.load(args.init, map_location=device, weights_only=False)["state"], raw_model.state_dict()
        matching = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        raw_model.load_state_dict(matching, strict=False)
        fresh = sorted(k for k in own if k not in matching)
        print(f"initialized weights from {args.init}" + (f"; trained from scratch: {fresh}" if fresh else ""), flush=True)
    weights = list(raw_model.parameters())
    ema = None
    if args.ema:
        ema = checkpoint["ema"] if "ema" in checkpoint else [p.detach().clone() for p in weights]
    model = torch.compile(raw_model) if args.compile else raw_model
    eval_model = model
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)

    def swap_ema() -> None:
        for p, e in zip(weights, ema):
            p.data, e.data = e.data, p.data

    params = sum(p.numel() for p in raw_model.parameters())
    metrics_log = None
    if is_main:
        print(f"{args.model}: {params / 1e6:.1f}M params | vocab {len(vocab)} | {n_train:,} train segments | "
              f"schedule={args.schedule} | world={world} x {rank_tokens} tokens", flush=True)
        args_path = os.path.join(args.out, "args.json")
        with open(args_path, "w") as fh:
            json.dump(dict(vars(args), world_size=world), fh, indent=2)
        _sync_file(args_path, args.sync_dir)
        metrics_path = os.path.join(args.out, "metrics.jsonl")
        metrics_log = open(metrics_path, "a")

    def lr_at(s: int) -> float:
        return lr_schedule(s, args)

    metric_key = {"cer": "dev_cer", "wer": "dev_wer", "loss": "dev_loss"}[args.best_metric]
    # float16 (GPUs without native bfloat16) needs loss scaling; with bfloat16 the scaler is a no-op.
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and amp_dtype() == torch.float16)
    micro = 0
    model.train()
    last_save = log_start = time.time()
    loss_sum = torch.zeros((), device=device)
    token_sum = torch.zeros((), device=device, dtype=torch.long)
    while step < args.max_steps:
        rng = np.random.default_rng(args.seed * 1000 + epoch + 7919 * rank)
        batches = prefetch(collate(train, idx, pin=device.startswith("cuda"), reverse=args.reverse_target)
                           for idx in token_batches(train, rank_tokens, rng, indices=shard))
        for src, dec_in, dec_out in batches:
            micro += 1
            src, dec_in, dec_out = (t.to(device, non_blocking=True) for t in (src, dec_in, dec_out))
            if args.rdrop > 0:
                src, dec_in, dec_out = (torch.cat([t, t]) for t in (src, dec_in, dec_out))
            sync = not distributed or micro % args.accum == 0
            with (contextlib.nullcontext() if sync else model.no_sync()):
                with torch.autocast("cuda", dtype=amp_dtype(), enabled=device.startswith("cuda")):
                    if args.ctc_weight > 0:
                        logits, ctc_logits = model(src, dec_in, return_ctc=True)
                    else:
                        logits = model(src, dec_in)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), dec_out.view(-1),
                                       ignore_index=PAD, label_smoothing=args.label_smoothing)
                if args.ctc_weight > 0:
                    targets = dec_out.ne(PAD) & dec_out.ne(EOS)
                    ctc = F.ctc_loss(ctc_logits.float().log_softmax(-1).transpose(0, 1), dec_out[targets],
                                     2 * src.ne(PAD).sum(1), targets.sum(1), blank=PAD, zero_infinity=True)
                    loss = (1 - args.ctc_weight) * loss + args.ctc_weight * ctc
                if args.rdrop > 0:
                    lp1, lp2 = logits.float().log_softmax(-1).chunk(2)
                    kl = 0.5 * (F.kl_div(lp1, lp2, log_target=True, reduction="none")
                                + F.kl_div(lp2, lp1, log_target=True, reduction="none")).sum(-1)
                    mask = dec_out.chunk(2)[0].ne(PAD)
                    loss = loss + args.rdrop * kl[mask].mean()
                scaler.scale(loss / args.accum).backward()
            n_tokens = (dec_out != PAD).sum()
            loss_sum += loss.detach() * n_tokens
            token_sum += n_tokens
            if micro % args.accum:
                continue
            step += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip)
            cur_lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(ema, weights, 1.0 - min(args.ema, (1 + step) / (10 + step)))

            if step % args.log_every == 0:
                if distributed:
                    dist.all_reduce(loss_sum)
                    dist.all_reduce(token_sum)
                tokens = token_sum.item()
                if is_main:
                    print(json.dumps({
                        "step": step, "epoch": epoch, "loss": round(loss_sum.item() / max(1, tokens), 4),
                        "lr": round(cur_lr, 7),
                        "tgt_tokens_per_s": int(tokens / max(1e-6, time.time() - log_start)),
                        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.startswith("cuda") else 0.0,
                    }), flush=True)
                loss_sum.zero_()
                token_sum.zero_()
                log_start = time.time()

            eval_now = step % args.eval_every == 0 or step == args.max_steps
            save_now = is_main and (time.time() - last_save > args.save_every_min * 60 or step == args.max_steps)
            if eval_now and is_main:
                if ema is not None:
                    swap_ema()
                metrics, examples = evaluate(eval_model, dev, tgt_vocab, args, device, banned=banned)
                metrics.update(step=step, epoch=epoch, time=round(time.time()), ema=ema is not None, lr=round(cur_lr, 7))
                metrics_log.write(json.dumps(metrics) + "\n")
                metrics_log.flush()
                _sync_file(metrics_path, args.sync_dir)
                print("EVAL " + json.dumps(metrics), flush=True)
                for hyp, ref in examples:
                    print(f"  hyp: {hyp[:110]}\n  ref: {ref[:110]}", flush=True)
                score_val = metrics[metric_key]
                if score_val < best:
                    best = score_val
                    save_checkpoint(best_path, raw_model, args.model, step=step, dev_cer=metrics["dev_cer"],
                                    dev_loss=metrics["dev_loss"], reverse_target=args.reverse_target)
                    _sync_file(best_path, args.sync_dir)
                if args.keep_last_k > 0:
                    snap_path = os.path.join(args.out, f"ckpt_{step:06d}.pt")
                    save_checkpoint(snap_path, raw_model, args.model, step=step, dev_cer=metrics["dev_cer"],
                                    dev_loss=metrics["dev_loss"], reverse_target=args.reverse_target)
                    _prune_snapshots(args.out, args.keep_last_k)
                    if args.sync_dir:
                        _sync_file(snap_path, args.sync_dir)
                        _prune_snapshots(args.sync_dir, args.keep_last_k)
                if ema is not None:
                    swap_ema()

            if save_now:
                extra = {} if ema is None else {"ema": ema}
                save_checkpoint(last_path, raw_model, args.model, optimizer=optimizer.state_dict(), step=step, epoch=epoch,
                                best=best, reverse_target=args.reverse_target, **extra)
                _sync_file(last_path, args.sync_dir)
                last_save = time.time()
            if eval_now:
                log_start = time.time()
            if step >= args.max_steps:
                break
        epoch += 1
    if metrics_log is not None:
        metrics_log.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
