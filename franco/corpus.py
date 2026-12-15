import os
import queue
import threading
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq
import torch

from franco.vocab import BOS, EOS, PAD, CharVocab


class EncodedCorpus:
    """Character-id arrays for (src, tgt) segment pairs, stored flat with offsets."""

    def __init__(self, src_ids: np.ndarray, src_offsets: np.ndarray, tgt_ids: np.ndarray, tgt_offsets: np.ndarray):
        self.src_ids, self.src_offsets = src_ids, src_offsets
        self.tgt_ids, self.tgt_offsets = tgt_ids, tgt_offsets
        self.src_lens = np.diff(src_offsets)
        self.tgt_lens = np.diff(tgt_offsets)

    def __len__(self) -> int:
        return len(self.src_lens)

    def src(self, i: int) -> np.ndarray:
        return self.src_ids[self.src_offsets[i]:self.src_offsets[i + 1]]

    def tgt(self, i: int) -> np.ndarray:
        return self.tgt_ids[self.tgt_offsets[i]:self.tgt_offsets[i + 1]]

    def head(self, n: int) -> "EncodedCorpus":
        return EncodedCorpus(self.src_ids[:self.src_offsets[n]], self.src_offsets[:n + 1],
                             self.tgt_ids[:self.tgt_offsets[n]], self.tgt_offsets[:n + 1])

    def take(self, indices: np.ndarray) -> "EncodedCorpus":
        """A copy holding only the given pairs, in that order."""
        arrays = []
        for ids, lens, piece in ((self.src_ids, self.src_lens, self.src), (self.tgt_ids, self.tgt_lens, self.tgt)):
            arrays.append(np.concatenate([ids[:0]] + [piece(i) for i in indices]))
            arrays.append(np.concatenate([[0], np.cumsum(lens[indices])]))
        return EncodedCorpus(*arrays)

    @classmethod
    def from_parquet(cls, path: str, vocab: CharVocab, limit: int | None = None, batch_rows: int = 200_000) -> "EncodedCorpus":
        parts = {"src": ([], []), "tgt": ([], [])}
        seen = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["src", "tgt"]):
            take = batch.num_rows if limit is None else min(batch.num_rows, limit - seen)
            for side in ("src", "tgt"):
                ids, lengths = vocab.encode_many(batch.column(side).to_pylist()[:take])
                parts[side][0].append(ids)
                parts[side][1].append(lengths)
            seen += take
            if limit is not None and seen >= limit:
                break

        def flat(side: str) -> tuple[np.ndarray, np.ndarray]:
            ids = np.concatenate(parts[side][0])
            offsets = np.concatenate([[0], np.cumsum(np.concatenate(parts[side][1]))])
            return ids, offsets

        return cls(*flat("src"), *flat("tgt"))

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        for name in ("src_ids", "src_offsets", "tgt_ids", "tgt_offsets"):
            np.save(os.path.join(directory, f"{name}.npy"), getattr(self, name))

    @classmethod
    def load(cls, directory: str, mmap: bool = False) -> "EncodedCorpus":
        mode = "r" if mmap else None
        arrays = [np.load(os.path.join(directory, f"{name}.npy"), mmap_mode=mode) for name in ("src_ids", "src_offsets", "tgt_ids", "tgt_offsets")]
        return cls(*arrays)


def token_batches(corpus: EncodedCorpus, max_tokens: int, rng: np.random.Generator, chunk: int = 500_000,
                  indices: np.ndarray | None = None) -> Iterator[np.ndarray]:
    """One epoch of index batches (over `indices` if given); each batch's padded size stays within max_tokens."""
    lengths = np.maximum(corpus.src_lens + 1, corpus.tgt_lens + 1)
    order = rng.permutation(len(corpus)) if indices is None else rng.permutation(indices)
    for start in range(0, len(order), chunk):
        idx = order[start:start + chunk]
        idx = idx[np.argsort(lengths[idx], kind="stable")]
        lens = lengths[idx]
        batches, s = [], 0
        while s < len(idx):
            lo, hi = s + 1, len(idx)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if (mid - s) * lens[mid - 1] <= max_tokens:
                    lo = mid
                else:
                    hi = mid - 1
            batches.append(idx[s:lo])
            s = lo
        rng.shuffle(batches)
        yield from batches


def collate(corpus: EncodedCorpus, idx: np.ndarray, pin: bool = False,
            reverse: bool = False, augment=None,
            rng: np.random.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (src, decoder_input, decoder_target); src ends with EOS, targets are BOS-shifted.
    With reverse=True every target is written right to left (for a reranking model).
    With augment (callable(src_ids, rng) -> src_ids), applies on-the-fly source noise augmentation."""
    if augment is not None:
        if rng is None:
            rng = np.random.default_rng()
        srcs = [augment(corpus.src(i), rng) for i in idx]
    else:
        srcs = [corpus.src(i) for i in idx]
    tgts = [corpus.tgt(i)[::-1] if reverse else corpus.tgt(i) for i in idx]
    src = np.full((len(idx), max(map(len, srcs)) + 1), PAD, dtype=np.int64)
    dec_in = np.full((len(idx), max(map(len, tgts)) + 1), PAD, dtype=np.int64)
    dec_out = np.full_like(dec_in, PAD)
    for row, (s, t) in enumerate(zip(srcs, tgts)):
        src[row, :len(s)] = s
        src[row, len(s)] = EOS
        dec_in[row, 0] = BOS
        dec_in[row, 1:len(t) + 1] = t
        dec_out[row, :len(t)] = t
        dec_out[row, len(t)] = EOS
    tensors = tuple(torch.from_numpy(a) for a in (src, dec_in, dec_out))
    return tuple(t.pin_memory() for t in tensors) if pin else tensors


def prefetch(iterator: Iterator, size: int = 16) -> Iterator:
    """Runs the iterator in a background thread so batch building overlaps GPU work."""
    q: queue.Queue = queue.Queue(maxsize=size)
    done = object()

    def worker() -> None:
        for item in iterator:
            q.put(item)
        q.put(done)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not done:
        yield item
