import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from franco.vocab import BOS, EOS, PAD


def sinusoidal_positions(max_len: int, dim: int) -> torch.Tensor:
    position = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def _split_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        k, v = x.view(b, t, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, memory=None, pad_mask=None, causal=False, cache=None, offset: int = 0):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        if memory is None:
            k, v = self._split_kv(self.kv(x))
            if cache is not None:
                if "k" not in cache:
                    cache["k"], cache["v"] = k, v
                elif cache["k"].shape[2] >= offset + t:
                    cache["k"][:, :, offset:offset + t] = k
                    cache["v"][:, :, offset:offset + t] = v
                    k = cache["k"][:, :, :offset + t]
                    v = cache["v"][:, :, :offset + t]
                else:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                    cache["k"], cache["v"] = k, v
        elif cache is not None and "k" in cache:
            k, v = cache["k"], cache["v"]
        else:
            k, v = self._split_kv(self.kv(memory))
            if cache is not None:
                cache["k"], cache["v"] = k, v
        mask = None if pad_mask is None else ~pad_mask[:, None, None, :]
        if k.shape[0] != b:
            n = k.shape[0]
            beam = b // n
            q = q.view(n, beam, self.heads, t, self.head_dim).permute(0, 2, 1, 3, 4).reshape(n, self.heads, beam * t, self.head_dim)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
            y = y.view(n, self.heads, beam, t, self.head_dim).permute(0, 2, 3, 1, 4).reshape(b, t, d)
            return self.out(y)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal and cache is None,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, d))


def feed_forward(dim: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))


class EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, dropout)
        self.ff = feed_forward(dim, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        x = x + self.drop(self.attn(self.norm1(x), pad_mask=pad_mask))
        return x + self.drop(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = Attention(dim, heads, dropout)
        self.cross_attn = Attention(dim, heads, dropout)
        self.ff = feed_forward(dim, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, src_pad, cache=None, offset: int = 0):
        y = y + self.drop(self.self_attn(self.norm1(y), causal=True,
                                         cache=None if cache is None else cache["self"], offset=offset))
        y = y + self.drop(self.cross_attn(self.norm2(y), memory=memory, pad_mask=src_pad,
                                          cache=None if cache is None else cache["cross"], offset=offset))
        return y + self.drop(self.ff(self.norm3(y)))


def _embedding(vocab_size: int, dim: int) -> nn.Embedding:
    embed = nn.Embedding(vocab_size, dim, padding_idx=PAD)
    nn.init.normal_(embed.weight, std=dim ** -0.5)
    with torch.no_grad():
        embed.weight[PAD].zero_()
    return embed


class TransformerSeq2Seq(nn.Module):
    """Pre-LN encoder-decoder over characters, with input, output and decoder embeddings tied. With tgt_vocab_size
    the decoder has its own (word-piece) vocabulary, tied between its input and output only."""

    def __init__(self, vocab_size: int, dim: int = 512, heads: int = 8, enc_layers: int = 6, dec_layers: int = 6,
                 ff: int = 2048, dropout: float = 0.1, max_len: int = 1024, tgt_vocab_size: int | None = None):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, dim=dim, heads=heads, enc_layers=enc_layers,
                           dec_layers=dec_layers, ff=ff, dropout=dropout, max_len=max_len)
        if tgt_vocab_size is not None:
            self.config["tgt_vocab_size"] = tgt_vocab_size
        self.embed = _embedding(vocab_size, dim)
        self.tgt_embed = None if tgt_vocab_size is None else _embedding(tgt_vocab_size, dim)
        self.register_buffer("positions", sinusoidal_positions(max_len, dim), persistent=False)
        self.scale = math.sqrt(dim)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(EncoderLayer(dim, heads, ff, dropout) for _ in range(enc_layers))
        self.decoder = nn.ModuleList(DecoderLayer(dim, heads, ff, dropout) for _ in range(dec_layers))
        self.enc_norm, self.dec_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)

    @property
    def target_embed(self) -> nn.Embedding:
        return self.embed if self.tgt_embed is None else self.tgt_embed

    def _embed(self, ids: torch.Tensor, offset: int = 0, table: nn.Embedding | None = None) -> torch.Tensor:
        table = self.embed if table is None else table
        return self.drop(table(ids) * self.scale + self.positions[offset:offset + ids.shape[1]])

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = src.eq(PAD)
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, pad)
        return self.enc_norm(x), pad

    def decode(self, dec_in, memory, src_pad, cache=None, offset: int = 0) -> torch.Tensor:
        y = self._embed(dec_in, offset, self.target_embed)
        for i, layer in enumerate(self.decoder):
            y = layer(y, memory, src_pad, None if cache is None else cache[i], offset=offset)
        return F.linear(self.dec_norm(y), self.target_embed.weight)

    def forward(self, src: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        memory, src_pad = self.encode(src)
        return self.decode(dec_in, memory, src_pad)

    @torch.no_grad()
    def greedy(self, src: torch.Tensor, max_ratio: float = 1.6, extra: int = 8,
               banned: torch.Tensor | None = None) -> torch.Tensor:
        memory, src_pad = self.encode(src)
        steps = min(int((~src_pad).sum(1).max().item() * max_ratio) + extra, self.config["max_len"])
        b, heads, hd = src.shape[0], self.config["heads"], self.config["dim"] // self.config["heads"]
        kv_dtype = torch.get_autocast_dtype("cuda") if (src.is_cuda and torch.is_autocast_enabled("cuda")) else memory.dtype
        cache = [
            {
                "self": {
                    "k": torch.empty((b, heads, steps, hd), dtype=kv_dtype, device=src.device),
                    "v": torch.empty((b, heads, steps, hd), dtype=kv_dtype, device=src.device),
                },
                "cross": {},
            }
            for _ in self.decoder
        ]
        token = torch.full((b, 1), BOS, dtype=torch.long, device=src.device)
        finished = torch.zeros(b, dtype=torch.bool, device=src.device)
        out = torch.full((b, steps), PAD, dtype=torch.long, device=src.device)
        stopped = steps
        for t in range(steps):
            logits = self.decode(token, memory, src_pad, cache, offset=t)[:, -1]
            if banned is not None:
                logits[:, banned] = float("-inf")
            nxt = logits.argmax(-1).masked_fill(finished, PAD)
            out[:, t] = nxt
            finished |= nxt.eq(EOS)
            if (t & 3) == 3 and finished.all():
                stopped = t + 1
                break
            token = nxt.unsqueeze(1)
        return out[:, :stopped]
