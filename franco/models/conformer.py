import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from franco.vocab import BOS, EOS, PAD


_HAS_RMS_NORM = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_RMS_NORM:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


def rope_tables(max_len: int, head_dim: int, base: float = 10000.0,
                device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    t = x.shape[2]
    if offset + t > cos.shape[0]:
        cos, sin = rope_tables(offset + t, x.shape[-1], device=x.device)
    c = cos[offset:offset + t]
    s = sin[offset:offset + t]
    if c.dtype != x.dtype:
        c = c.to(dtype=x.dtype)
        s = s.to(dtype=x.dtype)
    c = c[None, None, :, :]
    s = s[None, None, :, :]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class RoPEAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, qk_norm: bool = False):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def _split_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        k, v = x.view(b, t, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, cos, sin, memory=None, pad_mask=None, causal=False, cache=None, offset: int = 0):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
        q = apply_rope(q, cos, sin, offset=offset)
        if memory is None:
            k, v = self._split_kv(self.kv(x))
            if self.qk_norm:
                k = self.k_norm(k)
            k = apply_rope(k, cos, sin, offset=offset)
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
            if self.qk_norm:
                k = self.k_norm(k)
            k = apply_rope(k, cos, sin, offset=0)
            if cache is not None:
                cache["k"], cache["v"] = k, v
        mask = None if pad_mask is None else ~pad_mask[:, None, None, :]
        if k.shape[0] != b:
            # Cross-attention with shared encoder KV across beam hypotheses: memory/k/v have batch n, x/q have n * beam.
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


class DepthwiseConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.pw = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(h)
        h = self.pw(self.drop(h)).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return h


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class ConformerEncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, dropout: float, conv_kernel: int | None, qk_norm: bool):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = RoPEAttention(dim, heads, dropout, qk_norm=qk_norm)
        self.conv = DepthwiseConvModule(dim, conv_kernel, dropout) if conv_kernel else None
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask, cos, sin):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, pad_mask=pad_mask))
        if self.conv is not None:
            x = x + self.drop(self.conv(x, pad_mask))
        return x + self.drop(self.ff(self.norm2(x)))


class ConformerDecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ff: int, dropout: float, qk_norm: bool):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.norm3 = RMSNorm(dim)
        self.self_attn = RoPEAttention(dim, heads, dropout, qk_norm=qk_norm)
        self.cross_attn = RoPEAttention(dim, heads, dropout, qk_norm=qk_norm)
        self.ff = SwiGLU(dim, ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, src_pad, cos, sin, cache=None, offset: int = 0):
        y = y + self.drop(self.self_attn(self.norm1(y), cos, sin, causal=True,
                                         cache=None if cache is None else cache["self"], offset=offset))
        y = y + self.drop(self.cross_attn(self.norm2(y), cos, sin, memory=memory, pad_mask=src_pad,
                                          cache=None if cache is None else cache["cross"], offset=offset))
        return y + self.drop(self.ff(self.norm3(y)))


class ConformerSeq2Seq(nn.Module):
    """Pre-RMSNorm Conformer encoder-decoder with RoPE, SwiGLU, depthwise Conv in lower encoder layers, and untied LM head."""

    def __init__(self, vocab_size: int, dim: int = 768, heads: int = 12, enc_layers: int = 12, dec_layers: int = 4,
                 ff: int = 2048, dropout: float = 0.1, conv_kernel: int = 7, conv_layers: int = 6,
                 qk_norm: bool = False, max_len: int = 1024):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, dim=dim, heads=heads, enc_layers=enc_layers,
                           dec_layers=dec_layers, ff=ff, dropout=dropout, conv_kernel=conv_kernel,
                           conv_layers=conv_layers, qk_norm=qk_norm, max_len=max_len)
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, std=dim ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        self.scale = math.sqrt(dim)
        self.drop = nn.Dropout(dropout)
        cos, sin = rope_tables(max_len, dim // heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.encoder = nn.ModuleList(
            ConformerEncoderLayer(dim, heads, ff, dropout, conv_kernel if i < conv_layers else None, qk_norm)
            for i in range(enc_layers)
        )
        self.decoder = nn.ModuleList(
            ConformerDecoderLayer(dim, heads, ff, dropout, qk_norm) for _ in range(dec_layers)
        )
        self.enc_norm = RMSNorm(dim)
        self.dec_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def _rope(self, x: torch.Tensor, needed: int) -> tuple[torch.Tensor, torch.Tensor]:
        if needed > self.rope_cos.shape[0]:
            cos, sin = rope_tables(needed, self.config["dim"] // self.config["heads"], device=self.rope_cos.device)
            self.rope_cos = cos
            self.rope_sin = sin
            self._rope_cache = None
        dtype = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
        if dtype == self.rope_cos.dtype:
            return self.rope_cos, self.rope_sin
        cached = getattr(self, "_rope_cache", None)
        if cached is None or cached[0] != dtype or cached[1].device != self.rope_cos.device:
            cached = (dtype, self.rope_cos.to(dtype=dtype), self.rope_sin.to(dtype=dtype))
            self._rope_cache = cached
        return cached[1], cached[2]

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = src.eq(PAD)
        x = self.drop(self.embed(src) * self.scale)
        cos, sin = self._rope(x, src.shape[1])
        for layer in self.encoder:
            x = layer(x, pad, cos, sin)
        return self.enc_norm(x), pad

    def decode(self, dec_in, memory, src_pad, cache=None, offset: int = 0) -> torch.Tensor:
        y = self.drop(self.embed(dec_in) * self.scale)
        cos, sin = self._rope(y, max(offset + dec_in.shape[1], memory.shape[1]))
        for i, layer in enumerate(self.decoder):
            y = layer(y, memory, src_pad, cos, sin, None if cache is None else cache[i], offset=offset)
        return self.lm_head(self.dec_norm(y))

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
