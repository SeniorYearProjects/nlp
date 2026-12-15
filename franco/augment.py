"""Light synthetic Franco (Arabizi) noise augmentation for Phase 1 training robustness."""

import re

import numpy as np

from franco.vocab import UNK, CharVocab

_SWAP_KH = re.compile(r"kh", re.IGNORECASE)
_SWAP_5_IN_WORD = re.compile(r"(?<=[A-Za-z])5|5(?=[A-Za-z])")
_SWAP_GH = re.compile(r"gh", re.IGNORECASE)
_SWAP_8_IN_WORD = re.compile(r"(?<=[A-Za-z])8|8(?=[A-Za-z])")
_SWAP_SH = re.compile(r"sh", re.IGNORECASE)
_SWAP_OU = re.compile(r"ou", re.IGNORECASE)
_SWAP_OO = re.compile(r"oo", re.IGNORECASE)
_WORD_VOWEL = re.compile(r"(?<=[A-Za-z])[aeiouAEIOU](?=[A-Za-z])")
_DOUBLE_VOWEL = re.compile(r"([aeouAEOU])\1")
_ASCII_WORD = re.compile(r"[A-Za-z]+")


def _match_case(template: str, target: str) -> str:
    if template.isupper():
        return target.upper()
    if template[0].isupper():
        return target[0].upper() + target[1:]
    return target


def _sub_prob(pattern: re.Pattern, repl, text: str, rng: np.random.Generator, p: float) -> str:
    def fn(m: re.Match) -> str:
        if rng.random() < p:
            return repl(m) if callable(repl) else repl
        return m.group(0)

    return pattern.sub(fn, text)


def augment_franco_text(text: str, rng: np.random.Generator) -> str:
    """Applies light, realistic Egyptian Arabizi variations (spelling swaps, vowel doubling, casing jitter)
    without touching standalone numbers or punctuation."""
    out = text

    # 1. Minor Arabizi consonant/vowel digraph swaps (never touches standalone numbers like 2024 or 50).
    if rng.random() < 0.65:
        if rng.random() < 0.5:
            out = _sub_prob(_SWAP_KH, "5", out, rng, 0.45)
        else:
            out = _sub_prob(_SWAP_5_IN_WORD, "kh", out, rng, 0.45)
        if rng.random() < 0.4:
            out = _sub_prob(_SWAP_SH, lambda m: _match_case(m.group(0), "ch"), out, rng, 0.4)
        if rng.random() < 0.4:
            if rng.random() < 0.5:
                out = _sub_prob(_SWAP_OU, lambda m: _match_case(m.group(0), "oo"), out, rng, 0.45)
            else:
                out = _sub_prob(_SWAP_OO, lambda m: _match_case(m.group(0), "ou"), out, rng, 0.45)
        if rng.random() < 0.4:
            if rng.random() < 0.5:
                out = _sub_prob(_SWAP_GH, "8", out, rng, 0.4)
            else:
                out = _sub_prob(_SWAP_8_IN_WORD, "gh", out, rng, 0.4)

    # 2. Light vowel doubling / deduplication (informal Franco elongation like "keda" <-> "kedaa").
    if rng.random() < 0.45:
        if rng.random() < 0.65:
            out = _sub_prob(_WORD_VOWEL, lambda m: m.group(0) * 2, out, rng, 0.1)
        else:
            out = _sub_prob(_DOUBLE_VOWEL, lambda m: m.group(1), out, rng, 0.3)

    # 3. Casing jitter (all-lower, word/segment ALL-CAPS, or light random letter case flips).
    if rng.random() < 0.65:
        mode = float(rng.random())
        if mode < 0.5:
            out = out.lower()
        elif mode < 0.75:
            out = _sub_prob(_ASCII_WORD, lambda m: m.group(0).upper(), out, rng, 0.3)
        else:
            chars = list(out)
            for idx, ch in enumerate(chars):
                if ch.isascii() and ch.isalpha() and rng.random() < 0.08:
                    chars[idx] = ch.swapcase()
            out = "".join(chars)

    return out


class FrancoAugmentor:
    """Applies light synthetic Franco noise directly to encoded source token arrays during training."""

    def __init__(self, vocab: CharVocab, prob: float = 0.15, max_len: int = 1024):
        self.vocab = vocab
        self.prob = prob
        self.max_len = max_len

    def __call__(self, src_ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.prob <= 0.0 or rng.random() >= self.prob:
            return src_ids
        if len(src_ids) < 3 or np.any(src_ids == UNK):
            return src_ids
        text = self.vocab.decode(src_ids)
        aug = augment_franco_text(text, rng)
        if aug == text or not aug:
            return src_ids
        cap = min(self.max_len - 1, len(src_ids) + 16)
        if len(aug) > cap:
            return src_ids
        enc = self.vocab.encode(aug)
        if np.any(enc == UNK):
            return src_ids
        return enc
