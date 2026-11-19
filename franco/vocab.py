import json
from collections import Counter
from collections.abc import Iterable

import numpy as np

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


class CharVocab:
    """One character vocabulary shared by Franco input and Arabic output, so embeddings can be tied."""

    def __init__(self, chars: list[str]):
        self.itos = SPECIALS + chars
        self._lut = np.full(0x110000, UNK, dtype=np.uint16)
        for i, ch in enumerate(chars, start=len(SPECIALS)):
            self._lut[ord(ch)] = i

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 20) -> "CharVocab":
        counts = Counter()
        for text in texts:
            counts.update(text)
        return cls(sorted(ch for ch, n in counts.items() if n >= min_count))

    def encode_many(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Returns concatenated ids and per-text lengths."""
        lengths = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
        codepoints = np.frombuffer("".join(texts).encode("utf-32-le", errors="replace"), dtype=np.uint32)
        return self._lut[codepoints], lengths

    def encode(self, text: str) -> np.ndarray:
        return self.encode_many([text])[0]

    def unknown_chars(self, text: str) -> str:
        return "".join(ch for ch in text if self._lut[ord(ch)] == UNK)

    def decode(self, ids: Iterable[int], unknown: str = "") -> str:
        """`unknown` holds the source's out-of-vocabulary characters, put back in order for each <unk> emitted."""
        out, pending = [], iter(unknown)
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
            elif i == UNK:
                out.append(next(pending, ""))
        return "".join(out)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.itos[len(SPECIALS):], fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharVocab":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))
