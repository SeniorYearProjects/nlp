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


class PieceVocab:
    """SentencePiece target vocabulary for word-piece decoders; its ids 0-3 are the same specials as CharVocab's."""

    def __init__(self, path: str):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=path)
        self.itos = [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
        if [self.sp.pad_id(), self.sp.bos_id(), self.sp.eos_id(), self.sp.unk_id()] != [PAD, BOS, EOS, UNK]:
            raise ValueError(f"{path}: special ids must be pad=0 bos=1 eos=2 unk=3")

    def __len__(self) -> int:
        return len(self.itos)

    def encode_many(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encoded = self.sp.encode(texts, num_threads=0)
        lengths = np.fromiter((len(ids) for ids in encoded), dtype=np.int64, count=len(encoded))
        return np.fromiter((i for ids in encoded for i in ids), dtype=np.uint16, count=int(lengths.sum())), lengths

    def decode(self, ids: Iterable[int], unknown: str = "") -> str:
        out = []
        for i in ids:
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(int(i))
        return self.sp.decode(out)
