import math
import re

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from franco import text as T
from franco.decoding import beam_nbest, beam_search, score_targets
from franco.precision import amp_dtype
from franco.vocab import EOS, PAD, SPECIALS, CharVocab

_SPACE_BREAK = re.compile(r"(\s+)")


def _split(text: str, pattern: re.Pattern) -> tuple[list[str], list[str]]:
    pieces, seps = T.split_keep_separators(text, pattern)
    return pieces, seps + [""]


def _pack(pieces: list[str], seps: list[str], max_len: int) -> tuple[list[str], list[str]]:
    out_pieces, out_seps = [], []
    for piece, sep in zip(pieces, seps):
        if out_pieces and len(out_pieces[-1]) + len(out_seps[-1]) + len(piece) <= max_len:
            out_pieces[-1] += out_seps[-1] + piece
            out_seps[-1] = sep
        else:
            out_pieces.append(piece)
            out_seps.append(sep)
    return out_pieces, out_seps


def split_for_model(text: str, max_len: int) -> tuple[list[str], list[str]]:
    """Sentence pieces of at most max_len characters; seps[i] is the whitespace that followed pieces[i]."""
    out_pieces, out_seps = [], []
    for piece, sep in zip(*_split(text, T.SENTENCE_BREAK)):
        if len(piece) <= max_len:
            out_pieces.append(piece)
            out_seps.append(sep)
            continue
        sub_pieces, sub_seps = _pack(*_split(piece, T.COMMA_BREAK_SRC), max_len)
        sub_seps[-1] = sep
        for sub, sub_sep in zip(sub_pieces, sub_seps):
            words, word_seps = _pack(*_split(sub, _SPACE_BREAK), max_len) if len(sub) > max_len else ([sub], [""])
            word_seps[-1] = sub_sep
            for chunk, chunk_sep in zip(words, word_seps):
                while len(chunk) > max_len:
                    out_pieces.append(chunk[:max_len])
                    out_seps.append("")
                    chunk = chunk[max_len:]
                out_pieces.append(chunk)
                out_seps.append(chunk_sep)
    return out_pieces, out_seps


def mbr_choice(candidates: list[str], logprobs: list[float]) -> str:
    """The candidate with the lowest expected edit distance to the others under their renormalized probabilities."""
    top = max(logprobs)
    weights = [math.exp(lp - top) for lp in logprobs]
    risks = [sum(w * Levenshtein.distance(c, other) for other, w in zip(candidates, weights)) for c in candidates]
    return candidates[risks.index(min(risks))]


class Transliterator:
    """Runs one model, or an ensemble sharing a vocabulary, over pieces or whole multi-line records.
    With mbr=True the beam's final hypotheses are reranked by expected edit distance instead of score.
    With arabic_only=True Latin letters can never be emitted, so English words get transliterated.
    rerankers (right-to-left models, needs mbr) score every beam hypothesis; rerank_weight * their summed
    log-probability is added to the ensemble's before MBR. With rerank_sweep, outputs for several weights are kept in
    self.sweep_outputs from one decoding pass."""

    def __init__(self, models: list[torch.nn.Module], vocab: CharVocab, device: str = "cuda", beam: int = 1,
                 alpha: float = 0.0, max_len: int = 400, batch_tokens: int = 60_000, weights: list[float] | None = None,
                 mbr: bool = False, arabic_only: bool = False, rerankers: list[torch.nn.Module] | None = None,
                 rerank_weight: float = 0.5, rerank_sweep: list[float] | None = None):
        self.models = [m.eval() for m in models]
        self.vocab, self.device, self.beam, self.alpha, self.weights = vocab, device, beam, alpha, weights
        self.mbr, self.arabic_only = mbr, arabic_only
        self.rerankers = [m.eval() for m in rerankers or []]
        if self.rerankers and not mbr:
            raise ValueError("reranking needs mbr=True (it reranks the beam's final hypotheses)")
        self.rerank_weight, self.rerank_sweep = rerank_weight, rerank_sweep or []
        self.sweep_outputs: dict[float, list[str]] = {}
        self.max_len = max_len
        self.batch_tokens = batch_tokens // max(1, beam * len(models))
        latin = [i for i, ch in enumerate(vocab.itos) if i >= len(SPECIALS) and T.has_latin(ch)]
        self.banned = torch.tensor(latin, device=device) if arabic_only and latin else None

    def _decode(self, ids: list[int], unknown: str) -> str:
        text = self.vocab.decode(ids, unknown)
        return T.strip_latin(text) if self.arabic_only else text

    @torch.no_grad()
    def pieces(self, texts: list[str]) -> list[str]:
        outputs = [""] * len(texts)
        sweep = {w: [""] * len(texts) for w in self.rerank_sweep}

        def run(batch: list[int]) -> None:
            ids = [self.vocab.encode(texts[i]) for i in batch]
            src = np.full((len(batch), max(map(len, ids)) + 1), PAD, dtype=np.int64)
            for row, x in enumerate(ids):
                src[row, :len(x)] = x
                src[row, len(x)] = EOS
            src = torch.from_numpy(src).to(self.device)
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device.startswith("cuda")):
                if self.mbr:
                    hyps, scores, _ = beam_nbest(self.models, src, beam=self.beam, weights=self.weights,
                                                 banned=self.banned)
                    rerank = None
                    if self.rerankers:
                        rerank = sum(score_targets(m, src, hyps, reverse=True) for m in self.rerankers)
                        rerank = (rerank / len(self.rerankers)).masked_fill(scores.isinf(), 0.0)
                        sweep_scores = {w: (scores + w * rerank).tolist() for w in self.rerank_sweep}
                        scores = scores + self.rerank_weight * rerank
                    scores = scores.tolist()
                else:
                    hyps = beam_search(self.models, src, beam=self.beam, alpha=self.alpha, weights=self.weights,
                                       banned=self.banned)
            for row, i in enumerate(batch):
                unknown = self.vocab.unknown_chars(texts[i])
                if self.mbr:
                    candidates = [self._decode(h, unknown) for h in hyps[row * self.beam:(row + 1) * self.beam]]
                    outputs[i] = mbr_choice(candidates, scores[row])
                    if self.rerankers:
                        for w in self.rerank_sweep:
                            sweep[w][i] = mbr_choice(candidates, sweep_scores[w][row])
                else:
                    outputs[i] = self._decode(hyps[row], unknown)

        batch: list[int] = []
        for i in np.argsort([len(t) for t in texts], kind="stable"):
            if batch and (len(batch) + 1) * (len(texts[i]) + 1) > self.batch_tokens:
                run(batch)
                batch = []
            batch.append(int(i))
        if batch:
            run(batch)
        self._sweep_pieces = sweep
        return outputs

    def records(self, records: list[str]) -> list[str]:
        """Transliterates multi-line records, keeping line breaks, blank lines and edge whitespace."""
        layout, texts = [], []
        for record in records:
            lines = []
            for line in record.split("\n"):
                core = line.strip()
                if not core:
                    lines.append((line, "", [], []))
                    continue
                lead, trail = line[:len(line) - len(line.lstrip())], line[len(line.rstrip()):]
                pieces, seps = split_for_model(core, self.max_len)
                lines.append((lead, trail, list(range(len(texts), len(texts) + len(pieces))), seps))
                texts.extend(pieces)
            layout.append(lines)
        outputs = self.pieces(texts)

        def assemble(outs: list[str]) -> list[str]:
            return ["\n".join(lead + "".join(outs[i] + sep for i, sep in zip(idx, seps)) + trail
                              for lead, trail, idx, seps in lines) for lines in layout]

        self.sweep_outputs = {w: assemble(outs) for w, outs in self._sweep_pieces.items()} if self.rerankers else {}
        return assemble(outputs)
