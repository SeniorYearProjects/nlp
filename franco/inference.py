import math
import re

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from franco import text as T
from franco.decoding import beam_nbest, beam_search, score_targets
from franco.models import ConformerSeq2Seq
from franco.precision import amp_dtype
from franco.vocab import EOS, PAD, SPECIALS, CharVocab, PieceVocab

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


def split_for_model(text: str, max_len: int, pack_lines: bool = False) -> tuple[list[str], list[str]]:
    """Sentence pieces of at most max_len characters; seps[i] is the whitespace that followed pieces[i].
    With pack_lines=True, consecutive pieces within a line are packed up to max_len characters."""
    if pack_lines and len(text) <= max_len:
        return [text], [""]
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
    return _pack(out_pieces, out_seps, max_len) if pack_lines else (out_pieces, out_seps)


def mbr_choice(candidates: list[str], logprobs: list[float], temp: float = 1.0) -> str:
    """The candidate with the lowest expected edit distance to the others under their renormalized probabilities."""
    top = max(logprobs)
    return mbr_weighted(candidates, [math.exp((lp - top) / temp) for lp in logprobs])


def mbr_weighted(candidates: list[str], weights: list[float]) -> str:
    risks = [sum(w * Levenshtein.distance(c, other) for other, w in zip(candidates, weights) if w) for c in candidates]
    return candidates[risks.index(min(risks))]


def pooled_choice(nbests: list[tuple[list[str], list[float]]], system_weights: list[float]) -> str:
    """MBR over the union of several systems' n-best lists: each system's hypotheses get its weight times their
    probabilities renormalized within that system, and identical strings add up."""
    pool: dict[str, float] = {}
    for (candidates, logprobs), weight in zip(nbests, system_weights):
        finite = [lp for lp in logprobs if lp > float("-inf")]
        if not finite:
            continue
        top = max(finite)
        probs = [math.exp(lp - top) if lp > float("-inf") else 0.0 for lp in logprobs]
        total = sum(probs)
        for c, p in zip(candidates, probs):
            pool[c] = pool.get(c, 0.0) + weight * p / total
    candidates = list(pool)
    return mbr_weighted(candidates, [pool[c] for c in candidates]) if candidates else ""


def layout_records(records: list[str], max_len: int, pack_lines: bool = False) -> tuple[list, list[str]]:
    """Model-sized pieces of multi-line records, plus what assemble_records needs to put outputs back in place."""
    layout, texts = [], []
    for record in records:
        lines = []
        for line in record.split("\n"):
            core = line.strip()
            if not core:
                lines.append((line, "", [], []))
                continue
            lead, trail = line[:len(line) - len(line.lstrip())], line[len(line.rstrip()):]
            pieces, seps = split_for_model(core, max_len, pack_lines=pack_lines)
            lines.append((lead, trail, list(range(len(texts), len(texts) + len(pieces))), seps))
            texts.extend(pieces)
        layout.append(lines)
    return layout, texts


def assemble_records(layout: list, outs: list[str]) -> list[str]:
    """Keeps line breaks, blank lines and edge whitespace of the records layout_records split."""
    return ["\n".join(lead + "".join(outs[i] + sep for i, sep in zip(idx, seps)) + trail
                      for lead, trail, idx, seps in lines) for lines in layout]


class Transliterator:
    """Runs one model, or an ensemble sharing a vocabulary, over pieces or whole multi-line records.
    With mbr=True the beam's final hypotheses are reranked by expected edit distance instead of score.
    With arabic_only=True Latin letters can never be emitted, so English words get transliterated.
    rerankers (right-to-left models, needs mbr) score every beam hypothesis; rerank_weight * their summed
    log-probability is added to the ensemble's before MBR. With rerank_sweep, outputs for several weights are kept in
    self.sweep_outputs from one decoding pass. tgt_vocab is the models' word-piece target vocabulary, if they have
    one. With keep_nbest (needs mbr) every piece's candidates and scores are kept in self.nbest."""

    def __init__(self, models: list[torch.nn.Module], vocab: CharVocab, device: str = "cuda", beam: int = 1,
                 alpha: float = 0.0, max_len: int = 400, batch_tokens: int = 60_000, weights: list[float] | None = None,
                 mbr: bool = False, mbr_temp: float = 1.0, prob_avg: bool = False, pack_lines: bool = False,
                 arabic_only: bool = False, rerankers: list[torch.nn.Module] | None = None,
                 rerank_weight: float = 0.5, rerank_sweep: list[float] | None = None,
                 tgt_vocab: PieceVocab | None = None, keep_nbest: bool = False):
        self.models = [m.eval() for m in models]
        self.vocab, self.device, self.beam, self.alpha, self.weights = vocab, device, beam, alpha, weights
        self.tgt = tgt_vocab or vocab
        if keep_nbest and not mbr:
            raise ValueError("keep_nbest needs mbr=True")
        self.keep_nbest = keep_nbest
        self.nbest: list[tuple[list[str], list[float]]] = []
        self.mbr, self.mbr_temp, self.prob_avg, self.pack_lines, self.arabic_only = mbr, mbr_temp, prob_avg, pack_lines, arabic_only
        self.rerankers = [m.eval() for m in rerankers or []]
        if self.rerankers and not mbr:
            raise ValueError("reranking needs mbr=True (it reranks the beam's final hypotheses)")
        self.rerank_weight, self.rerank_sweep = rerank_weight, rerank_sweep or []
        self.sweep_outputs: dict[float, list[str]] = {}
        self.max_len = max_len
        self.batch_tokens = batch_tokens // max(1, beam * len(models))
        latin = [i for i, ch in enumerate(self.tgt.itos) if i >= len(SPECIALS) and T.has_latin(ch)]
        self.banned = torch.tensor(latin, device=device) if arabic_only and latin else None

    def _decode(self, ids: list[int], unknown: str) -> str:
        text = self.tgt.decode(ids, unknown)
        return T.strip_latin(text) if self.arabic_only else text

    @torch.no_grad()
    def pieces(self, texts: list[str]) -> list[str]:
        outputs = [""] * len(texts)
        sweep = {w: [""] * len(texts) for w in self.rerank_sweep}
        self.nbest = [([], []) for _ in texts] if self.keep_nbest else []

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
                                                 banned=self.banned, prob_avg=self.prob_avg)
                    rerank = None
                    if self.rerankers:
                        rerank = sum(score_targets(m, src, hyps, reverse=True) for m in self.rerankers)
                        rerank = (rerank / len(self.rerankers)).masked_fill(scores.isinf(), 0.0)
                        sweep_scores = {w: (scores + w * rerank).tolist() for w in self.rerank_sweep}
                        scores = scores + self.rerank_weight * rerank
                    scores = scores.tolist()
                elif self.beam == 1 and len(self.models) == 1 and isinstance(self.models[0], ConformerSeq2Seq):
                    hyps = self.models[0].greedy(src, banned=self.banned).cpu().tolist()
                else:
                    hyps = beam_search(self.models, src, beam=self.beam, alpha=self.alpha, weights=self.weights,
                                       banned=self.banned, prob_avg=self.prob_avg)
            for row, i in enumerate(batch):
                unknown = self.vocab.unknown_chars(texts[i])
                if self.mbr:
                    candidates = [self._decode(h, unknown) for h in hyps[row * self.beam:(row + 1) * self.beam]]
                    outputs[i] = mbr_choice(candidates, scores[row], temp=self.mbr_temp)
                    if self.keep_nbest:
                        self.nbest[i] = (candidates, scores[row])
                    if self.rerankers:
                        for w in self.rerank_sweep:
                            sweep[w][i] = mbr_choice(candidates, sweep_scores[w][row], temp=self.mbr_temp)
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
        layout, texts = layout_records(records, self.max_len, pack_lines=self.pack_lines)
        outputs = self.pieces(texts)
        self.sweep_outputs = ({w: assemble_records(layout, outs) for w, outs in self._sweep_pieces.items()}
                              if self.rerankers else {})
        return assemble_records(layout, outputs)
