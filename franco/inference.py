from collections.abc import Callable
import math
import re

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from franco import text as T
from franco.decoding import beam_nbest, beam_search, greedy_with_stats, score_targets
from franco.models import ConformerSeq2Seq
from franco.precision import amp_dtype
from franco.vocab import BOS, EOS, PAD, SPECIALS, UNK, CharVocab, PieceVocab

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


def mbr_choice(candidates: list[str], logprobs: list[float], temp: float = 1.0,
               canonicalize: Callable[[str], str] | None = None) -> str:
    """The candidate with the lowest expected edit distance to the others under their renormalized probabilities.
    When `canonicalize` is provided, candidates are canonicalized first (e.g. Arabic digits/punctuation) and identical
    strings merge their posterior weights so MBR directly optimizes the post-processed metric."""
    if canonicalize is not None:
        candidates = [canonicalize(c) for c in candidates]
    finite = [lp for lp in logprobs if lp > float("-inf")]
    if not finite:
        return candidates[0] if candidates else ""
    top = max(finite)
    pool: dict[str, float] = {}
    for c, lp in zip(candidates, logprobs):
        w = math.exp((lp - top) / temp) if lp > float("-inf") else 0.0
        pool[c] = pool.get(c, 0.0) + w
    uniq = list(pool)
    return mbr_weighted(uniq, [pool[c] for c in uniq])


def mbr_weighted(candidates: list[str], weights: list[float]) -> str:
    risks = [sum(w * Levenshtein.distance(c, other) for other, w in zip(candidates, weights) if w) for c in candidates]
    return candidates[risks.index(min(risks))]


def pooled_choice(nbests: list[tuple[list[str], list[float]]], system_weights: list[float],
                  temp: float = 1.0, canonicalize: Callable[[str], str] | None = None) -> str:
    """MBR over the union of several systems' n-best lists: each system's hypotheses get its weight times their
    probabilities renormalized within that system, and identical strings add up."""
    pool: dict[str, float] = {}
    for (candidates, logprobs), weight in zip(nbests, system_weights):
        finite = [lp for lp in logprobs if lp > float("-inf")]
        if not finite:
            continue
        top = max(finite)
        probs = [math.exp((lp - top) / temp) if lp > float("-inf") else 0.0 for lp in logprobs]
        total = sum(probs)
        for c, p in zip(candidates, probs):
            key = canonicalize(c) if canonicalize is not None else c
            pool[key] = pool.get(key, 0.0) + weight * p / total
    candidates = list(pool)
    return mbr_weighted(candidates, [pool[c] for c in candidates]) if candidates else ""


def layout_records(records: list[str], max_len: int, pack_lines: bool = False) -> tuple[list, list[str]]:
    """Model-sized pieces of multi-line records, plus what assemble_records needs to put outputs back in place."""
    layout, texts = [], []
    for record in records:
        lines = []
        for line in record.split("\n"):
            core = T.nfc(line.strip())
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


def build_vocab_map(primary: CharVocab, secondary: CharVocab, device: str) -> torch.Tensor:
    """Map each token id in `primary` to its matching id in `secondary` (UNK for primary-only rare chars)."""
    sec_stoi = {ch: i for i, ch in enumerate(secondary.itos)}
    mapping = [PAD, BOS, EOS, UNK]
    for ch in primary.itos[len(SPECIALS):]:
        mapping.append(sec_stoi.get(ch, UNK))
    return torch.tensor(mapping, dtype=torch.long, device=device)


class Transliterator:
    """Runs one model, or an ensemble sharing a vocabulary, over pieces or whole multi-line records.
    With mbr=True the beam's final hypotheses are reranked by expected edit distance instead of score.
    With mbr_length_norm=True and alpha > 0, beam scores are GNMT-length-normalized before MBR weighting.
    With mbr_canonicalize, MBR compares canonicalized strings (e.g. Arabic digits/punct) and merges duplicates.
    With arabic_only=True Latin letters can never be emitted, so English words get transliterated.
    With hybrid_beam=True (and beam > 1), pieces are decoded with fast greedy first and only repetition-loop or
    highest-uncertainty pieces (hybrid_frac) are re-decoded with full beam search.
    rerankers (right-to-left models, needs mbr) score every beam hypothesis; rerank_weight * their summed
    log-probability is added to the ensemble's before MBR. With rerank_sweep, outputs for several weights are kept in
    self.sweep_outputs from one decoding pass. tgt_vocab is the models' word-piece target vocabulary, if they have
    one. With keep_nbest (needs mbr) every piece's candidates and scores are kept in self.nbest."""

    def __init__(self, models: list[torch.nn.Module], vocab: CharVocab, device: str = "cuda", beam: int = 1,
                 alpha: float = 0.0, max_len: int = 400, batch_tokens: int = 60_000, weights: list[float] | None = None,
                 mbr: bool = False, mbr_temp: float = 1.0, mbr_length_norm: bool = False,
                 mbr_canonicalize: Callable[[str], str] | None = None, prob_avg: bool = False,
                 pack_lines: bool = False, arabic_only: bool = False,
                 hybrid_beam: bool = False, hybrid_frac: float = 0.15, hybrid_rep_run: int = 10,
                 aux_models: list[torch.nn.Module] | None = None, aux_vocab: CharVocab | None = None,
                 aux_weights: list[float] | None = None, aux_max_len: int = 0,
                 rerankers: list[torch.nn.Module] | None = None,
                 rerank_weight: float = 0.5, rerank_sweep: list[float] | None = None,
                 tgt_vocab: PieceVocab | None = None, keep_nbest: bool = False):
        self.models = [m.eval() for m in models]
        self.vocab, self.device, self.beam, self.alpha, self.weights = vocab, device, beam, alpha, weights
        self.tgt = tgt_vocab or vocab
        if keep_nbest and not mbr:
            raise ValueError("keep_nbest needs mbr=True")
        self.keep_nbest = keep_nbest
        self.nbest: list[tuple[list[str], list[float]]] = []
        self.nbest_lengths: list[list[int]] = []
        self.mbr, self.mbr_temp, self.mbr_length_norm = mbr, mbr_temp, mbr_length_norm
        self.mbr_canonicalize = mbr_canonicalize
        self.prob_avg, self.pack_lines, self.arabic_only = prob_avg, pack_lines, arabic_only
        self.hybrid_beam, self.hybrid_frac, self.hybrid_rep_run = hybrid_beam, hybrid_frac, hybrid_rep_run
        self.hybrid_redecoded = 0
        self.aux_models = [m.eval() for m in aux_models or []]
        self.aux_vocab = aux_vocab
        self.aux_max_len = aux_max_len
        if self.aux_models:
            if aux_vocab is None:
                raise ValueError("aux_models requires aux_vocab")
            if tgt_vocab is not None:
                raise ValueError("aux_models requires character-level target vocab")
            self.aux_map = None if vocab.itos == aux_vocab.itos else build_vocab_map(vocab, aux_vocab, device)
            prim_w = list(weights) if weights is not None else [1.0] * len(self.models)
            aux_w = list(aux_weights) if aux_weights is not None else [1.0] * len(self.aux_models)
            self.all_models = self.models + self.aux_models
            self.all_weights: list[float] | None = prim_w + aux_w
            self.all_maps: list[torch.Tensor | None] | None = ([None] * len(self.models)
                                                               + [self.aux_map] * len(self.aux_models))
        else:
            self.aux_map = None
            self.all_models = self.models
            self.all_weights = weights
            self.all_maps = None
        self.rerankers = [m.eval() for m in rerankers or []]
        if self.rerankers and not mbr:
            raise ValueError("reranking needs mbr=True (it reranks the beam's final hypotheses)")
        self.rerank_weight, self.rerank_sweep = rerank_weight, rerank_sweep or []
        self.sweep_outputs: dict[float, list[str]] = {}
        self.max_len = max_len
        self.raw_batch_tokens = batch_tokens
        self.batch_tokens = batch_tokens // max(1, beam * len(self.all_models))
        latin = [i for i, ch in enumerate(self.tgt.itos) if i >= len(SPECIALS) and T.has_latin(ch)]
        self.banned = torch.tensor(latin, device=device) if arabic_only and latin else None

    def _decode(self, ids: list[int], unknown: str) -> str:
        text = self.tgt.decode(ids, unknown)
        return T.strip_latin(text) if self.arabic_only else text

    def _encode_batch(self, texts: list[str], batch: list[int], vocab: CharVocab | None = None) -> torch.Tensor:
        voc = self.vocab if vocab is None else vocab
        ids = [voc.encode(texts[i]) for i in batch]
        src = np.full((len(batch), max(map(len, ids)) + 1), PAD, dtype=np.int64)
        for row, x in enumerate(ids):
            src[row, :len(x)] = x
            src[row, len(x)] = EOS
        return torch.from_numpy(src).to(self.device)

    def _batch_models(self, texts: list[str], batch: list[int]):
        src_prim = self._encode_batch(texts, batch, self.vocab)
        use_aux = bool(self.aux_models) and (self.aux_max_len <= 0
                                             or max(len(texts[i]) for i in batch) <= self.aux_max_len)
        if not use_aux:
            return self.models, src_prim, src_prim, self.weights, None
        src_aux = src_prim if self.aux_map is None else self._encode_batch(texts, batch, self.aux_vocab)
        srcs = [src_prim] * len(self.models) + [src_aux] * len(self.aux_models)
        return self.all_models, srcs, src_prim, self.all_weights, self.all_maps

    @staticmethod
    def _iter_batches(texts: list[str], indices: list[int], token_budget: int, split_len: int = 0):
        groups = ([[i for i in indices if len(texts[i]) <= split_len],
                   [i for i in indices if len(texts[i]) > split_len]]
                  if split_len > 0 else [indices])
        for group in groups:
            batch: list[int] = []
            for idx in sorted(group, key=lambda i: len(texts[i])):
                if batch and (len(batch) + 1) * (len(texts[idx]) + 1) > token_budget:
                    yield batch
                    batch = []
                batch.append(idx)
            if batch:
                yield batch

    @torch.no_grad()
    def pieces(self, texts: list[str]) -> list[str]:
        norm_texts = [T.nfc(t) for t in texts]
        unique_texts: list[str] = []
        index_of: dict[str, int] = {}
        backref: list[int] = []
        for t in norm_texts:
            uid = index_of.get(t)
            if uid is None:
                uid = len(unique_texts)
                index_of[t] = uid
                unique_texts.append(t)
            backref.append(uid)

        n_uniq = len(unique_texts)
        u_outputs = [""] * n_uniq
        u_sweep = {w: [""] * n_uniq for w in self.rerank_sweep}
        u_nbest: list[tuple[list[str], list[float]]] = [([], []) for _ in range(n_uniq)] if self.keep_nbest else []
        u_lengths: list[list[int]] = [[] for _ in range(n_uniq)] if self.keep_nbest else []

        def run_beam(batch: list[int]) -> None:
            models_b, src_b, src_prim, weights_b, vmaps_b = self._batch_models(unique_texts, batch)
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device.startswith("cuda")):
                if self.mbr:
                    hyps, scores, lengths = beam_nbest(models_b, src_b, beam=self.beam, weights=weights_b,
                                                       banned=self.banned, prob_avg=self.prob_avg, vocab_maps=vmaps_b)
                    if self.rerankers:
                        rerank = sum(score_targets(m, src_prim, hyps, reverse=True) for m in self.rerankers)
                        rerank = (rerank / len(self.rerankers)).masked_fill(scores.isinf(), 0.0)
                        sweep_scores = {w: (scores + w * rerank).tolist() for w in self.rerank_sweep}
                        scores = scores + self.rerank_weight * rerank
                    if self.mbr_length_norm and self.alpha > 0.0:
                        norm = ((5.0 + lengths.float()) / 6.0) ** self.alpha
                        mbr_scores = (scores / norm).tolist()
                        if self.rerankers:
                            sweep_scores = {
                                w: ((torch.tensor(s, device=lengths.device) / norm).tolist())
                                for w, s in sweep_scores.items()
                            }
                    else:
                        mbr_scores = scores.tolist()
                    raw_scores = scores.tolist()
                    raw_lengths = lengths.tolist()
                elif self.beam == 1 and len(models_b) == 1 and isinstance(models_b[0], ConformerSeq2Seq):
                    hyps = models_b[0].greedy(src_prim, banned=self.banned).cpu().tolist()
                else:
                    hyps = beam_search(models_b, src_b, beam=self.beam, alpha=self.alpha, weights=weights_b,
                                       banned=self.banned, prob_avg=self.prob_avg, vocab_maps=vmaps_b)
            for row, i in enumerate(batch):
                unknown = self.vocab.unknown_chars(unique_texts[i])
                if self.mbr:
                    candidates = [self._decode(h, unknown) for h in hyps[row * self.beam:(row + 1) * self.beam]]
                    u_outputs[i] = mbr_choice(candidates, mbr_scores[row], temp=self.mbr_temp,
                                              canonicalize=self.mbr_canonicalize)
                    if self.keep_nbest:
                        u_nbest[i] = (candidates, raw_scores[row])
                        u_lengths[i] = raw_lengths[row]
                    if self.rerankers:
                        for w in self.rerank_sweep:
                            u_sweep[w][i] = mbr_choice(candidates, sweep_scores[w][row], temp=self.mbr_temp,
                                                       canonicalize=self.mbr_canonicalize)
                else:
                    u_outputs[i] = self._decode(hyps[row], unknown)

        split_len = self.aux_max_len if self.aux_models else 0
        if self.hybrid_beam and self.beam > 1 and not self.keep_nbest and not self.rerankers and n_uniq > 0:
            greedy_budget = self.raw_batch_tokens // max(1, len(self.all_models))
            stats: list[dict] = [{} for _ in range(n_uniq)]
            for batch in self._iter_batches(unique_texts, list(range(n_uniq)), greedy_budget, split_len=split_len):
                models_b, src_b, _, weights_b, vmaps_b = self._batch_models(unique_texts, batch)
                with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device.startswith("cuda")):
                    g_hyps, g_stats = greedy_with_stats(models_b, src_b, weights=weights_b, banned=self.banned,
                                                        prob_avg=self.prob_avg, vocab_maps=vmaps_b)
                for row, i in enumerate(batch):
                    u_outputs[i] = self._decode(g_hyps[row], self.vocab.unknown_chars(unique_texts[i]))
                    stats[i] = g_stats[row]
            must_beam = {i for i, st in enumerate(stats)
                         if st["hit_limit"] or st["max_run"] >= self.hybrid_rep_run}
            target_k = int(math.ceil(n_uniq * max(0.0, min(1.0, self.hybrid_frac))))
            if len(must_beam) < target_k:
                remaining = [i for i in range(n_uniq) if i not in must_beam]
                remaining.sort(
                    key=lambda i: (stats[i]["disagree"] / max(1, len(unique_texts[i])), stats[i]["avg_nll"]),
                    reverse=True,
                )
                must_beam.update(remaining[:target_k - len(must_beam)])
            flagged = sorted(must_beam)
            self.hybrid_redecoded = len(flagged)
            for batch in self._iter_batches(unique_texts, flagged, self.batch_tokens, split_len=split_len):
                run_beam(batch)
        else:
            self.hybrid_redecoded = 0
            for batch in self._iter_batches(unique_texts, list(range(n_uniq)), self.batch_tokens, split_len=split_len):
                run_beam(batch)

        self.nbest = [u_nbest[u] for u in backref] if self.keep_nbest else []
        self.nbest_lengths = [u_lengths[u] for u in backref] if self.keep_nbest else []
        self._sweep_pieces = {w: [u_sweep[w][u] for u in backref] for w in self.rerank_sweep}
        return [u_outputs[u] for u in backref]

    def records(self, records: list[str]) -> list[str]:
        """Transliterates multi-line records, keeping line breaks, blank lines and edge whitespace."""
        layout, texts = layout_records(records, self.max_len, pack_lines=self.pack_lines)
        outputs = self.pieces(texts)
        self.sweep_outputs = ({w: assemble_records(layout, outs) for w, outs in self._sweep_pieces.items()}
                              if self.rerankers else {})
        return assemble_records(layout, outputs)
