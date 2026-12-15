import math
import re

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from franco import text as T
from franco.decoding import VocabMap, beam_nbest, beam_search, score_targets
from franco.models import ConformerSeq2Seq
from franco.precision import amp_dtype
from franco.vocab import EOS, PAD, SPECIALS, CharVocab, PieceVocab

_SPACE_BREAK = re.compile(r"(\s+)")


def _split(text: str, pattern: re.Pattern) -> tuple[list[str], list[str]]:
    pieces, seps = T.split_keep_separators(text, pattern)
    return pieces, seps + [""]


def _pack(pieces: list[str], seps: list[str], max_len: int,
          first_max_len: int | None = None) -> tuple[list[str], list[str]]:
    out_pieces, out_seps = [], []
    for piece, sep in zip(pieces, seps):
        cap = first_max_len if (first_max_len is not None and len(out_pieces) == 1) else max_len
        if out_pieces and len(out_pieces[-1]) + len(out_seps[-1]) + len(piece) <= cap:
            out_pieces[-1] += out_seps[-1] + piece
            out_seps[-1] = sep
        else:
            out_pieces.append(piece)
            out_seps.append(sep)
    return out_pieces, out_seps


def split_for_model(text: str, max_len: int, pack_lines: bool = False,
                    first_max_len: int | None = None) -> tuple[list[str], list[str]]:
    """Sentence pieces of at most max_len characters; seps[i] is the whitespace that followed pieces[i].
    With pack_lines=True, consecutive pieces within a line are packed up to max_len characters
    (optionally capping the first chunk at first_max_len to shift downstream boundaries)."""
    if pack_lines and len(text) <= max_len and (first_max_len is None or len(text) <= first_max_len):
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
    return _pack(out_pieces, out_seps, max_len, first_max_len=first_max_len) if pack_lines else (out_pieces, out_seps)


def _chunk_view_specs(max_len: int, views: int) -> list[tuple[int, int | None]]:
    """Returns (max_len, first_max_len) pairs that shift chunk boundaries on long lines."""
    specs: list[tuple[int, int | None]] = [(max_len, None)]
    if views <= 1:
        return specs
    if views >= 2:
        specs.append((max_len, max(64, max_len // 2)))
    if views >= 3:
        specs.append((max(128, int(max_len * 0.8)), max(64, max_len // 3)))
    for k in range(3, views):
        frac = (k % (views + 1)) / (views + 1)
        specs.append((max_len, max(64, int(max_len * frac))))
    return specs[:views]


def _dedup_hyp_indices(hyps: list[list[int]], scores: list[float]) -> list[int]:
    """Indices of unique token sequences (preserving order), keeping the highest score on duplicates."""
    best_idx: dict[tuple[int, ...], int] = {}
    for i, (h, s) in enumerate(zip(hyps, scores)):
        key = tuple(h)
        if key not in best_idx or s > scores[best_idx[key]]:
            best_idx[key] = i
    return sorted(best_idx.values())


def _mbr_best_idx(candidates: list[str], weights: list[float]) -> int:
    risks = [sum(w * Levenshtein.distance(c, other) for other, w in zip(candidates, weights) if w) for c in candidates]
    return risks.index(min(risks))


def mbr_choice(candidates: list[str], logprobs: list[float], temp: float = 1.0) -> str:
    """The candidate with the lowest expected edit distance to the others under their renormalized probabilities."""
    top = max(logprobs)
    return mbr_weighted(candidates, [math.exp((lp - top) / temp) for lp in logprobs])


def mbr_weighted(candidates: list[str], weights: list[float]) -> str:
    return candidates[_mbr_best_idx(candidates, weights)]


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


def load_vocabs(paths: list[str], count: int) -> tuple[CharVocab, list[CharVocab]]:
    """Loads 1 shared vocab or 1 vocab per checkpoint, deduplicating identical paths for fast batch encoding."""
    cache: dict[str, CharVocab] = {}
    loaded = [cache.setdefault(p, CharVocab.load(p)) for p in paths]
    if len(loaded) == 1:
        return loaded[0], loaded * count
    if len(loaded) != count:
        raise ValueError(f"got {len(loaded)} vocabs for {count} checkpoints (pass 1 shared vocab or 1 per checkpoint)")
    return loaded[0], loaded


class Transliterator:
    """Runs one model, or an ensemble (sharing or mapping across vocabularies), over pieces or whole multi-line records.
    With mbr=True the beam's final hypotheses are reranked by expected edit distance using length-normalized scores.
    With arabic_only=True Latin letters can never be emitted, so English words get transliterated.
    rerankers (right-to-left models, needs mbr) score every beam hypothesis; rerank_weight * their summed
    log-probability is added to the ensemble's before length normalization and MBR. With rerank_sweep, outputs for
    several weights are kept in self.sweep_outputs from one decoding pass. tgt_vocab is the models' word-piece target
    vocabulary, if they have one. With keep_nbest (needs mbr) every piece's candidates and scores are kept in self.nbest.
    With diversity_groups > 1 and diversity_penalty > 0, uses group diverse beam search.
    With chunk_mbr=True, decodes long lines (> max_len) under chunk_views shifted boundary splits and picks the
    line-level MBR consensus."""

    def __init__(self, models: list[torch.nn.Module], vocab: CharVocab, device: str = "cuda", beam: int = 1,
                 alpha: float = 0.0, max_len: int = 400, batch_tokens: int = 60_000, weights: list[float] | None = None,
                 mbr: bool = False, mbr_temp: float = 1.0, prob_avg: bool = False, pack_lines: bool = False,
                 arabic_only: bool = False, rerankers: list[torch.nn.Module] | None = None,
                 rerank_weight: float = 0.5, rerank_sweep: list[float] | None = None,
                 tgt_vocab: PieceVocab | None = None, keep_nbest: bool = False,
                 model_vocabs: list[CharVocab] | None = None, rerank_vocabs: list[CharVocab] | None = None,
                 diversity_groups: int = 1, diversity_penalty: float = 0.0,
                 chunk_mbr: bool = False, chunk_views: int = 3):
        self.models = [m.eval() for m in models]
        self.vocab, self.device, self.beam, self.alpha, self.weights = vocab, device, beam, alpha, weights
        self.tgt = tgt_vocab or vocab
        if model_vocabs is not None and len(model_vocabs) != len(models):
            raise ValueError(f"got {len(model_vocabs)} model_vocabs for {len(models)} models")
        self.model_vocabs = list(model_vocabs) if model_vocabs is not None else [vocab] * len(models)
        for i, (m, mv) in enumerate(zip(self.models, self.model_vocabs)):
            if hasattr(m, "config") and "vocab_size" in m.config and len(mv) != m.config["vocab_size"]:
                raise ValueError(f"model {i} expects vocab_size={m.config['vocab_size']} but got vocab of size {len(mv)}")
        maps = [VocabMap(vocab.itos, mv.itos, device=device) for mv in self.model_vocabs]
        self._mixed_vocab = any(not vm.same for vm in maps)
        self._vocab_maps: list[VocabMap | None] | None = maps if self._mixed_vocab else None
        if keep_nbest and not mbr:
            raise ValueError("keep_nbest needs mbr=True")
        self.keep_nbest = keep_nbest
        self.nbest: list[tuple[list[str], list[float]]] = []
        self.mbr, self.mbr_temp, self.prob_avg, self.pack_lines, self.arabic_only = mbr, mbr_temp, prob_avg, pack_lines, arabic_only
        self.diversity_groups, self.diversity_penalty = diversity_groups, diversity_penalty
        self.chunk_mbr, self.chunk_views = chunk_mbr, chunk_views
        self.rerankers = [m.eval() for m in rerankers or []]
        if self.rerankers and not mbr:
            raise ValueError("reranking needs mbr=True (it reranks the beam's final hypotheses)")
        if rerank_vocabs is not None and len(rerank_vocabs) != len(self.rerankers):
            raise ValueError(f"got {len(rerank_vocabs)} rerank_vocabs for {len(self.rerankers)} rerankers")
        self.rerank_vocabs = list(rerank_vocabs) if rerank_vocabs is not None else [vocab] * len(self.rerankers)
        self._rerank_maps = [VocabMap(vocab.itos, rv.itos, device=device) for rv in self.rerank_vocabs]
        self.rerank_weight, self.rerank_sweep = rerank_weight, rerank_sweep or []
        self.sweep_outputs: dict[float, list[str]] = {}
        self.max_len = max_len
        self.batch_tokens = batch_tokens // max(1, beam * len(models))
        latin = [i for i, ch in enumerate(self.tgt.itos) if i >= len(SPECIALS) and T.has_latin(ch)]
        self.banned = torch.tensor(latin, device=device) if arabic_only and latin else None
        self._piece_raw_scores: list[float] = []
        self._piece_lengths: list[int] = []

    def _decode(self, ids: list[int], unknown: str) -> str:
        text = self.tgt.decode(ids, unknown)
        return T.strip_latin(text) if self.arabic_only else text

    def _encode_batch(self, texts: list[str], batch: list[int], vocab: CharVocab) -> torch.Tensor:
        ids = [vocab.encode(texts[i]) for i in batch]
        src = np.full((len(batch), max(map(len, ids)) + 1), PAD, dtype=np.int64)
        for row, x in enumerate(ids):
            src[row, :len(x)] = x
            src[row, len(x)] = EOS
        return torch.from_numpy(src).to(self.device)

    @torch.no_grad()
    def pieces(self, texts: list[str]) -> list[str]:
        outputs = [""] * len(texts)
        sweep = {w: [""] * len(texts) for w in self.rerank_sweep}
        self.nbest = [([], []) for _ in texts] if self.keep_nbest else []
        self._piece_raw_scores = [0.0] * len(texts)
        self._piece_lengths = [1] * len(texts)
        decode_max_len = max(1024, int(self.max_len * 1.6) + 16)

        def run(batch: list[int]) -> None:
            encoded: dict[int, torch.Tensor] = {id(self.vocab): self._encode_batch(texts, batch, self.vocab)}
            for mv in (*self.model_vocabs, *self.rerank_vocabs):
                if id(mv) not in encoded:
                    encoded[id(mv)] = self._encode_batch(texts, batch, mv)
            src_primary = encoded[id(self.vocab)]
            src_arg = [encoded[id(mv)] for mv in self.model_vocabs] if self._mixed_vocab else src_primary
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device.startswith("cuda")):
                if self.mbr:
                    hyps, raw_scores, lengths = beam_nbest(
                        self.models, src_arg, beam=self.beam, max_len=decode_max_len, weights=self.weights,
                        banned=self.banned, prob_avg=self.prob_avg, vocab_maps=self._vocab_maps,
                        diversity_groups=self.diversity_groups, diversity_penalty=self.diversity_penalty,
                    )
                    lp = ((5.0 + lengths.float()) / 6.0) ** self.alpha if self.alpha else 1.0
                    sweep_scores: dict[float, list[list[float]]] = {}
                    if self.rerankers:
                        rerank = sum(
                            score_targets(rm, encoded[id(rv)], hyps, reverse=True, vocab_map=rvm)
                            for rm, rv, rvm in zip(self.rerankers, self.rerank_vocabs, self._rerank_maps)
                        )
                        rerank = (rerank / len(self.rerankers)).masked_fill(raw_scores.isinf(), 0.0)
                        sweep_scores = {w: ((raw_scores + w * rerank) / lp).tolist() for w in self.rerank_sweep}
                        combined_raw = raw_scores + self.rerank_weight * rerank
                    else:
                        combined_raw = raw_scores
                    norm_scores = (combined_raw / lp).tolist()
                    raw_list = combined_raw.tolist()
                    len_list = lengths.tolist()
                elif (self.beam == 1 and len(self.models) == 1 and not self._mixed_vocab
                      and isinstance(self.models[0], ConformerSeq2Seq)):
                    hyps = self.models[0].greedy(src_primary, banned=self.banned, max_len=decode_max_len).cpu().tolist()
                else:
                    hyps = beam_search(
                        self.models, src_arg, beam=self.beam, alpha=self.alpha, max_len=decode_max_len,
                        weights=self.weights, banned=self.banned, prob_avg=self.prob_avg,
                        vocab_maps=self._vocab_maps,
                        diversity_groups=self.diversity_groups, diversity_penalty=self.diversity_penalty,
                    )
            for row, i in enumerate(batch):
                unknown = self.vocab.unknown_chars(texts[i])
                if self.mbr:
                    row_hyps = hyps[row * self.beam:(row + 1) * self.beam]
                    row_norm = norm_scores[row]
                    row_raw = raw_list[row]
                    row_len = len_list[row]
                    row_sweep = {w: sweep_scores[w][row] for w in self.rerank_sweep}
                    if self.diversity_groups > 1:
                        keep = _dedup_hyp_indices(row_hyps, row_norm)
                        row_hyps = [row_hyps[k] for k in keep]
                        row_norm = [row_norm[k] for k in keep]
                        row_raw = [row_raw[k] for k in keep]
                        row_len = [row_len[k] for k in keep]
                        row_sweep = {w: [vals[k] for k in keep] for w, vals in row_sweep.items()}
                    candidates = [self._decode(h, unknown) for h in row_hyps]
                    top = max(row_norm)
                    w_mbr = [math.exp((lp_i - top) / self.mbr_temp) for lp_i in row_norm]
                    best_k = _mbr_best_idx(candidates, w_mbr)
                    outputs[i] = candidates[best_k]
                    self._piece_raw_scores[i] = row_raw[best_k]
                    self._piece_lengths[i] = row_len[best_k]
                    if self.keep_nbest:
                        self.nbest[i] = (candidates, row_norm)
                    if self.rerankers:
                        for w in self.rerank_sweep:
                            sweep[w][i] = mbr_choice(candidates, row_sweep[w], temp=self.mbr_temp)
                else:
                    outputs[i] = self._decode(hyps[row], unknown)

        batch: list[int] = []
        max_batch = max(1, 2048 // max(1, self.beam * len(self.models)))
        for i in np.argsort([len(t) for t in texts], kind="stable"):
            if batch and (len(batch) >= max_batch or (len(batch) + 1) * (len(texts[i]) + 1) > self.batch_tokens):
                run(batch)
                batch = []
            batch.append(int(i))
        if batch:
            run(batch)
        self._sweep_pieces = sweep
        return outputs

    def _records_chunk_mbr(self, records: list[str]) -> list[str]:
        specs = _chunk_view_specs(self.max_len, self.chunk_views)
        unique_texts: list[str] = []
        text_to_idx: dict[str, int] = {}

        def intern(piece: str) -> int:
            idx = text_to_idx.get(piece)
            if idx is None:
                idx = len(unique_texts)
                text_to_idx[piece] = idx
                unique_texts.append(piece)
            return idx

        # layout[rec_i] = list of (lead, trail, views) where views is list of (piece_indices, seps)
        layout = []
        for record in records:
            lines = []
            for line in record.split("\n"):
                core = line.strip()
                if not core:
                    lines.append((line, "", []))
                    continue
                lead = line[:len(line) - len(line.lstrip())]
                trail = line[len(line.rstrip()):]
                if len(core) <= self.max_len:
                    pieces, seps = split_for_model(core, self.max_len, pack_lines=self.pack_lines)
                    lines.append((lead, trail, [([intern(p) for p in pieces], seps)]))
                    continue
                seen_splits: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
                views = []
                for view_max, first_max in specs:
                    pieces, seps = split_for_model(core, view_max, pack_lines=True, first_max_len=first_max)
                    sig = (tuple(pieces), tuple(seps))
                    if sig not in seen_splits:
                        seen_splits.add(sig)
                        views.append(([intern(p) for p in pieces], seps))
                lines.append((lead, trail, views))
            layout.append(lines)

        outs = self.pieces(unique_texts)

        def assemble(piece_outs: list[str], use_scores: bool) -> list[str]:
            result = []
            for lines in layout:
                out_lines = []
                for lead, trail, views in lines:
                    if not views:
                        out_lines.append(lead)
                        continue
                    if len(views) == 1:
                        idx, seps = views[0]
                        out_lines.append(lead + "".join(piece_outs[i] + sep for i, sep in zip(idx, seps)) + trail)
                        continue
                    cands = ["".join(piece_outs[i] + sep for i, sep in zip(idx, seps)) for idx, seps in views]
                    if use_scores:
                        v_scores = []
                        for idx, _ in views:
                            total_raw = sum(self._piece_raw_scores[i] for i in idx)
                            total_len = sum(self._piece_lengths[i] for i in idx)
                            lp = ((5.0 + total_len) / 6.0) ** self.alpha if self.alpha else 1.0
                            v_scores.append(total_raw / lp)
                        chosen = mbr_choice(cands, v_scores, temp=self.mbr_temp)
                    else:
                        chosen = mbr_weighted(cands, [1.0] * len(cands))
                    out_lines.append(lead + chosen + trail)
                result.append("\n".join(out_lines))
            return result

        self.sweep_outputs = ({w: assemble(s_outs, False) for w, s_outs in self._sweep_pieces.items()}
                              if self.rerankers else {})
        return assemble(outs, use_scores=self.mbr)

    def records(self, records: list[str]) -> list[str]:
        """Transliterates multi-line records, keeping line breaks, blank lines and edge whitespace."""
        if self.chunk_mbr and self.chunk_views > 1:
            return self._records_chunk_mbr(records)
        layout, texts = layout_records(records, self.max_len, pack_lines=self.pack_lines)
        outputs = self.pieces(texts)
        self.sweep_outputs = ({w: assemble_records(layout, outs) for w, outs in self._sweep_pieces.items()}
                              if self.rerankers else {})
        return assemble_records(layout, outputs)
