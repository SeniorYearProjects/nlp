import torch

from franco.models import ConformerSeq2Seq, LSTMSeq2Seq, TransformerSeq2Seq
from franco.vocab import BOS, EOS, PAD


class TransformerStepper:
    def __init__(self, model: TransformerSeq2Seq | ConformerSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int, max_steps: int | None = None) -> dict:
        memory, pad = self.model.encode(src)
        if max_steps is not None:
            b = src.shape[0] * beam
            heads = self.model.config["heads"]
            hd = self.model.config["dim"] // heads
            kv_dtype = (torch.get_autocast_dtype("cuda")
                        if (src.is_cuda and torch.is_autocast_enabled("cuda")) else memory.dtype)
            cache = [
                {
                    "self": {
                        "k": torch.empty((b, heads, max_steps, hd), dtype=kv_dtype, device=src.device),
                        "v": torch.empty((b, heads, max_steps, hd), dtype=kv_dtype, device=src.device),
                    },
                    "cross": {},
                }
                for _ in self.model.decoder
            ]
        else:
            cache = [{"self": {}, "cross": {}} for _ in self.model.decoder]
        # Keep memory and pad at batch size n (not repeated by beam); attention shares cross-KV across beams.
        return {"memory": memory, "pad": pad, "cache": cache, "t": 0, "prealloc": max_steps is not None}

    def step(self, state: dict, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.model.decode(tokens[:, None], state["memory"], state["pad"], state["cache"], offset=state["t"])
        state["t"] += 1
        return logits[:, -1].float().log_softmax(-1)

    def reorder(self, state: dict, idx: torch.Tensor) -> None:
        """idx only moves rows within a source's beam group, so memory, pad and cross caches stay valid."""
        t = state["t"]
        prealloc = state.get("prealloc", False)
        for layer in state["cache"]:
            part = layer["self"]
            if "k" not in part:
                continue
            if prealloc:
                part["k"][:, :, :t] = part["k"][:, :, :t].index_select(0, idx)
                part["v"][:, :, :t] = part["v"][:, :, :t].index_select(0, idx)
            else:
                part["k"] = part["k"].index_select(0, idx)
                part["v"] = part["v"].index_select(0, idx)

    def compact(self, state: dict, src_idx: torch.Tensor, beam_idx: torch.Tensor) -> None:
        """Drop finished sources from the active batch while keeping pre-allocated KV capacity."""
        state["memory"] = state["memory"].index_select(0, src_idx)
        state["pad"] = state["pad"].index_select(0, src_idx)
        for layer in state["cache"]:
            part = layer["self"]
            if "k" in part:
                part["k"] = part["k"].index_select(0, beam_idx)
                part["v"] = part["v"].index_select(0, beam_idx)
            cross = layer["cross"]
            if "k" in cross:
                cross["k"] = cross["k"].index_select(0, src_idx)
                cross["v"] = cross["v"].index_select(0, src_idx)


class LSTMStepper:
    def __init__(self, model: LSTMSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int, max_steps: int | None = None) -> dict:
        enc, keys, pad, (h, c) = self.model.encode(src)
        return {"enc": enc.repeat_interleave(beam, 0), "keys": keys.repeat_interleave(beam, 0),
                "pad": pad.repeat_interleave(beam, 0), "hc": (h.repeat_interleave(beam, 1), c.repeat_interleave(beam, 1))}

    def step(self, state: dict, tokens: torch.Tensor) -> torch.Tensor:
        dec, state["hc"] = self.model.decoder(self.model.embed(tokens[:, None]), state["hc"])
        return self.model._attend(dec, state["enc"], state["keys"], state["pad"])[:, -1].float().log_softmax(-1)

    def reorder(self, state: dict, idx: torch.Tensor) -> None:
        h, c = state["hc"]
        state["hc"] = (h.index_select(1, idx), c.index_select(1, idx))

    def compact(self, state: dict, src_idx: torch.Tensor, beam_idx: torch.Tensor) -> None:
        state["enc"] = state["enc"].index_select(0, beam_idx)
        state["keys"] = state["keys"].index_select(0, beam_idx)
        state["pad"] = state["pad"].index_select(0, beam_idx)
        h, c = state["hc"]
        state["hc"] = (h.index_select(1, beam_idx), c.index_select(1, beam_idx))


class VocabAlignedStepper:
    """Wraps a stepper whose model uses a different character vocabulary, projecting decoder inputs and output
    log-probabilities into the primary vocabulary on the fly."""

    def __init__(self, inner, primary_to_model: torch.Tensor, renorm: bool = False):
        self.inner = inner
        self.p2m = primary_to_model
        self.renorm = renorm

    def start(self, src: torch.Tensor, beam: int, max_steps: int | None = None) -> dict:
        return self.inner.start(src, beam, max_steps=max_steps)

    def step(self, state: dict, tokens: torch.Tensor) -> torch.Tensor:
        logp = self.inner.step(state, self.p2m[tokens]).index_select(-1, self.p2m)
        return logp.log_softmax(-1) if self.renorm else logp

    def reorder(self, state: dict, idx: torch.Tensor) -> None:
        self.inner.reorder(state, idx)

    def compact(self, state: dict, src_idx: torch.Tensor, beam_idx: torch.Tensor) -> None:
        self.inner.compact(state, src_idx, beam_idx)


def stepper(model: torch.nn.Module):
    return TransformerStepper(model) if isinstance(model, (TransformerSeq2Seq, ConformerSeq2Seq)) else LSTMStepper(model)


def _extract_hyps(history: torch.Tensor, n: int, beam: int) -> tuple[list[list[int]], torch.Tensor]:
    """Cut each beam hypothesis before its first EOS and return (hyps, lengths counting EOS)."""
    is_eos = history.eq(EOS)
    ended = is_eos.any(1)
    lengths = torch.where(ended, is_eos.float().argmax(1) + 1,
                          torch.full_like(is_eos[:, 0], history.shape[1], dtype=torch.long))
    out, cut, ended_list = history.tolist(), lengths.tolist(), ended.tolist()
    hyps = [row[: k - 1] if e else row for row, k, e in zip(out, cut, ended_list)]
    return hyps, lengths.view(n, beam)


@torch.no_grad()
def beam_nbest(models: list[torch.nn.Module], src: torch.Tensor | list[torch.Tensor], beam: int = 5,
               max_ratio: float = 1.6, extra: int = 8, max_len: int = 1024, weights: list[float] | None = None,
               banned: torch.Tensor | None = None, prob_avg: bool = False,
               vocab_maps: list[torch.Tensor | None] | None = None
               ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
    """Beam search over the (weighted) average log-probability (or probability with prob_avg=True) of one or more models.
    Models may use different character vocabularies when `src` is a per-model list and `vocab_maps[k]` maps each
    primary vocab id to model k's vocab id (UNK for primary-only rare chars). `banned` holds primary token ids that
    may never be emitted.
    Returns all n * beam final hypotheses (source-major), their summed log-probabilities (n, beam) and their
    lengths counting EOS (n, beam)."""
    srcs = src if isinstance(src, list) else [src] * len(models)
    src0 = srcs[0]
    n, device = src0.shape[0], src0.device
    steps = min(int(src0.ne(PAD).sum(1).max().item() * max_ratio) + extra, max_len)
    mix = torch.tensor(weights or [1.0] * len(models), device=device)
    mix = (mix / mix.sum()).view(-1, 1, 1)
    vmaps = vocab_maps or [None] * len(models)
    steppers = [VocabAlignedStepper(stepper(m), vm, renorm=prob_avg) if vm is not None else stepper(m)
                for m, vm in zip(models, vmaps)]
    states = [s.start(src_m, beam, max_steps=steps) for s, src_m in zip(steppers, srcs)]
    m = n
    active_src = torch.arange(n, device=device)
    scores = torch.full((n, beam), float("-inf"), device=device)
    scores[:, 0] = 0.0
    tokens = torch.full((n * beam,), BOS, dtype=torch.long, device=device)
    history = torch.full((n * beam, steps), PAD, dtype=torch.long, device=device)
    finished = torch.zeros(n * beam, dtype=torch.bool, device=device)
    base = torch.arange(n, device=device).unsqueeze(1) * beam
    beam_offsets = torch.arange(beam, device=device)

    final_hyps: list[list[int]] = [[] for _ in range(n * beam)]
    final_scores = torch.empty((n, beam), dtype=scores.dtype, device=device)
    final_lengths = torch.empty((n, beam), dtype=torch.long, device=device)
    last_t = 0

    for t in range(steps):
        last_t = t + 1
        if len(models) == 1:
            logp = steppers[0].step(states[0], tokens)
        else:
            per_model = torch.stack([s.step(state, tokens) for s, state in zip(steppers, states)])
            if prob_avg:
                logp = torch.logsumexp(per_model + mix.log(), dim=0)
            else:
                logp = (per_model * mix).sum(0)
        vocab = logp.shape[-1]
        if banned is not None:
            logp[:, banned] = float("-inf")
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0
        if beam == 1:
            best_lp, tokens = logp.max(dim=1)
            scores = scores + best_lp.unsqueeze(1)
            history[:, t] = tokens
            finished = finished | tokens.eq(EOS)
        else:
            scores, flat_choice = (scores.view(-1, 1) + logp).view(m, beam * vocab).topk(beam, dim=1)
            rows = (base + flat_choice // vocab).view(-1)
            tokens = (flat_choice % vocab).view(-1)
            for s, state in zip(steppers, states):
                s.reorder(state, rows)
            if t > 0:
                history[:, :t] = history[:, :t].index_select(0, rows)
            history[:, t] = tokens
            finished = finished.index_select(0, rows) | tokens.eq(EOS)

        if (t & 3) == 3:
            src_done = finished.view(m, beam).all(1)
            done_mask = src_done.tolist()
            if all(done_mask):
                break
            n_done = sum(done_mask)
            if m > 1 and n_done >= max(1, m // 4):
                done_idx = torch.tensor([i for i, d in enumerate(done_mask) if d], dtype=torch.long, device=device)
                keep_idx = torch.tensor([i for i, d in enumerate(done_mask) if not d], dtype=torch.long, device=device)
                done_beam = (done_idx.unsqueeze(1) * beam + beam_offsets).view(-1)
                keep_beam = (keep_idx.unsqueeze(1) * beam + beam_offsets).view(-1)
                orig_done = active_src.index_select(0, done_idx)
                hyps_done, lens_done = _extract_hyps(history.index_select(0, done_beam)[:, :last_t], n_done, beam)
                final_scores[orig_done] = scores.index_select(0, done_idx)
                final_lengths[orig_done] = lens_done
                for loc, orig in enumerate(orig_done.tolist()):
                    for b in range(beam):
                        final_hyps[orig * beam + b] = hyps_done[loc * beam + b]
                for s, state in zip(steppers, states):
                    s.compact(state, keep_idx, keep_beam)
                active_src = active_src.index_select(0, keep_idx)
                scores = scores.index_select(0, keep_idx)
                tokens = tokens.index_select(0, keep_beam)
                history = history.index_select(0, keep_beam)
                finished = finished.index_select(0, keep_beam)
                m = int(keep_idx.shape[0])
                base = torch.arange(m, device=device).unsqueeze(1) * beam

    rem_hyps, rem_lens = _extract_hyps(history[:, :last_t], m, beam)
    final_scores[active_src] = scores
    final_lengths[active_src] = rem_lens
    for loc, orig in enumerate(active_src.tolist()):
        for b in range(beam):
            final_hyps[orig * beam + b] = rem_hyps[loc * beam + b]
    return final_hyps, final_scores, final_lengths


@torch.no_grad()
def greedy_with_stats(models: list[torch.nn.Module], src: torch.Tensor | list[torch.Tensor], max_ratio: float = 1.6,
                      extra: int = 8, max_len: int = 1024, weights: list[float] | None = None,
                      banned: torch.Tensor | None = None, prob_avg: bool = False,
                      vocab_maps: list[torch.Tensor | None] | None = None) -> tuple[list[list[int]], list[dict]]:
    """Fast pre-allocated greedy decoding over one or more models, returning per-sequence uncertainty stats
    (hit_limit, max_run, disagree_count, avg_nll) for hybrid greedy->beam fallback."""
    srcs = src if isinstance(src, list) else [src] * len(models)
    src0 = srcs[0]
    n, device = src0.shape[0], src0.device
    steps = min(int(src0.ne(PAD).sum(1).max().item() * max_ratio) + extra, max_len)
    mix = torch.tensor(weights or [1.0] * len(models), device=device)
    mix = (mix / mix.sum()).view(-1, 1, 1)
    vmaps = vocab_maps or [None] * len(models)
    steppers = [VocabAlignedStepper(stepper(m), vm, renorm=prob_avg) if vm is not None else stepper(m)
                for m, vm in zip(models, vmaps)]
    states = [s.start(src_m, 1, max_steps=steps) for s, src_m in zip(steppers, srcs)]
    m = n
    active_src = torch.arange(n, device=device)
    scores = torch.zeros(n, device=device)
    tokens = torch.full((n,), BOS, dtype=torch.long, device=device)
    history = torch.full((n, steps), PAD, dtype=torch.long, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    prev_tok = torch.full((n,), -1, dtype=torch.long, device=device)
    cur_run = torch.zeros(n, dtype=torch.long, device=device)
    max_run = torch.zeros(n, dtype=torch.long, device=device)
    disagree = torch.zeros(n, dtype=torch.long, device=device)

    final_hyps: list[list[int]] = [[] for _ in range(n)]
    final_stats: list[dict] = [{} for _ in range(n)]
    last_t = 0

    def _record(loc_indices: torch.Tensor, t_len: int) -> None:
        hist_sub = history.index_select(0, loc_indices)[:, :t_len]
        hyps_sub, lens_sub = _extract_hyps(hist_sub, int(loc_indices.shape[0]), 1)
        orig_list = active_src.index_select(0, loc_indices).tolist()
        ended_list = hist_sub.eq(EOS).any(1).tolist()
        run_list = max_run.index_select(0, loc_indices).tolist()
        dis_list = disagree.index_select(0, loc_indices).tolist()
        nll_list = (-scores.index_select(0, loc_indices) / lens_sub.squeeze(1).clamp_min(1).float()).tolist()
        for idx_i, orig in enumerate(orig_list):
            final_hyps[orig] = hyps_sub[idx_i]
            final_stats[orig] = {
                "hit_limit": not ended_list[idx_i],
                "max_run": int(run_list[idx_i]),
                "disagree": int(dis_list[idx_i]),
                "avg_nll": float(nll_list[idx_i]),
            }

    for t in range(steps):
        last_t = t + 1
        if len(models) == 1:
            logp = steppers[0].step(states[0], tokens)
            if banned is not None:
                logp[:, banned] = float("-inf")
        else:
            per_model = torch.stack([s.step(state, tokens) for s, state in zip(steppers, states)])
            if banned is not None:
                per_model[:, :, banned] = float("-inf")
            model_top = per_model.argmax(-1)
            disagree += ((model_top != model_top[0:1]).any(0) & ~finished).long()
            logp = torch.logsumexp(per_model + mix.log(), dim=0) if prob_avg else (per_model * mix).sum(0)
        best_lp, nxt = logp.max(dim=1)
        alive = ~finished
        scores = scores + torch.where(alive, best_lp, torch.zeros_like(best_lp))
        nxt = torch.where(alive, nxt, torch.full_like(nxt, PAD))
        history[:, t] = nxt
        active_tok = alive & ~nxt.eq(EOS)
        same = active_tok & nxt.eq(prev_tok)
        cur_run = torch.where(same, cur_run + 1, torch.where(active_tok, torch.ones_like(cur_run), cur_run))
        max_run = torch.maximum(max_run, cur_run)
        prev_tok = torch.where(active_tok, nxt, prev_tok)
        tokens = nxt
        finished = finished | nxt.eq(EOS)

        if (t & 3) == 3:
            done_mask = finished.tolist()
            if all(done_mask):
                break
            n_done = sum(done_mask)
            if m > 1 and n_done >= max(1, m // 4):
                done_idx = torch.tensor([i for i, d in enumerate(done_mask) if d], dtype=torch.long, device=device)
                keep_idx = torch.tensor([i for i, d in enumerate(done_mask) if not d], dtype=torch.long, device=device)
                _record(done_idx, last_t)
                for s, state in zip(steppers, states):
                    s.compact(state, keep_idx, keep_idx)
                active_src = active_src.index_select(0, keep_idx)
                scores = scores.index_select(0, keep_idx)
                tokens = tokens.index_select(0, keep_idx)
                history = history.index_select(0, keep_idx)
                finished = finished.index_select(0, keep_idx)
                prev_tok = prev_tok.index_select(0, keep_idx)
                cur_run = cur_run.index_select(0, keep_idx)
                max_run = max_run.index_select(0, keep_idx)
                disagree = disagree.index_select(0, keep_idx)
                m = int(keep_idx.shape[0])

    _record(torch.arange(m, device=device), last_t)
    return final_hyps, final_stats


def beam_search(models: list[torch.nn.Module], src: torch.Tensor | list[torch.Tensor], beam: int = 5,
                alpha: float = 0.0, max_ratio: float = 1.6, extra: int = 8, max_len: int = 1024,
                weights: list[float] | None = None, banned: torch.Tensor | None = None,
                prob_avg: bool = False, vocab_maps: list[torch.Tensor | None] | None = None) -> list[list[int]]:
    """Best hypothesis per source, ranked by score / ((5 + length) / 6) ** alpha."""
    hyps, scores, lengths = beam_nbest(models, src, beam, max_ratio, extra, max_len, weights, banned,
                                       prob_avg=prob_avg, vocab_maps=vocab_maps)
    best = (scores / ((5.0 + lengths.float()) / 6.0) ** alpha).argmax(1).tolist()
    return [hyps[i * beam + b] for i, b in enumerate(best)]


@torch.no_grad()
def score_targets(model: torch.nn.Module, src: torch.Tensor, targets: list[list[int]], reverse: bool = False
                  ) -> torch.Tensor:
    """Summed log-probability of each target, EOS included, under teacher forcing. targets holds len(targets) //
    src.shape[0] hypotheses per source row, source-major (as beam_nbest returns them); with reverse=True the model
    reads targets right to left. Returns (n, k)."""
    n, device = src.shape[0], src.device
    k = len(targets) // n
    seqs = [t[::-1] if reverse else t for t in targets]
    width = max(map(len, seqs)) + 1
    dec_in = torch.full((len(seqs), width), PAD, dtype=torch.long)
    dec_out = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for row, t in enumerate(seqs):
        dec_in[row, 0] = BOS
        dec_in[row, 1:len(t) + 1] = torch.tensor(t, dtype=torch.long)
        dec_out[row, :len(t)] = torch.tensor(t, dtype=torch.long)
        dec_out[row, len(t)] = EOS
    dec_in, dec_out = dec_in.to(device), dec_out.to(device)
    if isinstance(model, (TransformerSeq2Seq, ConformerSeq2Seq)):
        memory, src_pad = model.encode(src)
        logp = model.decode(dec_in, memory, src_pad).float().log_softmax(-1)
    else:
        logp = model(src.repeat_interleave(k, 0), dec_in).float().log_softmax(-1)
    picked = logp.gather(-1, dec_out.unsqueeze(-1)).squeeze(-1).masked_fill(dec_out.eq(PAD), 0.0)
    return picked.sum(1).view(n, k)
