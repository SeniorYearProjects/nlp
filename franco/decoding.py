import math

import torch

from franco.models import ConformerSeq2Seq, LSTMSeq2Seq, TransformerSeq2Seq
from franco.vocab import BOS, EOS, PAD, SPECIALS, UNK


class VocabMap:
    """Maps token ids and log-probability distributions between a model's vocabulary and an ensemble's primary vocabulary."""

    def __init__(self, primary_itos: list[str], model_itos: list[str], device: torch.device | str = "cpu"):
        self.primary_size = len(primary_itos)
        self.model_size = len(model_itos)
        self.same = primary_itos == model_itos
        if self.same:
            self.primary_to_model = None
            self.shared_primary = None
            self.shared_model = None
            self.missing_primary = None
            self.extra_model = None
            self.oov_log_split = 0.0
            return
        model_stoi = {ch: i for i, ch in enumerate(model_itos)}
        primary_stoi = {ch: i for i, ch in enumerate(primary_itos)}
        p2m = [PAD, BOS, EOS, UNK]
        shared_p, shared_m, missing_p = [PAD, BOS, EOS], [PAD, BOS, EOS], [UNK]
        for p_id in range(len(SPECIALS), len(primary_itos)):
            m_id = model_stoi.get(primary_itos[p_id])
            if m_id is not None:
                p2m.append(m_id)
                shared_p.append(p_id)
                shared_m.append(m_id)
            else:
                p2m.append(UNK)
                missing_p.append(p_id)
        extra_m = [UNK] + [m_id for m_id in range(len(SPECIALS), len(model_itos)) if model_itos[m_id] not in primary_stoi]
        self.primary_to_model = torch.tensor(p2m, dtype=torch.long, device=device)
        self.shared_primary = torch.tensor(shared_p, dtype=torch.long, device=device)
        self.shared_model = torch.tensor(shared_m, dtype=torch.long, device=device)
        self.missing_primary = torch.tensor(missing_p, dtype=torch.long, device=device)
        self.extra_model = torch.tensor(extra_m, dtype=torch.long, device=device)
        self.oov_log_split = math.log(len(missing_p))

    def to(self, device: torch.device | str) -> "VocabMap":
        if not self.same and self.primary_to_model.device != torch.device(device):
            self.primary_to_model = self.primary_to_model.to(device)
            self.shared_primary = self.shared_primary.to(device)
            self.shared_model = self.shared_model.to(device)
            self.missing_primary = self.missing_primary.to(device)
            self.extra_model = self.extra_model.to(device)
        return self

    def map_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.same:
            return tokens
        self.to(tokens.device)
        return self.primary_to_model[tokens]

    def map_logprobs(self, logp: torch.Tensor, prob_avg: bool = False) -> torch.Tensor:
        if self.same:
            return logp
        self.to(logp.device)
        if self.extra_model.numel() == 1:
            unk_logp = logp[:, UNK]
        else:
            unk_logp = torch.logsumexp(logp.index_select(-1, self.extra_model), dim=-1)
        out = torch.empty((logp.shape[0], self.primary_size), dtype=logp.dtype, device=logp.device)
        fill = (unk_logp - self.oov_log_split) if prob_avg else unk_logp
        out[:, self.missing_primary] = fill.unsqueeze(1)
        out[:, self.shared_primary] = logp.index_select(-1, self.shared_model)
        return out


class TransformerStepper:
    def __init__(self, model: TransformerSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int, steps: int = 0) -> dict:
        memory, pad = self.model.encode(src)
        memory_b = memory.repeat_interleave(beam, 0)
        pad_b = pad.repeat_interleave(beam, 0)
        if isinstance(self.model, ConformerSeq2Seq) and steps > 0:
            b = memory_b.shape[0]
            heads = self.model.config["heads"]
            hd = self.model.config["dim"] // heads
            kv_dtype = (torch.get_autocast_dtype("cuda")
                        if (src.is_cuda and torch.is_autocast_enabled("cuda")) else memory.dtype)
            cache = [
                {
                    "self": {
                        "k": torch.empty((b, heads, steps, hd), dtype=kv_dtype, device=src.device),
                        "v": torch.empty((b, heads, steps, hd), dtype=kv_dtype, device=src.device),
                    },
                    "cross": {},
                }
                for _ in self.model.decoder
            ]
            prealloc = True
        else:
            cache = [{"self": {}, "cross": {}} for _ in self.model.decoder]
            prealloc = False
        return {"memory": memory_b, "pad": pad_b, "cache": cache, "t": 0, "prealloc": prealloc}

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
            for key in part:
                if prealloc and key in ("k", "v"):
                    part[key][:, :, :t] = part[key][:, :, :t].index_select(0, idx)
                else:
                    part[key] = part[key].index_select(0, idx)


class LSTMStepper:
    def __init__(self, model: LSTMSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int, steps: int = 0) -> dict:
        enc, keys, pad, (h, c) = self.model.encode(src)
        return {"enc": enc.repeat_interleave(beam, 0), "keys": keys.repeat_interleave(beam, 0),
                "pad": pad.repeat_interleave(beam, 0), "hc": (h.repeat_interleave(beam, 1), c.repeat_interleave(beam, 1))}

    def step(self, state: dict, tokens: torch.Tensor) -> torch.Tensor:
        dec, state["hc"] = self.model.decoder(self.model.embed(tokens[:, None]), state["hc"])
        return self.model._attend(dec, state["enc"], state["keys"], state["pad"])[:, -1].float().log_softmax(-1)

    def reorder(self, state: dict, idx: torch.Tensor) -> None:
        h, c = state["hc"]
        state["hc"] = (h.index_select(1, idx), c.index_select(1, idx))


def stepper(model: torch.nn.Module):
    return TransformerStepper(model) if isinstance(model, (TransformerSeq2Seq, ConformerSeq2Seq)) else LSTMStepper(model)


@torch.no_grad()
def beam_nbest(models: list[torch.nn.Module], src: torch.Tensor | list[torch.Tensor], beam: int = 5,
               max_ratio: float = 1.6, extra: int = 8, max_len: int = 1024, weights: list[float] | None = None,
               banned: torch.Tensor | None = None, prob_avg: bool = False,
               vocab_maps: list[VocabMap | None] | None = None,
               diversity_groups: int = 1, diversity_penalty: float = 0.0
               ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
    """Beam search over the (weighted) average log-probability (or probability with prob_avg=True) of one or more models
    (optionally with per-model VocabMap onto the primary vocabulary). `banned` holds primary-vocab token ids that may
    never be emitted. With diversity_groups > 1 and diversity_penalty > 0, runs group diverse beam search with Hamming
    diversity while returning true unpenalized model scores.
    Returns all n * beam final hypotheses (source-major), their summed log-probabilities (n, beam) and their
    lengths counting EOS (n, beam)."""
    if diversity_groups < 1 or beam % diversity_groups != 0:
        raise ValueError(f"beam ({beam}) must be divisible by diversity_groups ({diversity_groups})")
    srcs = list(src) if isinstance(src, (list, tuple)) else [src] * len(models)
    vmaps = list(vocab_maps) if vocab_maps is not None else [None] * len(models)
    n, device = srcs[0].shape[0], srcs[0].device
    steps = min(int(srcs[0].ne(PAD).sum(1).max().item() * max_ratio) + extra, max_len)
    mix = torch.tensor(weights or [1.0] * len(models), dtype=torch.float32, device=device)
    mix = (mix / mix.sum()).view(-1, 1, 1)
    steppers = [stepper(m) for m in models]
    states = [s.start(s_src, beam, steps=steps) for s, s_src in zip(steppers, srcs)]
    use_diverse = diversity_groups > 1 and diversity_penalty > 0.0
    group_size = beam // diversity_groups
    scores = torch.full((n, beam), float("-inf"), device=device)
    if use_diverse:
        scores[:, ::group_size] = 0.0
    else:
        scores[:, 0] = 0.0
    tokens = torch.full((n * beam,), BOS, dtype=torch.long, device=device)
    history = torch.zeros((n * beam, 0), dtype=torch.long, device=device)
    finished = torch.zeros(n * beam, dtype=torch.bool, device=device)
    base = torch.arange(n, device=device).unsqueeze(1) * beam

    for _ in range(steps):
        per_model = torch.stack([
            vm.map_logprobs(s.step(state, vm.map_tokens(tokens)), prob_avg=prob_avg)
            if vm is not None and not vm.same else s.step(state, tokens)
            for s, state, vm in zip(steppers, states, vmaps)
        ])
        if prob_avg and len(models) > 1:
            logp = torch.logsumexp(per_model + mix.log(), dim=0)
        else:
            logp = (per_model * mix).sum(0)
        vocab = logp.shape[-1]
        if banned is not None:
            logp[:, banned] = float("-inf")
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0
        if not use_diverse:
            scores, flat_choice = (scores.view(-1, 1) + logp).view(n, beam * vocab).topk(beam, dim=1)
            rows = (base + flat_choice // vocab).view(-1)
            tokens = (flat_choice % vocab).view(-1)
        else:
            logp_3d = logp.view(n, beam, vocab)
            finished_2d = finished.view(n, beam)
            prev_counts = torch.zeros((n, vocab), dtype=logp.dtype, device=device)
            new_scores, new_rows, new_tokens = [], [], []
            for g in range(diversity_groups):
                lo, hi = g * group_size, (g + 1) * group_size
                true_cand = scores[:, lo:hi].unsqueeze(-1) + logp_3d[:, lo:hi, :]
                if g > 0:
                    pen = prev_counts.unsqueeze(1) * diversity_penalty
                    pen = pen.masked_fill(finished_2d[:, lo:hi].unsqueeze(-1), 0.0)
                    rank_cand = true_cand - pen
                else:
                    rank_cand = true_cand
                _, g_choice = rank_cand.reshape(n, group_size * vocab).topk(group_size, dim=1)
                g_true_scores = true_cand.reshape(n, group_size * vocab).gather(1, g_choice)
                g_rows = base + (lo + g_choice // vocab)
                g_tok = g_choice % vocab
                active = g_true_scores.isfinite() & g_tok.ne(PAD)
                prev_counts.scatter_add_(1, g_tok, active.to(prev_counts.dtype))
                new_scores.append(g_true_scores)
                new_rows.append(g_rows)
                new_tokens.append(g_tok)
            scores = torch.cat(new_scores, dim=1)
            rows = torch.cat(new_rows, dim=1).reshape(-1)
            tokens = torch.cat(new_tokens, dim=1).reshape(-1)
        for s, state in zip(steppers, states):
            s.reorder(state, rows)
        history = torch.cat([history.index_select(0, rows), tokens.unsqueeze(1)], 1)
        finished = finished.index_select(0, rows) | tokens.eq(EOS)
        if finished.all():
            break

    is_eos = history.eq(EOS)
    ended = is_eos.any(1)
    lengths = torch.where(ended, is_eos.float().argmax(1) + 1, torch.full_like(is_eos[:, 0], history.shape[1], dtype=torch.long))
    out, cut, ended = history.tolist(), lengths.tolist(), ended.tolist()
    hyps = [row[: k - 1] if e else row for row, k, e in zip(out, cut, ended)]
    return hyps, scores, lengths.view(n, beam)


def beam_search(models: list[torch.nn.Module], src: torch.Tensor | list[torch.Tensor], beam: int = 5, alpha: float = 0.0,
                max_ratio: float = 1.6, extra: int = 8, max_len: int = 1024,
                weights: list[float] | None = None, banned: torch.Tensor | None = None,
                prob_avg: bool = False, vocab_maps: list[VocabMap | None] | None = None,
                diversity_groups: int = 1, diversity_penalty: float = 0.0) -> list[list[int]]:
    """Best hypothesis per source, ranked by score / ((5 + length) / 6) ** alpha."""
    hyps, scores, lengths = beam_nbest(
        models, src, beam, max_ratio, extra, max_len, weights, banned,
        prob_avg=prob_avg, vocab_maps=vocab_maps,
        diversity_groups=diversity_groups, diversity_penalty=diversity_penalty,
    )
    best = (scores / ((5.0 + lengths.float()) / 6.0) ** alpha).argmax(1).tolist()
    return [hyps[i * beam + b] for i, b in enumerate(best)]


@torch.no_grad()
def score_targets(model: torch.nn.Module, src: torch.Tensor, targets: list[list[int]], reverse: bool = False,
                  vocab_map: VocabMap | None = None) -> torch.Tensor:
    """Summed log-probability of each target, EOS included, under teacher forcing. targets holds len(targets) //
    src.shape[0] hypotheses per source row, source-major (as beam_nbest returns them); with reverse=True the model
    reads targets right to left. Encodes src once for Transformer/Conformer models. Returns (n, k)."""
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
    if vocab_map is not None and not vocab_map.same:
        dec_in = vocab_map.map_tokens(dec_in)
        dec_out = vocab_map.map_tokens(dec_out)
    if isinstance(model, (TransformerSeq2Seq, ConformerSeq2Seq)):
        memory, src_pad = model.encode(src)
        logits = model.decode(dec_in, memory.repeat_interleave(k, 0), src_pad.repeat_interleave(k, 0))
    else:
        logits = model(src.repeat_interleave(k, 0), dec_in)
    logp = logits.float().log_softmax(-1)
    picked = logp.gather(-1, dec_out.unsqueeze(-1)).squeeze(-1).masked_fill(dec_out.eq(PAD), 0.0)
    return picked.sum(1).view(n, k)
