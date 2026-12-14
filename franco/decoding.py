import torch

from franco.models import ConformerSeq2Seq, LSTMSeq2Seq, TransformerSeq2Seq
from franco.vocab import BOS, EOS, PAD


class TransformerStepper:
    def __init__(self, model: TransformerSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int) -> dict:
        memory, pad = self.model.encode(src)
        return {"memory": memory.repeat_interleave(beam, 0), "pad": pad.repeat_interleave(beam, 0),
                "cache": [{"self": {}, "cross": {}} for _ in self.model.decoder], "t": 0}

    def step(self, state: dict, tokens: torch.Tensor) -> torch.Tensor:
        logits = self.model.decode(tokens[:, None], state["memory"], state["pad"], state["cache"], offset=state["t"])
        state["t"] += 1
        return logits[:, -1].float().log_softmax(-1)

    def reorder(self, state: dict, idx: torch.Tensor) -> None:
        """idx only moves rows within a source's beam group, so memory, pad and cross caches stay valid."""
        for layer in state["cache"]:
            part = layer["self"]
            for key in part:
                part[key] = part[key].index_select(0, idx)


class LSTMStepper:
    def __init__(self, model: LSTMSeq2Seq):
        self.model = model

    def start(self, src: torch.Tensor, beam: int) -> dict:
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
def beam_nbest(models: list[torch.nn.Module], src: torch.Tensor, beam: int = 5, max_ratio: float = 1.6, extra: int = 8,
               max_len: int = 1024, weights: list[float] | None = None, banned: torch.Tensor | None = None,
               prob_avg: bool = False
               ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
    """Beam search over the (weighted) average log-probability (or probability with prob_avg=True) of one or more models
    sharing a vocabulary. `banned` holds token ids that may never be emitted.
    Returns all n * beam final hypotheses (source-major), their summed log-probabilities (n, beam) and their
    lengths counting EOS (n, beam)."""
    n, device = src.shape[0], src.device
    steps = min(int(src.ne(PAD).sum(1).max().item() * max_ratio) + extra, max_len)
    mix = torch.tensor(weights or [1.0] * len(models), device=device)
    mix = (mix / mix.sum()).view(-1, 1, 1)
    steppers = [stepper(m) for m in models]
    states = [s.start(src, beam) for s in steppers]
    scores = torch.full((n, beam), float("-inf"), device=device)
    scores[:, 0] = 0.0
    tokens = torch.full((n * beam,), BOS, dtype=torch.long, device=device)
    history = torch.zeros((n * beam, 0), dtype=torch.long, device=device)
    finished = torch.zeros(n * beam, dtype=torch.bool, device=device)
    base = torch.arange(n, device=device).unsqueeze(1) * beam

    for _ in range(steps):
        per_model = torch.stack([s.step(state, tokens) for s, state in zip(steppers, states)])
        if prob_avg and len(models) > 1:
            logp = torch.logsumexp(per_model + mix.log(), dim=0)
        else:
            logp = (per_model * mix).sum(0)
        vocab = logp.shape[-1]
        if banned is not None:
            logp[:, banned] = float("-inf")
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0
        scores, flat_choice = (scores.view(-1, 1) + logp).view(n, beam * vocab).topk(beam, dim=1)
        rows = (base + flat_choice // vocab).view(-1)
        tokens = (flat_choice % vocab).view(-1)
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


def beam_search(models: list[torch.nn.Module], src: torch.Tensor, beam: int = 5, alpha: float = 0.0,
                max_ratio: float = 1.6, extra: int = 8, max_len: int = 1024,
                weights: list[float] | None = None, banned: torch.Tensor | None = None,
                prob_avg: bool = False) -> list[list[int]]:
    """Best hypothesis per source, ranked by score / ((5 + length) / 6) ** alpha."""
    hyps, scores, lengths = beam_nbest(models, src, beam, max_ratio, extra, max_len, weights, banned, prob_avg=prob_avg)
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
    logp = model(src.repeat_interleave(k, 0), dec_in).float().log_softmax(-1)
    picked = logp.gather(-1, dec_out.unsqueeze(-1)).squeeze(-1).masked_fill(dec_out.eq(PAD), 0.0)
    return picked.sum(1).view(n, k)
