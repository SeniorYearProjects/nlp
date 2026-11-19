import torch
import torch.nn as nn
import torch.nn.functional as F

from franco.vocab import BOS, EOS, PAD

_P1, _P2, _P3 = 1_000_003, 999_983, 1_000_033
_HASH_MOD = 2_147_483_629


class LSTMSeq2Seq(nn.Module):
    """BiLSTM encoder, LSTM decoder, Luong dot attention computed over all decoder steps at once.

    `features` selects the encoder input representation: learned character embeddings ("embed"), fixed one-hot
    vectors ("onehot"), character embeddings plus hashed bigram and trigram embeddings ("ngram"), or character
    embeddings concatenated with a hashed embedding of the surrounding word ("charword")."""

    def __init__(self, vocab_size: int, emb: int = 256, hidden: int = 512, enc_layers: int = 2, dec_layers: int = 2,
                 dropout: float = 0.2, features: str = "embed", ngram_buckets: int = 1 << 18, word_buckets: int = 1 << 20,
                 word_emb: int = 128, space_id: int = 4):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb=emb, hidden=hidden, enc_layers=enc_layers, dec_layers=dec_layers,
                           dropout=dropout, features=features, ngram_buckets=ngram_buckets, word_buckets=word_buckets,
                           word_emb=word_emb, space_id=space_id)
        self.features, self.space_id = features, space_id
        self.hidden, self.dec_layers = hidden, dec_layers
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        if features == "ngram":
            self.bigram = nn.Embedding(ngram_buckets, emb)
            self.trigram = nn.Embedding(ngram_buckets, emb)
        if features == "charword":
            self.word = nn.Embedding(word_buckets + 1, word_emb, padding_idx=0)
            powers = [1]
            for _ in range(1023):
                powers.append(powers[-1] * _P3 % _HASH_MOD)
            self.register_buffer("powers", torch.tensor(powers, dtype=torch.long), persistent=False)
        encoder_input = {"embed": emb, "onehot": vocab_size, "ngram": emb, "charword": emb + word_emb}[features]
        self.encoder = nn.LSTM(encoder_input, hidden, enc_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.bridge_h = nn.Linear(2 * hidden, dec_layers * hidden)
        self.bridge_c = nn.Linear(2 * hidden, dec_layers * hidden)
        self.decoder = nn.LSTM(emb, hidden, dec_layers, batch_first=True, dropout=dropout)
        self.keys = nn.Linear(2 * hidden, hidden, bias=False)
        self.combine = nn.Linear(3 * hidden, hidden)
        self.out = nn.Linear(hidden, vocab_size)
        self.drop = nn.Dropout(dropout)

    def word_ids(self, src: torch.Tensor) -> torch.Tensor:
        """Order-sensitive hash of each character's word (runs between spaces); 0 for spaces and specials."""
        separator = src.eq(self.space_id) | src.le(EOS)
        b, t = src.shape
        position = torch.arange(t, device=src.device).expand(b, t)
        start = ~separator & torch.cat([torch.ones_like(separator[:, :1]), separator[:, :-1]], 1)
        start_position = torch.where(start, position, torch.zeros_like(position)).cummax(1).values
        offset = (position - start_position).clamp(max=self.powers.numel() - 1)
        contribution = torch.where(separator, 0, (src + 1) * self.powers[offset] % _HASH_MOD)
        flat = (torch.arange(b, device=src.device).unsqueeze(1) * (t + 1) + start.long().cumsum(1)).view(-1)
        sums = torch.zeros(b * (t + 1), dtype=torch.long, device=src.device).scatter_add_(0, flat, contribution.view(-1))
        ids = (sums % _HASH_MOD)[flat].view(b, t) % self.config["word_buckets"] + 1
        return ids.masked_fill(separator, 0)

    def source_features(self, src: torch.Tensor) -> torch.Tensor:
        if self.features == "onehot":
            return F.one_hot(src, self.config["vocab_size"]).float()
        x = self.embed(src)
        if self.features == "ngram":
            buckets = self.config["ngram_buckets"]
            prev = F.pad(src, (1, 0))[:, :-1]
            prev2 = F.pad(src, (2, 0))[:, :-2]
            x = x + self.bigram((prev * _P1 + src) % buckets) + self.trigram(((prev2 * _P1 + prev) * _P2 + src) % buckets)
        elif self.features == "charword":
            x = torch.cat([x, self.word(self.word_ids(src))], -1)
        return x

    def encode(self, src: torch.Tensor):
        pad = src.eq(PAD)
        lengths = (~pad).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.source_features(src)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        enc, _ = self.encoder(packed)
        enc, _ = nn.utils.rnn.pad_packed_sequence(enc, batch_first=True, total_length=src.shape[1])
        mean = enc.masked_fill(pad.unsqueeze(-1), 0).sum(1) / lengths.unsqueeze(1)
        b = src.shape[0]
        h0 = torch.tanh(self.bridge_h(mean)).view(b, self.dec_layers, self.hidden).transpose(0, 1).contiguous()
        c0 = self.bridge_c(mean).view(b, self.dec_layers, self.hidden).transpose(0, 1).contiguous()
        return enc, self.keys(enc), pad, (h0, c0)

    def _attend(self, dec, enc, keys, pad) -> torch.Tensor:
        scores = torch.bmm(dec, keys.transpose(1, 2)).masked_fill(pad.unsqueeze(1), float("-inf"))
        context = torch.bmm(scores.softmax(-1), enc)
        return self.out(self.drop(torch.tanh(self.combine(torch.cat([dec, context], -1)))))

    def forward(self, src: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        enc, keys, pad, state = self.encode(src)
        dec, _ = self.decoder(self.drop(self.embed(dec_in)), state)
        return self._attend(dec, enc, keys, pad)

    @torch.no_grad()
    def greedy(self, src: torch.Tensor, max_ratio: float = 1.6, extra: int = 8) -> torch.Tensor:
        enc, keys, pad, state = self.encode(src)
        steps = int((~pad).sum(1).max().item() * max_ratio) + extra
        token = torch.full((src.shape[0], 1), BOS, dtype=torch.long, device=src.device)
        finished = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        out = []
        for _ in range(steps):
            dec, state = self.decoder(self.embed(token), state)
            nxt = self._attend(dec, enc, keys, pad)[:, -1].argmax(-1).masked_fill(finished, PAD)
            out.append(nxt)
            finished |= nxt.eq(EOS)
            if finished.all():
                break
            token = nxt.unsqueeze(1)
        return torch.stack(out, 1)
