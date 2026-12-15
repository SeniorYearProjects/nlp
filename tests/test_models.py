"""Sanity checks for the seq2seq models and batching. Run: python -m tests.test_models"""

import numpy as np
import torch
import torch.nn.functional as F

from franco import text as T
from franco.corpus import EncodedCorpus, collate, token_batches
from franco.decoding import beam_nbest, beam_search, greedy_with_stats, score_targets
from franco.inference import Transliterator, build_vocab_map, mbr_choice
from franco.models import build_model
from franco.vocab import BOS, EOS, PAD, CharVocab

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB = 40


def random_corpus(n: int, rng: np.random.Generator) -> EncodedCorpus:
    lengths = rng.integers(3, 25, size=n)
    seqs = [rng.integers(4, VOCAB, size=k).astype(np.uint16) for k in lengths]
    ids = np.concatenate(seqs)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return EncodedCorpus(ids, offsets, ids.copy(), offsets.copy())


def test_batches_cover_every_index_once() -> None:
    corpus = random_corpus(5000, np.random.default_rng(0))
    seen = np.concatenate(list(token_batches(corpus, 2000, np.random.default_rng(1), chunk=1200)))
    assert sorted(seen.tolist()) == list(range(len(corpus)))
    src, dec_in, dec_out = collate(corpus, np.array([0, 1, 2]))
    assert dec_in[:, 0].eq(BOS).all() and src.shape[0] == 3
    part = corpus.take(np.array([5, 2]))
    assert len(part) == 2 and part.src(0).tolist() == corpus.src(5).tolist() and part.tgt(1).tolist() == corpus.tgt(2).tolist()


def tiny(kind: str) -> torch.nn.Module:
    config = dict(dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128, dropout=0.0) if kind == "transformer" else dict(emb=32, hidden=64, dropout=0.0)
    return build_model(kind, vocab_size=VOCAB, **config).to(DEVICE)


def test_lstm_feature_variants() -> None:
    space = 5
    src = torch.tensor([[7, 8, space, 9, 7, 8, EOS], [7, 8, space, 7, 8, EOS, PAD]], device=DEVICE)
    dec_in = torch.randint(4, VOCAB, (2, 5), device=DEVICE)
    for features in ("embed", "onehot", "ngram", "charword"):
        model = build_model("lstm", vocab_size=VOCAB, emb=32, hidden=64, dropout=0.0, features=features, space_id=space,
                            ngram_buckets=1024, word_buckets=4096, word_emb=16).to(DEVICE)
        assert model(src, dec_in).shape == (2, 5, VOCAB), features
        assert model.greedy(src).shape[0] == 2, features
    words = model.word_ids(src)
    assert words[0, 0] == words[0, 1] == words[1, 0] == words[1, 4], "same word must hash the same everywhere"
    assert words[0, 3] != words[0, 0] and words[0, 2] == 0 and words[0, 6] == 0


def test_incremental_decoding_matches_full_pass() -> None:
    for kind, cfg in (
        ("transformer", dict(dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128, dropout=0.0)),
        ("conformer", dict(dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128, conv_kernel=5, conv_layers=1, dropout=0.0)),
    ):
        model = build_model(kind, vocab_size=VOCAB, **cfg).to(DEVICE).eval()
        src = torch.randint(4, VOCAB, (2, 9), device=DEVICE)
        src[1, 6:] = PAD
        dec_in = torch.randint(4, VOCAB, (2, 7), device=DEVICE)
        dec_in[:, 0] = BOS
        with torch.no_grad():
            full = model(src, dec_in)
            memory, src_pad = model.encode(src)
            cache = [{"self": {}, "cross": {}} for _ in model.decoder]
            steps = [model.decode(dec_in[:, t:t + 1], memory, src_pad, cache, offset=t) for t in range(dec_in.shape[1])]
        assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4), (kind, (full - torch.cat(steps, 1)).abs().max())
        greedy = [[t for t in row if t not in (EOS, PAD)] for row in model.greedy(src).tolist()]
        assert beam_search([model], src, beam=1) == greedy, f"{kind}: beam=1 differs from greedy"
        g_hyps, g_stats = greedy_with_stats([model], src)
        assert g_hyps == greedy and len(g_stats) == src.shape[0], f"{kind}: greedy_with_stats mismatch"
        # Shared cross-KV full-sequence decoding matches repeated-memory forward
        dec_beam = dec_in.repeat_interleave(3, 0)
        with torch.no_grad():
            ref_rep = model(src.repeat_interleave(3, 0), dec_beam)
            shared = model.decode(dec_beam, memory, src_pad)
        assert torch.allclose(ref_rep, shared, atol=1e-4), (kind, (ref_rep - shared).abs().max())


def train_copy_model(kind: str, corpus: EncodedCorpus, steps: int = 1500) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98))
    rng = np.random.default_rng(3)
    step = 0
    while step < steps:
        for idx in token_batches(corpus, 2000, rng):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = 1e-3 * min(1.0, step / 100)
            src, dec_in, dec_out = (t.to(DEVICE) for t in collate(corpus, idx))
            loss = F.cross_entropy(model(src, dec_in).reshape(-1, VOCAB), dec_out.reshape(-1), ignore_index=PAD)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 500 == 0:
                print(f"{kind} step {step}: loss {loss.item():.3f}", flush=True)
            if step >= steps:
                break
    return model.eval()


def exact_copies(hyps: list[list[int]], corpus: EncodedCorpus) -> int:
    return sum(h == corpus.tgt(i).tolist() for i, h in enumerate(hyps))


def test_models_learn_to_copy_and_decode() -> None:
    corpus = random_corpus(2000, np.random.default_rng(2))
    src, _, _ = collate(corpus, np.arange(64))
    src = src.to(DEVICE)
    models = {kind: train_copy_model(kind, corpus) for kind in ("transformer", "lstm")}
    for kind, model in models.items():
        greedy = [[t for t in row if t not in (EOS, PAD)] for row in model.greedy(src).tolist()]
        assert beam_search([model], src, beam=1) == greedy, f"{kind}: beam=1 differs from greedy"
        g_hyps, g_stats = greedy_with_stats([model], src)
        assert g_hyps == greedy and len(g_stats) == src.shape[0], f"{kind}: greedy_with_stats mismatch"
        # Shared cross-KV full-sequence decoding matches repeated-memory forward
        dec_beam = dec_in.repeat_interleave(3, 0)
        with torch.no_grad():
            ref_rep = model(src.repeat_interleave(3, 0), dec_beam)
            shared = model.decode(dec_beam, memory, src_pad)
        assert torch.allclose(ref_rep, shared, atol=1e-4), (kind, (ref_rep - shared).abs().max())
        beam4 = beam_search([model], src, beam=4)
        print(f"{kind}: exact copies greedy {exact_copies(greedy, corpus)}/64, beam4 {exact_copies(beam4, corpus)}/64")
        assert exact_copies(beam4, corpus) >= 48, f"{kind} failed to learn the copy task"
    ensemble = beam_search(list(models.values()), src, beam=4, alpha=0.6)
    print(f"ensemble: exact copies {exact_copies(ensemble, corpus)}/64")
    assert exact_copies(ensemble, corpus) >= 48
    weighted = beam_search(list(models.values()), src, beam=4, alpha=0.6, weights=[3.0, 1.0])
    print(f"weighted ensemble: exact copies {exact_copies(weighted, corpus)}/64")
    assert exact_copies(weighted, corpus) >= 48
    hyps, scores, _ = beam_nbest(list(models.values()), src, beam=4)
    top = [hyps[i * 4 + b] for i, b in enumerate(scores.argmax(1).tolist())]
    assert top == beam_search(list(models.values()), src, beam=4), "n-best top differs from beam search"
    banned = torch.arange(4, 20, device=DEVICE)
    constrained = beam_search(list(models.values()), src, beam=4, banned=banned)
    constrained += beam_nbest(list(models.values()), src, beam=4, banned=banned)[0]
    assert not {t for h in constrained for t in h} & set(banned.tolist()), "banned token emitted"


def test_mbr_prefers_consensus() -> None:
    assert mbr_choice(["aXc", "abc", "abc "], [-1.0, -1.2, -1.3]) == "abc"
    assert mbr_choice(["abc", "abd"], [0.0, float("-inf")]) == "abc"
    assert mbr_choice(["2021 سنة", "٢٠٢١ سنة", "٢٠٢١ عام"], [-1.0, -1.1, -0.9],
                      canonicalize=T.to_arabic_digits) == "٢٠٢١ سنة"


def test_conformer_beam_ensemble_and_hybrid() -> None:
    torch.manual_seed(7)
    cfg = dict(vocab_size=VOCAB, dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
               conv_kernel=5, conv_layers=1, dropout=0.0)
    m1 = build_model("conformer", **cfg).to(DEVICE).eval()
    m2 = build_model("conformer", **cfg).to(DEVICE).eval()
    # Mixed lengths to exercise active-batch compaction during beam search
    src = torch.full((8, 12), PAD, dtype=torch.long, device=DEVICE)
    for i, ln in enumerate((3, 5, 4, 10, 6, 11, 4, 9)):
        src[i, :ln] = torch.randint(4, VOCAB, (ln,), device=DEVICE)
        src[i, ln] = EOS
    hyps, scores, lengths = beam_nbest([m1, m2], src, beam=4, max_len=24)
    assert len(hyps) == 8 * 4 and scores.shape == (8, 4) and lengths.shape == (8, 4)
    forced1 = score_targets(m1, src, hyps)
    forced2 = score_targets(m2, src, hyps)
    ended = torch.tensor([len(h) < 24 for h in hyps], device=DEVICE).view(8, 4) & scores.isfinite()
    if ended.any():
        assert torch.allclose(0.5 * (forced1[ended] + forced2[ended]), scores[ended], atol=1e-3)
    vocab = CharVocab([chr(ord("a") + i) for i in range(VOCAB - 4)])
    tr = Transliterator([m1, m2], vocab, device=DEVICE, beam=4, alpha=0.6, mbr=True,
                        mbr_length_norm=True, hybrid_beam=True, hybrid_frac=0.5)
    outs = tr.pieces(["abc", "abc", "defgh", "ab"])
    assert len(outs) == 4 and outs[0] == outs[1] and tr.hybrid_redecoded >= 1


def test_cross_vocab_step_ensemble() -> None:
    torch.manual_seed(11)
    chars = [chr(ord("a") + i) for i in range(VOCAB - 4)]
    vocab_a = CharVocab(chars)
    # Permuted vocab B of the same size: permuting a model's embedding table must yield identical scores/hyps.
    perm_chars = chars[::-1]
    vocab_b = CharVocab(perm_chars)
    p2b = build_vocab_map(vocab_a, vocab_b, DEVICE)

    conf = build_model("conformer", vocab_size=len(vocab_a), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                       conv_kernel=5, conv_layers=1, dropout=0.0).to(DEVICE).eval()
    tf_a = build_model("transformer", vocab_size=len(vocab_a), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                       dropout=0.0).to(DEVICE).eval()
    tf_b = build_model("transformer", vocab_size=len(vocab_b), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                       dropout=0.0).to(DEVICE).eval()
    state_b = {k: v.clone() for k, v in tf_a.state_dict().items()}
    # Build B -> A inverse permutation to copy A's embeddings into B's index order
    b2a = build_vocab_map(vocab_b, vocab_a, DEVICE)
    state_b["embed.weight"] = tf_a.embed.weight.index_select(0, b2a)
    tf_b.load_state_dict(state_b)

    texts = ["abcde", "fghij", "klmno"]
    src_a = torch.tensor([[*vocab_a.encode(t).tolist(), EOS] for t in texts], dtype=torch.long, device=DEVICE)
    src_b = torch.tensor([[*vocab_b.encode(t).tolist(), EOS] for t in texts], dtype=torch.long, device=DEVICE)
    h_ref, s_ref, l_ref = beam_nbest([conf, tf_a], src_a, beam=4, max_len=20, weights=[3.0, 1.0])
    h_x, s_x, l_x = beam_nbest([conf, tf_b], [src_a, src_b], beam=4, max_len=20, weights=[3.0, 1.0],
                               vocab_maps=[None, p2b])
    assert h_x == h_ref and torch.equal(l_x, l_ref) and torch.allclose(s_x, s_ref, atol=1e-4)

    # Smaller secondary vocab (missing some chars from vocab_a) + aux_max_len gating via Transliterator
    vocab_small = CharVocab(chars[:20])
    tf_small = build_model("transformer", vocab_size=len(vocab_small), dim=64, heads=4, enc_layers=2, dec_layers=2,
                           ff=128, dropout=0.0).to(DEVICE).eval()
    tr = Transliterator([conf], vocab_a, device=DEVICE, beam=3, mbr=True, weights=[3.0],
                        aux_models=[tf_small], aux_vocab=vocab_small, aux_weights=[1.0], aux_max_len=6)
    outs = tr.pieces(["abcd", "abcdefghij"])
    assert len(outs) == 2


def test_reverse_collate_and_forced_scores() -> None:
    corpus = random_corpus(50, np.random.default_rng(3))
    idx = np.array([4, 7])
    _, dec_in, dec_out = collate(corpus, idx, reverse=True)
    t = corpus.tgt(7)[::-1].tolist()
    assert dec_out[1, :len(t)].tolist() == t and dec_out[1, len(t)] == EOS and dec_in[1, 1:len(t) + 1].tolist() == t

    torch.manual_seed(0)
    model = tiny("transformer").eval()
    src, _, _ = collate(corpus, np.arange(6))
    src = src.to(DEVICE)
    hyps, scores, _ = beam_nbest([model], src, beam=3, max_len=30)
    forced = score_targets(model, src, hyps)
    alive = scores.isfinite()
    # beam scores of unfinished hypotheses miss the EOS term, so compare finished ones only
    ended = torch.tensor([len(h) < 30 for h in hyps], device=DEVICE).view_as(scores) & alive
    assert torch.allclose(forced[ended], scores[ended], atol=1e-3), (forced[ended], scores[ended])
    backward = score_targets(model, src, [h[::-1] for h in hyps], reverse=True)
    assert torch.allclose(backward, forced, atol=1e-4)


if __name__ == "__main__":
    test_batches_cover_every_index_once()
    test_lstm_feature_variants()
    test_incremental_decoding_matches_full_pass()
    test_models_learn_to_copy_and_decode()
    test_mbr_prefers_consensus()
    test_conformer_beam_ensemble_and_hybrid()
    test_cross_vocab_step_ensemble()
    test_reverse_collate_and_forced_scores()
    print("ALL TESTS PASSED")
