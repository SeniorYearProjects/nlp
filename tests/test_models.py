"""Sanity checks for the seq2seq models and batching. Run: python -m tests.test_models"""

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from franco.corpus import EncodedCorpus, collate, token_batches
from franco.decoding import VocabMap, beam_nbest, beam_search, score_targets
from franco.inference import Transliterator, mbr_choice
from franco.models import build_model, load_model, save_checkpoint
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
        ("conformer", dict(dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128, conv_kernel=7, conv_layers=2,
                           qk_norm=True, cross_rope=False, conv_glu=True, dec_conv_kernel=5, dropout=0.0)),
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
        assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4), (kind, cfg, (full - torch.cat(steps, 1)).abs().max())
        greedy = [[t for t in row if t not in (EOS, PAD)] for row in model.greedy(src).tolist()]
        beam1 = [[t for t in row if t != PAD] for row in beam_search([model], src, beam=1)]
        assert beam1 == greedy, f"{kind}: beam=1 differs from greedy"
        # Verify beam reordering (including decoder causal conv cache) matches teacher-forced scores.
        hyps, scores, _ = beam_nbest([model], src, beam=4, max_len=20)
        forced = score_targets(model, src, hyps)
        ended = torch.tensor([len(h) < 20 for h in hyps], device=DEVICE).view_as(scores) & scores.isfinite()
        if ended.any():
            assert torch.allclose(forced[ended], scores[ended], atol=1e-3), (kind, forced[ended], scores[ended])
        # Verify checkpoint save/load round-trip preserves v2 and v3 configs.
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "m.pt")
            save_checkpoint(ckpt, model, kind)
            loaded, _ = load_model(ckpt, device=DEVICE)
            loaded.eval()
            with torch.no_grad():
                assert torch.allclose(model(src, dec_in), loaded(src, dec_in), atol=1e-5)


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
        beam1 = [[t for t in row if t != PAD] for row in beam_search([model], src, beam=1)]
        assert beam1 == greedy, f"{kind}: beam=1 differs from greedy"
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


def test_cross_vocab_ensemble_and_diverse_chunk_mbr() -> None:
    torch.manual_seed(7)
    primary_chars = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?أبجدهوز")
    secondary_chars = list("zyxwvutsrqponmlkjihgfedcba .,!?أبجد@#")
    v_primary = CharVocab(primary_chars)
    v_secondary = CharVocab(secondary_chars)

    # VocabMap mathematical invariants
    vmap = VocabMap(v_primary.itos, v_secondary.itos, device=DEVICE)
    assert not vmap.same
    raw_logits = torch.randn(4, len(v_secondary), device=DEVICE)
    raw_logp = raw_logits.log_softmax(-1)
    mapped_prob = vmap.map_logprobs(raw_logp, prob_avg=True)
    assert mapped_prob.shape == (4, len(v_primary))
    assert torch.allclose(mapped_prob.exp().sum(-1), torch.ones(4, device=DEVICE), atol=1e-5)
    mapped_logp = vmap.map_logprobs(raw_logp, prob_avg=False)
    assert torch.isfinite(mapped_logp).all(), "missing primary chars must not become -inf under log-prob avg"

    cf = build_model("conformer", vocab_size=len(v_primary), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                     conv_kernel=5, conv_layers=2, cross_rope=False, conv_glu=True, dec_conv_kernel=3, dropout=0.0).to(DEVICE).eval()
    tf = build_model("transformer", vocab_size=len(v_secondary), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                     dropout=0.0).to(DEVICE).eval()
    r2l = build_model("conformer", vocab_size=len(v_primary), dim=64, heads=4, enc_layers=2, dec_layers=2, ff=128,
                      conv_kernel=5, conv_layers=1, dropout=0.0).to(DEVICE).eval()

    # Cross-vocab ensemble with weight [1, 0] matches primary model alone
    texts = ["ana 3ayez a2ol.", "hello world 2025!"]
    t_single = Transliterator([cf], v_primary, device=DEVICE, beam=4, alpha=0.6, mbr=True, max_len=64, keep_nbest=True)
    t_zero = Transliterator([cf, tf], v_primary, model_vocabs=[v_primary, v_secondary], weights=[1.0, 0.0],
                            device=DEVICE, beam=4, alpha=0.6, mbr=True, max_len=64, keep_nbest=True)
    assert t_single.pieces(texts) == t_zero.pieces(texts)

    # Length normalization must actually affect MBR scores when alpha != 0
    t_a0 = Transliterator([cf], v_primary, device=DEVICE, beam=4, alpha=0.0, mbr=True, max_len=64, keep_nbest=True)
    t_a0.pieces(texts)
    assert t_single.nbest[0][1] != t_a0.nbest[0][1], "MBR alpha must length-normalize scores"

    # Cross-vocab ensemble under both log-prob avg and prob-avg + diverse beam + R2L reranker
    for prob_avg in (False, True):
        tr = Transliterator([cf, tf], v_primary, model_vocabs=[v_primary, v_secondary], weights=[4.0, 1.0],
                            device=DEVICE, beam=4, alpha=0.6, mbr=True, mbr_temp=0.8, prob_avg=prob_avg,
                            diversity_groups=2, diversity_penalty=0.5, rerankers=[r2l], rerank_weight=0.4,
                            rerank_sweep=[0.0, 0.4], max_len=64, pack_lines=True)
        out = tr.records(texts)
        assert len(out) == len(texts) and set(tr.sweep_outputs) == {0.0, 0.4}

    # Diverse beam search returns true unpenalized scores matching score_targets
    src = torch.randint(4, len(v_primary), (2, 10), device=DEVICE)
    hyps_std, scores_std, _ = beam_nbest([cf], src, beam=4, max_len=16)
    hyps_div, scores_div, _ = beam_nbest([cf], src, beam=4, max_len=16, diversity_groups=4, diversity_penalty=1.0)
    forced_div = score_targets(cf, src, hyps_div)
    ended_div = torch.tensor([len(h) < 16 for h in hyps_div], device=DEVICE).view_as(scores_div) & scores_div.isfinite()
    if ended_div.any():
        assert torch.allclose(forced_div[ended_div], scores_div[ended_div], atol=1e-3)
    assert len(hyps_div) == len(hyps_std) == 8

    # Multi-boundary chunk MBR on long single-line paragraphs + short lines
    long_para = " ".join([f"sentence number {i} is here." for i in range(12)])
    tr_chunk = Transliterator([cf], v_primary, device=DEVICE, beam=2, alpha=0.6, mbr=True,
                              max_len=40, pack_lines=True, chunk_mbr=True, chunk_views=3)
    outs = tr_chunk.records(["short line.", f"  {long_para}\n\nshort."])
    assert len(outs) == 2 and outs[1].startswith("  ") and outs[1].count("\n") == 2


if __name__ == "__main__":
    test_batches_cover_every_index_once()
    test_lstm_feature_variants()
    test_incremental_decoding_matches_full_pass()
    test_models_learn_to_copy_and_decode()
    test_mbr_prefers_consensus()
    test_reverse_collate_and_forced_scores()
    test_cross_vocab_ensemble_and_diverse_chunk_mbr()
    print("ALL TESTS PASSED")
