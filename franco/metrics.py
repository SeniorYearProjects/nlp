from rapidfuzz.distance import Levenshtein


def score(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """CER/WER both pooled over all records and averaged per record, plus exact match."""
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses vs {len(references)} references")
    char_edits = char_total = word_edits = word_total = exact = 0
    cer_sum = wer_sum = 0.0
    for hyp, ref in zip(hypotheses, references):
        hyp_words, ref_words = hyp.split(), ref.split()
        ce = Levenshtein.distance(hyp, ref)
        we = Levenshtein.distance(hyp_words, ref_words)
        char_edits += ce
        char_total += len(ref)
        word_edits += we
        word_total += len(ref_words)
        cer_sum += ce / len(ref) if ref else float(bool(hyp))
        wer_sum += we / len(ref_words) if ref_words else float(bool(hyp_words))
        exact += hyp == ref
    n = max(1, len(references))
    return {
        "cer_pooled": char_edits / max(1, char_total),
        "cer_mean": cer_sum / n,
        "wer_pooled": word_edits / max(1, word_total),
        "wer_mean": wer_sum / n,
        "exact_match": exact / n,
        "records": len(references),
    }
