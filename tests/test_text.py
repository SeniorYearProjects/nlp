"""Run: python -m tests.test_text"""

import numpy as np

from franco import data as D
from franco import text as T
from franco.augment import FrancoAugmentor, augment_franco_text
from franco.vocab import UNK, CharVocab


def test_script_filters() -> None:
    assert T.is_testlike("ana 3ayez el book da", "أنا عايز البوك دا")
    assert not T.is_testlike("ana عايز", "أنا عايز"), "Arabic in the input"
    assert not T.is_testlike("el book", "ال book"), "Latin in the output"
    assert T.is_testlike("2 x 3 = 6", "٢ × ٣ = 6"), "digits and symbols are neither script"
    assert T.strip_latin("ال book café ×") == "ال   ×"


def test_pack_lines() -> None:
    src = "Sentence one. Sentence two. Sentence three."
    tgt = "جملة واحد. جملة اتنين. جملة تلاتة."
    assert len(D.segment_pair(src, tgt, 512, pack_lines=False)) == 3
    assert D.segment_pair(src, tgt, 512, pack_lines=True) == [(src, tgt)]
    packed = D.segment_pair(src, tgt, 30, pack_lines=True)
    assert len(packed) == 2 and packed[0][0] == "Sentence one. Sentence two."


def test_pack_paragraphs() -> None:
    lines = [
        ("ana 3ayez aro7 el bet.", "أنا عايز أروح البيت."),
        ("el gaw gamil el naharda.", "الجو جميل النهاردة."),
        ("ana عايز حاجة", "أنا عايز حاجة"),  # non-testlike: must not merge with clean lines
        ("kalam tany geded.", "كلام تاني جديد."),
        ("w kaman gomla.", "وكمان جملة."),
    ]
    packed, rej = D.pack_paragraphs(lines, max_len=120)
    assert not rej
    assert len(packed) == 3
    assert packed[0] == ("ana 3ayez aro7 el bet. el gaw gamil el naharda.", "أنا عايز أروح البيت. الجو جميل النهاردة.")
    assert packed[1] == ("ana عايز حاجة", "أنا عايز حاجة")
    assert packed[2] == ("kalam tany geded. w kaman gomla.", "كلام تاني جديد. وكمان جملة.")
    # Respects max_len bound
    tight, _ = D.pack_paragraphs(lines[:2], max_len=30)
    assert len(tight) == 2
    # Deterministic coin flip independent of split_of
    flags = [D.choose_paragraph_pack(i, seed=13, frac=0.5) for i in range(1000)]
    assert 420 < sum(flags) < 580


def test_franco_augmentation() -> None:
    vocab = CharVocab(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?"))
    aug = FrancoAugmentor(vocab, prob=1.0, max_len=256)
    sample = "Ana kharagto shwaya 5amsa fel 2024 w 50 geneh shoukran"
    ids = vocab.encode(sample)
    rng = np.random.default_rng(42)
    changed = 0
    for _ in range(50):
        out_ids = aug(ids, rng)
        assert not np.any(out_ids == UNK)
        out_text = vocab.decode(out_ids)
        assert "2024" in out_text and " 50 " in out_text, f"standalone numbers corrupted: {out_text}"
        if out_text != sample:
            changed += 1
    assert changed >= 30, f"expected frequent augmentation, got {changed}/50"
    assert augment_franco_text("2025 50 800", np.random.default_rng(0)) == "2025 50 800"


if __name__ == "__main__":
    test_script_filters()
    test_pack_lines()
    test_pack_paragraphs()
    test_franco_augmentation()
    print("ALL TESTS PASSED")
