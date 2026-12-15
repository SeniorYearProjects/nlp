"""Run: python -m tests.test_text"""

from franco import data as D
from franco import text as T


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


def test_arabic_digits_and_punct() -> None:
    assert T.to_arabic_digits("2021 و ۱۲۳") == "٢٠٢١ و ١٢٣"
    assert T.to_arabic_punct("17,000, eh? 50%;", keep_numeric_comma=False) == "17،000، eh؟ 50٪؛"
    assert T.to_arabic_punct("17,000, eh? 50%;", keep_numeric_comma=True) == "17,000، eh؟ 50٪؛"
    assert T.to_arabic_punct(T.to_arabic_digits("7,835,775, ok?"), keep_numeric_comma=True) == "٧,٨٣٥,٧٧٥، ok؟"
    assert T.nfc("cafe\u0301") == "café"


if __name__ == "__main__":
    test_script_filters()
    test_pack_lines()
    test_arabic_digits_and_punct()
    print("ALL TESTS PASSED")
