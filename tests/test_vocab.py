"""Run: python -m tests.test_vocab"""

from franco.vocab import CharVocab


def test_unknown_characters_pass_through() -> None:
    vocab = CharVocab(list("ab "))
    text = "a😀 b✨"
    ids = vocab.encode(text).tolist()
    assert vocab.unknown_chars(text) == "😀✨"
    assert vocab.decode(ids, vocab.unknown_chars(text)) == text
    assert vocab.decode(ids) == "a b"
    assert vocab.decode(ids, "😀") == "a😀 b"


if __name__ == "__main__":
    test_unknown_characters_pass_through()
    print("ALL TESTS PASSED")
