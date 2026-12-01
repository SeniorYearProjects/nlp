"""Run: python -m tests.test_text"""

from franco import text as T


def test_script_filters() -> None:
    assert T.is_testlike("ana 3ayez el book da", "أنا عايز البوك دا")
    assert not T.is_testlike("ana عايز", "أنا عايز"), "Arabic in the input"
    assert not T.is_testlike("el book", "ال book"), "Latin in the output"
    assert T.is_testlike("2 x 3 = 6", "٢ × ٣ = 6"), "digits and symbols are neither script"
    assert T.strip_latin("ال book café ×") == "ال   ×"


if __name__ == "__main__":
    test_script_filters()
    print("ALL TESTS PASSED")
