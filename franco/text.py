import re
import unicodedata

SENTENCE_BREAK = re.compile(r"(?<=[.!?\u061F])(\s+)")
COMMA_BREAK_SRC = re.compile(r"(?<=,)(\s+)")
COMMA_BREAK_TGT = re.compile(r"(?<=[,\u060C])(\s+)")

# Character-class bodies; pyarrow also compiles them with RE2, so keep them to plain ranges.
ARABIC_SCRIPT = "\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
LATIN_LETTERS = "A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF"
_ARABIC = re.compile(f"[{ARABIC_SCRIPT}]")
_LATIN = re.compile(f"[{LATIN_LETTERS}]")

_CHATTER = re.compile(
    r"\bin arabizi\s*:|written (?:the|this) text in arabizi|as requested, keeping|"
    r"maximum output size|here is the (?:text|translation|transliteration)\b",
    re.IGNORECASE,
)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def split_keep_separators(text: str, pattern: re.Pattern) -> tuple[list[str], list[str]]:
    """`pattern` must have one capturing group around the separator."""
    parts = pattern.split(text)
    return parts[0::2], parts[1::2]


def is_chatter(text: str) -> bool:
    return _CHATTER.search(text) is not None


def has_arabic(text: str) -> bool:
    return _ARABIC.search(text) is not None


def has_latin(text: str) -> bool:
    return _LATIN.search(text) is not None


def strip_latin(text: str) -> str:
    return _LATIN.sub("", text)


def is_testlike(franco: str, egyptian: str) -> bool:
    """The hidden test set has only Latin-script input and only Arabic-script output."""
    return not has_arabic(franco) and not has_latin(egyptian)
