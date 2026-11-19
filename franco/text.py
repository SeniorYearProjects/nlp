import re
import unicodedata

SENTENCE_BREAK = re.compile(r"(?<=[.!?\u061F])(\s+)")
COMMA_BREAK_SRC = re.compile(r"(?<=,)(\s+)")
COMMA_BREAK_TGT = re.compile(r"(?<=[,\u060C])(\s+)")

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
