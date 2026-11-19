import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator

PREFIXES = {
    "el": "ال", "il": "ال", "al": "ال",
    "w": "و", "we": "و", "wa": "و",
    "l": "ل", "le": "ل", "li": "ل",
    "bel": "بال", "bil": "بال",
    "lel": "لل", "lil": "لل",
}
DIGRAPHS = {
    "3'": "غ", "7'": "خ", "9'": "ض", "6'": "ظ",
    "sh": "ش", "ch": "ش", "kh": "خ", "gh": "غ", "th": "ث", "dh": "ذ",
    "ou": "و", "oo": "و", "ee": "ي", "ei": "ي", "aa": "ا",
}
LETTERS = {
    "b": "ب", "t": "ت", "g": "ج", "j": "ج", "h": "ه", "d": "د", "r": "ر", "z": "ز", "s": "س",
    "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "w": "و", "y": "ي", "v": "ف",
    "p": "ب", "c": "ك", "x": "كس",
}
DIGIT_LETTERS = {"2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص"}
PUNCTUATION = {",": "،", "?": "؟", ";": "؛"}

_RUNS = re.compile(r"[A-Za-z0-9'’]+|[^A-Za-z0-9'’]+")
_WORDLIKE = re.compile(r"[A-Za-z0-9'’]+")
_HYPHEN_PREFIX = re.compile(r"^(el|il|al|w|we|wa|l|le|li|bel|bil|lel|lil)-(.+)$", re.IGNORECASE)
_ARTICLE_ON_ARABIC = re.compile(r"^(?:el|il|al)-?([\u0600-\u06FF].*)$", re.IGNORECASE)
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_URLISH = re.compile(r"://|www\.|@|\.(?:com|org|net|edu|gov|io)\b", re.IGNORECASE)
_ACRONYM = re.compile(r"^[A-Z][A-Z0-9]+$")
_EDGE_PUNCT = "\"'()[]{}«».,!?;:،؟؛…-"


def _digit_is_letter(word: str, i: int) -> bool:
    prev = word[i - 1] if i else ""
    nxt = word[i + 1] if i + 1 < len(word) else ""
    return prev.isalpha() or nxt.isalpha() or nxt == "'"


def _vowel(ch: str, i: int, n: int) -> str:
    if i == 0:
        return "إ" if ch in "ei" else "أ"
    if i == n - 1:
        if ch == "a":
            return "ة" if n > 3 else "ا"
        return "و" if ch in "ou" else "ي"
    return {"a": "ا", "e": "", "i": "ي", "o": "و", "u": "و"}[ch]


def rule_word(word: str) -> str:
    w = word.lower().replace("’", "'")
    out = []
    i, n = 0, len(w)
    while i < n:
        pair = w[i:i + 2]
        if pair in DIGRAPHS and not (pair == "aa" and i == 0):
            out.append(DIGRAPHS[pair])
            i += 2
            continue
        ch = w[i]
        if ch.isdigit():
            out.append(DIGIT_LETTERS.get(ch, ch) if _digit_is_letter(w, i) else ch)
        elif ch in "aeiou":
            out.append(_vowel(ch, i, n))
        else:
            out.append(LETTERS.get(ch, ch))
        i += 1
    return "".join(out)


def _passthrough(token: str) -> bool:
    core = token.strip(_EDGE_PUNCT)
    return bool(_ARABIC.search(token) or _URLISH.search(token) or (len(core) >= 2 and _ACRONYM.match(core)))


def _punct(run: str) -> str:
    return "".join(PUNCTUATION.get(c, c) for c in run)


class RuleTransliterator:
    name = "rules"

    def word(self, run: str) -> str:
        return rule_word(run)

    def token(self, token: str) -> str:
        if _passthrough(token):
            m = _ARTICLE_ON_ARABIC.match(token)
            return "ال" + m.group(1) if m else token
        m = _HYPHEN_PREFIX.match(token)
        if m:
            return PREFIXES[m.group(1).lower()] + self.token(m.group(2))
        return "".join(self.word(run) if _WORDLIKE.fullmatch(run) else _punct(run) for run in _RUNS.findall(token))

    def line(self, line: str) -> str:
        parts = re.split(r"(\s+)", line)
        out, prefix = [], ""
        for i in range(0, len(parts), 2):
            token = parts[i]
            sep = parts[i + 1] if i + 1 < len(parts) else ""
            nxt = parts[i + 2] if i + 2 < len(parts) else ""
            if token.lower() in PREFIXES and nxt and not _passthrough(nxt):
                prefix += PREFIXES[token.lower()]
                continue
            out.append(prefix + (self.token(token) if token else ""))
            prefix = ""
            out.append(sep)
        return "".join(out) + prefix


def _aligned_cores(src_token: str, tgt_token: str) -> Iterator[tuple[str, str]]:
    runs = [run for run in _RUNS.findall(src_token) if _WORDLIKE.fullmatch(run)]
    tgt_core = tgt_token.strip(_EDGE_PUNCT)
    if len(runs) == 1 and tgt_core and not _passthrough(src_token):
        yield runs[0].lower().replace("’", "'"), tgt_core


class LexiconTransliterator(RuleTransliterator):
    """Most frequent target word per Franco word, learned from segments whose word counts match."""

    name = "lexicon+rules"

    def __init__(self, lexicon: dict[str, str]):
        self.lexicon = lexicon

    def word(self, run: str) -> str:
        return self.lexicon.get(run.lower().replace("’", "'")) or rule_word(run)

    @classmethod
    def train(cls, pairs: Iterable[tuple[str, str]], min_count: int = 2) -> "LexiconTransliterator":
        counts: dict[str, Counter] = defaultdict(Counter)
        for src, tgt in pairs:
            src_tokens, tgt_tokens = src.split(), tgt.split()
            if len(src_tokens) != len(tgt_tokens):
                continue
            for s, t in zip(src_tokens, tgt_tokens):
                for key, value in _aligned_cores(s, t):
                    counts[key][value] += 1
        lexicon = {}
        for key, targets in counts.items():
            value, count = targets.most_common(1)[0]
            if count >= min_count:
                lexicon[key] = value
        return cls(lexicon)
