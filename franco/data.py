import csv
import hashlib
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from franco import text as T

csv.field_size_limit(sys.maxsize)

EXPECTED_HEADER = ["ID", "Franco", "Egyptian"]


@dataclass(frozen=True)
class Record:
    id: int
    franco: str
    egyptian: str


def read_records(path: str, limit: int | None = None) -> Iterator[Record]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != EXPECTED_HEADER:
            raise ValueError(f"unexpected header: {header}")
        for n, row in enumerate(reader):
            if limit is not None and n >= limit:
                return
            if len(row) == 3:
                yield Record(int(row[0]), row[1], row[2])


def split_of(record_id: int, seed: int, dev_frac: float, test_frac: float) -> str:
    bucket = int(hashlib.md5(f"{seed}:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < dev_frac:
        return "dev"
    if bucket < dev_frac + test_frac:
        return "test"
    return "train"


def choose_paragraph_pack(record_id: int, seed: int, frac: float) -> bool:
    """Deterministic per-record coin flip independent of split_of, for mixing paragraph-packed and line-packed data."""
    if frac <= 0.0:
        return False
    if frac >= 1.0:
        return True
    bucket = int(hashlib.md5(f"para:{seed}:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < frac


def align_lines(record: Record) -> tuple[list[tuple[str, str]], str]:
    src_lines = record.franco.split("\n")
    tgt_lines = record.egyptian.split("\n")
    mode = "exact"
    if len(src_lines) != len(tgt_lines):
        src_lines = [line for line in src_lines if line.strip()]
        tgt_lines = [line for line in tgt_lines if line.strip()]
        if len(src_lines) != len(tgt_lines):
            return [], "misaligned"
        mode = "nonblank"
    pairs = [(s.strip(), t.strip()) for s, t in zip(src_lines, tgt_lines)]
    return [(s, t) for s, t in pairs if s or t], mode


def _paired_pieces(src: str, tgt: str, src_break: re.Pattern, tgt_break: re.Pattern) -> list[tuple[str, str]] | None:
    src_parts, _ = T.split_keep_separators(src, src_break)
    tgt_parts, _ = T.split_keep_separators(tgt, tgt_break)
    if len(src_parts) == len(tgt_parts) > 1:
        return list(zip(src_parts, tgt_parts))
    return None


def _pack_paired(pieces: list[tuple[str, str]], max_len: int) -> list[tuple[str, str]]:
    packed: list[tuple[str, str]] = []
    for s, t in pieces:
        if packed and max(len(packed[-1][0]) + 1 + len(s), len(packed[-1][1]) + 1 + len(t)) <= max_len:
            packed[-1] = (packed[-1][0] + " " + s, packed[-1][1] + " " + t)
        else:
            packed.append((s, t))
    return packed


def segment_pair(src: str, tgt: str, max_len: int, pack_lines: bool = False) -> list[tuple[str, str]]:
    if pack_lines and max(len(src), len(tgt)) <= max_len:
        return [(src, tgt)]
    pieces = _paired_pieces(src, tgt, T.SENTENCE_BREAK, T.SENTENCE_BREAK) or [(src, tgt)]
    if not pack_lines:
        out = []
        for s, t in pieces:
            if max(len(s), len(t)) > max_len:
                out.extend(_paired_pieces(s, t, T.COMMA_BREAK_SRC, T.COMMA_BREAK_TGT) or [(s, t)])
            else:
                out.append((s, t))
        return out
    out: list[tuple[str, str]] = []
    cur: tuple[str, str] | None = None
    for s, t in pieces:
        if max(len(s), len(t)) > max_len:
            if cur is not None:
                out.append(cur)
                cur = None
            sub = _paired_pieces(s, t, T.COMMA_BREAK_SRC, T.COMMA_BREAK_TGT) or [(s, t)]
            out.extend(_pack_paired(sub, max_len))
        elif cur is not None and max(len(cur[0]) + 1 + len(s), len(cur[1]) + 1 + len(t)) <= max_len:
            cur = (cur[0] + " " + s, cur[1] + " " + t)
        else:
            if cur is not None:
                out.append(cur)
            cur = (s, t)
    if cur is not None:
        out.append(cur)
    return out


def reject_reason(src: str, tgt: str, max_len: int) -> str | None:
    if not src or not tgt:
        return "empty_side"
    if T.is_chatter(src):
        return "chatter"
    if max(len(src), len(tgt)) > max_len:
        return "too_long"
    if len(src) >= 15 and not 0.45 <= len(tgt) / len(src) <= 1.5:
        return "length_ratio"
    return None


def pack_paragraphs(line_pairs: list[tuple[str, str]], max_len: int, sep: str = " "
                    ) -> tuple[list[tuple[str, str]], list[str]]:
    """Packs consecutive aligned lines of a record into space-joined paragraphs up to max_len characters, matching
    single-line test.csv paragraphs. Breaks runs across rejected lines or script-cleanliness boundaries so clean
    test-shaped lines are never contaminated by noisy neighbors."""
    packed: list[tuple[str, str]] = []
    rejected: list[str] = []
    cur: tuple[str, str] | None = None
    cur_clean: bool | None = None

    def flush() -> None:
        nonlocal cur, cur_clean
        if cur is not None:
            packed.append(cur)
            cur = None
            cur_clean = None

    for src, tgt in line_pairs:
        for s, t in segment_pair(T.nfc(src), tgt, max_len, pack_lines=True):
            s, t = s.strip(), t.strip()
            reason = reject_reason(s, t, max_len)
            if reason:
                rejected.append(reason)
                flush()
                continue
            clean = T.is_testlike(s, t)
            if (cur is not None and cur_clean == clean
                    and max(len(cur[0]) + len(sep) + len(s), len(cur[1]) + len(sep) + len(t)) <= max_len):
                cur = (cur[0] + sep + s, cur[1] + sep + t)
            else:
                flush()
                cur, cur_clean = (s, t), clean
    flush()
    return packed, rejected


def map_lines(text: str, line_fn: Callable[[str], str]) -> str:
    return "\n".join(line_fn(line) for line in text.split("\n"))
