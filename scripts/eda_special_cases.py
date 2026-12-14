import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

from rapidfuzz.distance import Levenshtein

from franco import data as D
from franco import text as T

csv.field_size_limit(sys.maxsize)

_URL = re.compile(r"https?://|www\.|\b[\w.+-]+@[\w-]+\.\w+")
_NUMBER = re.compile(r"(?<![A-Za-z0-9'])\d+(?:[.,:/]\d+)*(?![A-Za-z0-9'])")
_WESTERN_DIGIT = re.compile(r"[0-9]")
_INDIC_DIGIT = re.compile(r"[\u0660-\u0669\u06F0-\u06F9]")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s", re.MULTILINE)
_DIACRITIC = re.compile("[\u064B-\u0652]")
_ENGLISH = re.compile(r"\b(?:the|and|of|is|are|was|were|with|that|this|which|from)\b", re.IGNORECASE)
_WORD = re.compile(r"\S+")

# name: (what it is, what the pipeline does with it)
CLUSTERS = {
    "lines_match_exactly": ("Franco and Egyptian have the same number of lines", "pair line by line"),
    "lines_match_without_blanks": ("same number of lines only after dropping blank lines", "drop blank lines, then pair"),
    "lines_misaligned": ("different number of non-blank lines (split, merged, added or missing lines)",
                         "skip the record for training"),
    "arabic_lines_added": ("Egyptian has more non-blank lines than Franco (extra titles, cut-off Franco)",
                           "skip for training; unrecoverable at test time"),
    "arabic_lines_missing": ("Egyptian has fewer non-blank lines than Franco (merged or dropped lines)",
                             "skip for training"),
    "arabic_in_franco": ("Franco side contains Arabic script", "drop those segments (test input is Latin only)"),
    "latin_in_egyptian": ("Egyptian side keeps Latin letters (English words, names, URLs)",
                          "drop those segments and ban Latin output (test output is Arabic only)"),
    "url_or_email": ("Franco contains a URL or e-mail address", "keep; transliterated like other text"),
    "standalone_numbers": ("Franco contains numbers that are numbers, not letter digits", "keep digits as characters"),
    "numbers_as_words": ("Franco has numbers but Egyptian has no digits at all (numbers spelled out)",
                         "keep; the model follows the majority (digits stay digits)"),
    "indic_digits": ("Egyptian writes numbers with Arabic-Indic digits", "output Western digits (the majority)"),
    "english_sentences": ("Franco contains English sentences (3+ English function words)",
                          "keep when the target is Arabic script: English is transliterated phonetically"),
    "bullets_or_numbered_lists": ("lines start with -, * or 1.", "keep; markers are copied"),
    "emoji_or_symbols": ("emoji or pictographic symbols", "keep; rare symbols are copied through <unk>"),
    "diacritics_in_egyptian": ("Egyptian has short-vowel marks, almost all tanween on adverbs (جداً, أيضاً)",
                               "keep; the model learns them per word"),
    "model_chatter": ("LLM chatter such as 'Here is the transliteration'", "drop (none found)"),
    "empty_side": ("one side is empty", "drop"),
}


def flags(franco: str, egyptian: str) -> dict[str, bool]:
    _, mode = D.align_lines(D.Record(0, franco, egyptian))
    src_lines = sum(1 for line in franco.split("\n") if line.strip())
    tgt_lines = sum(1 for line in egyptian.split("\n") if line.strip())
    numbers = _NUMBER.search(franco) is not None
    return {
        "test_like": T.is_testlike(franco, egyptian),
        "lines_match_exactly": mode == "exact",
        "lines_match_without_blanks": mode == "nonblank",
        "lines_misaligned": mode == "misaligned",
        "arabic_lines_added": mode == "misaligned" and tgt_lines > src_lines,
        "arabic_lines_missing": mode == "misaligned" and tgt_lines < src_lines,
        "arabic_in_franco": T.has_arabic(franco),
        "latin_in_egyptian": T.has_latin(egyptian),
        "url_or_email": _URL.search(franco) is not None,
        "standalone_numbers": numbers,
        "numbers_as_words": numbers and not _WESTERN_DIGIT.search(egyptian) and not _INDIC_DIGIT.search(egyptian),
        "indic_digits": _INDIC_DIGIT.search(egyptian) is not None,
        "english_sentences": len(_ENGLISH.findall(franco)) >= 3,
        "bullets_or_numbered_lists": _BULLET.search(franco) is not None,
        "emoji_or_symbols": _EMOJI.search(franco) is not None or _EMOJI.search(egyptian) is not None,
        "diacritics_in_egyptian": _DIACRITIC.search(egyptian) is not None,
        "model_chatter": T.is_chatter(franco) or T.is_chatter(egyptian),
        "empty_side": not franco.strip() or not egyptian.strip(),
    }


def conventions(egyptian: str) -> Counter:
    """Spelling choices the references make inconsistently: hamza on a word-initial alef (the article excluded),
    word-final taa marbuta against haa, word-final alef maqsura against yaa."""
    c = Counter(chars=len(egyptian), diacritics=len(_DIACRITIC.findall(egyptian)))
    for word in _WORD.findall(_DIACRITIC.sub("", egyptian)):
        word = word.strip(".,!?\u061F\u060C:;\"'()")
        if not word:
            continue
        if word[0] in "اأإآ" and not word.startswith("ال"):
            c["initial_alef"] += 1
            c["initial_alef_with_hamza"] += word[0] != "ا"
        if word[-1] in "ةه":
            c["final_ta_or_ha"] += 1
            c["final_ta_marbuta"] += word[-1] == "ة"
        if word[-1] in "ىي":
            c["final_ya_or_maqsura"] += 1
            c["final_alef_maqsura"] += word[-1] == "ى"
    return c


def scan(record: D.Record) -> tuple[int, dict[str, bool], Counter, int]:
    return record.id, flags(record.franco, record.egyptian), conventions(record.egyptian), len(record.egyptian)


def short(text: str, n: int = 160) -> str:
    text = " / ".join(line.strip() for line in text.split("\n") if line.strip())
    return text if len(text) <= n else text[:n] + "..."


def heldout_errors(path: str, hyps_path: str) -> dict:
    """Row and character-error shares per cluster on a held-out CSV with references, scored against a system's
    output. 'cut_off' marks rows whose reference is over 10% longer than the output: text the input never had."""
    with open(hyps_path, newline="", encoding="utf-8") as fh:
        hyps = {row["ID"]: row["Egyptian"] for row in csv.DictReader(fh)}
    rows, errors, chars = Counter(), Counter(), Counter()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ref, hyp = row["Egyptian"].strip(), hyps[row["ID"]].strip()
            f = flags(row["Franco"], row["Egyptian"])
            f["cut_off"] = len(ref) > 1.1 * len(hyp)
            f["all"] = True
            e = Levenshtein.distance(hyp, ref)
            for name, on in f.items():
                if on:
                    rows[name] += 1
                    errors[name] += e
                    chars[name] += len(ref)
    total_rows, total_errors = rows["all"], errors["all"]
    return {name: {"rows": rows[name], "row_share": rows[name] / total_rows, "error_share": errors[name] / total_errors,
                   "cer": errors[name] / max(1, chars[name])} for name in rows}


def chart(summary: dict, heldout: dict | None, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in CLUSTERS if n not in ("model_chatter", "empty_side")]
    fig, ax = plt.subplots(figsize=(9, 7))
    y = range(len(names))
    for offset, key, label in ((0.2, "share_all", "all records"), (-0.2, "share_test_like", "test-shaped records")):
        shares = [100 * summary["clusters"][n][key] for n in names]
        ax.barh([i - offset for i in y], shares, 0.4, label=label)
        for i, v in zip(y, shares):
            ax.text(v + 0.5, i - offset, f"{v:.1f}%", va="center", fontsize=7)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.legend(loc="center right")
    ax.set_xlabel(f"% of records ({summary['records']:,} in all, {summary['test_like_records']:,} test-shaped)")
    ax.set_title("Special cases in dataset.csv")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "special_cases.png"), dpi=150)
    plt.close(fig)

    if heldout:
        names = [n for n in ("cut_off", "lines_misaligned", "lines_match_without_blanks", "lines_match_exactly",
                             "bullets_or_numbered_lists", "indic_digits", "numbers_as_words", "english_sentences",
                             "emoji_or_symbols") if n in heldout]
        fig, ax = plt.subplots(figsize=(9, 5))
        y = range(len(names))
        ax.barh([i + 0.2 for i in y], [100 * heldout[n]["row_share"] for n in names], 0.4, label="% of held-out rows")
        ax.barh([i - 0.2 for i in y], [100 * heldout[n]["error_share"] for n in names], 0.4,
                label="% of character errors")
        ax.set_yticks(list(y), names)
        ax.invert_yaxis()
        ax.legend()
        ax.set_title("Where the final system's errors come from (held-out test-like rows)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "error_sources.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and size the special cases in dataset.csv, and (optionally) "
                                                 "how much of a held-out system's error each one causes.")
    parser.add_argument("--csv", default="dataset.csv")
    parser.add_argument("--heldout", help="held-out CSV with ID, Franco, Egyptian")
    parser.add_argument("--hyps", help="the system's submission CSV (ID, Egyptian) for --heldout")
    parser.add_argument("--clean-summary", help="summary.json from clean_pairs.py (segment-level filters)")
    parser.add_argument("--out", default="results/eda")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    counts, counts_testlike, conv = Counter(), Counter(), Counter()
    examples: dict[str, int] = {}
    records = test_like = 0
    with Pool(args.workers) as pool:
        for rid, f, c, _ in pool.imap(scan, D.read_records(args.csv), chunksize=256):
            records += 1
            test_like += f["test_like"]
            conv.update(c)
            for name in CLUSTERS:
                if f[name]:
                    counts[name] += 1
                    counts_testlike[name] += f["test_like"]
                    examples.setdefault(name, rid)

    wanted = set(examples.values())
    texts = {r.id: r for r in D.read_records(args.csv) if r.id in wanted}
    summary = {
        "records": records,
        "test_like_records": test_like,
        "clusters": {name: {
            "what": what, "rule": rule, "records": counts[name], "share_all": counts[name] / records,
            "share_test_like": counts_testlike[name] / max(1, test_like),
            "example": None if name not in examples else {
                "id": examples[name], "franco": short(texts[examples[name]].franco),
                "egyptian": short(texts[examples[name]].egyptian)},
        } for name, (what, rule) in CLUSTERS.items()},
        "spelling_conventions": {
            "word_initial_alef_with_hamza": conv["initial_alef_with_hamza"] / max(1, conv["initial_alef"]),
            "word_final_taa_marbuta_vs_haa": conv["final_ta_marbuta"] / max(1, conv["final_ta_or_ha"]),
            "word_final_alef_maqsura_vs_yaa": conv["final_alef_maqsura"] / max(1, conv["final_ya_or_maqsura"]),
            "diacritics_per_1000_chars": 1000 * conv["diacritics"] / max(1, conv["chars"]),
        },
    }
    if args.clean_summary:
        with open(args.clean_summary) as fh:
            summary["segment_filters"] = json.load(fh)["train"]
    heldout = heldout_errors(args.heldout, args.hyps) if args.heldout and args.hyps else None
    if heldout:
        summary["heldout_error_sources"] = heldout
    with open(os.path.join(args.out, "special_cases.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    chart(summary, heldout, args.out)

    print(f"{records:,} records, {test_like:,} test-like ({test_like / records:.1%})")
    for name, c in summary["clusters"].items():
        print(f"{name:28s} {c['records']:>8,}  {c['share_all']:6.1%} of all  {c['share_test_like']:6.1%} of test-like")
    print(json.dumps(summary["spelling_conventions"]))
    if heldout:
        for name, h in sorted(heldout.items(), key=lambda kv: -kv[1]["error_share"]):
            print(f"heldout {name:28s} rows {h['row_share']:6.1%}  errors {h['error_share']:6.1%}  cer {h['cer']:.2%}")


if __name__ == "__main__":
    main()
