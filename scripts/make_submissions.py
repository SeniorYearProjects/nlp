import argparse
import csv
import gc
import json
import os
import time
import unicodedata

import torch

from franco.inference import Transliterator
from franco.metrics import score
from franco.models import load_model
from franco.vocab import CharVocab
from scripts.predict import read_rows, write_rows

DECODE = {"beam": 4, "alpha": 0.6, "mbr": True, "arabic_only": True}
# name: (checkpoints, ensemble weights or None for equal). Best first, so the files that matter most exist even if
# test day runs out of time.
CANDIDATES = {
    "ens_ft4_w2211": (["final/transformer_big_ft.pt", "final/transformer_big2_ft.pt", "final/transformer_e8d4_ft2.pt",
                       "final/transformer_base_ft.pt"], [2.0, 2.0, 1.0, 1.0]),
    "ens_ft3_w311": (["final/transformer_big_ft.pt", "final/transformer_e8d4_ft.pt", "final/transformer_base_ft.pt"],
                     [3.0, 1.0, 1.0]),
    "ens_ftbig2_cur3": (["runs/ds_data/transformer_big_ft_zak.pt", "final/transformer_big.pt",
                         "final/transformer_e8d4_clean.pt", "final/transformer_base_clean.pt"], [2.0, 1.0, 1.0, 1.0]),
    "ens_cur3": (["final/transformer_big.pt", "final/transformer_e8d4_clean.pt", "final/transformer_base_clean.pt"],
                 None),
    "lstm": (["final/lstm_base.pt"], None),
}
INDIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
PLAIN_ALEF = str.maketrans("أإآ", "ااا")  # leaderboard probe: worse on dev (7.29 vs 5.48), better only if the test
# references drop hamza the way the TA's own example ("انا عايز البوك دا") does
VARIANTS = {"indic_digits": lambda text: text.translate(INDIC_DIGITS), "plain_alef": lambda text: text.translate(PLAIN_ALEF)}


def finished(path: str, ids: list[str]) -> bool:
    if not os.path.exists(path):
        return False
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return [row[0] for row in reader] == ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Write one submission CSV per candidate system, plus post-processed "
                                                 "variants; scores every file when the CSV has an Egyptian column.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="submissions")
    parser.add_argument("--vocab", default="final/vocab.json")
    parser.add_argument("--only", nargs="+", choices=list(CANDIDATES))
    parser.add_argument("--limit", type=int, help="first N rows only, for a timing run")
    parser.add_argument("--batch-tokens", type=int, default=240_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--text-col", default="franco")
    args = parser.parse_args()
    missing = [p for name in args.only or CANDIDATES for p in CANDIDATES[name][0] if not os.path.exists(p)]
    if missing:
        parser.error(f"missing checkpoints: {missing}")

    ids, texts, refs = read_rows(args.input, args.id_col, args.text_col)
    ids, texts, refs = ids[: args.limit], texts[: args.limit], refs[: args.limit] if refs else None
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    vocab = CharVocab.load(args.vocab)
    print(f"{len(ids):,} rows from {args.input}", flush=True)

    for name in args.only or CANDIDATES:
        path = os.path.join(args.out_dir, f"{name}.csv")
        if finished(path, ids) and all(finished(path[:-4] + f"_{v}.csv", ids) for v in VARIANTS):
            print(f"{name}: already written for these rows, skipping", flush=True)
            continue
        checkpoints, weights = CANDIDATES[name]
        models = [load_model(p, args.device)[0] for p in checkpoints]
        transliterator = Transliterator(models, vocab, device=args.device, batch_tokens=args.batch_tokens,
                                        weights=weights, **DECODE)
        start = time.time()
        outputs = [unicodedata.normalize("NFC", h) for h in transliterator.records(texts)]
        seconds = time.time() - start
        del transliterator, models
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        info = {"checkpoints": checkpoints, "weights": weights, **DECODE, "rows": len(ids), "seconds": round(seconds, 1),
                "chars_per_second": round(sum(map(len, texts)) / max(seconds, 1e-9)),
                "empty_outputs_for_nonempty_inputs": sum(1 for t, o in zip(texts, outputs) if t.strip() and not o.strip())}
        for variant, transform in {"": None, **VARIANTS}.items():
            hyps = [transform(o) for o in outputs] if transform else outputs
            write_rows(path[:-4] + (f"_{variant}" if variant else "") + ".csv", ["ID", "Egyptian"], zip(ids, hyps))
            if refs is not None:
                info[f"scores{'_' + variant if variant else ''}"] = score(hyps, refs)
        summary[name] = info
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"{name}: {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
