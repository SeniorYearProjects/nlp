import argparse
import json
import os
import time
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from franco import data as D
from franco import text as T

SEGMENT_SCHEMA = pa.schema([("record_id", pa.int32()), ("src", pa.string()), ("tgt", pa.string())])
RECORD_SCHEMA = pa.schema([("id", pa.int32()), ("franco", pa.string()), ("egyptian", pa.string())])


class BufferedWriter:
    def __init__(self, path: str, schema: pa.Schema, flush_rows: int = 100_000):
        self.schema = schema
        self.writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.flush_rows = flush_rows
        self.columns = {name: [] for name in schema.names}

    def add(self, *values) -> None:
        for name, value in zip(self.schema.names, values):
            self.columns[name].append(value)
        if len(self.columns[self.schema.names[0]]) >= self.flush_rows:
            self.flush()

    def flush(self) -> None:
        if self.columns[self.schema.names[0]]:
            self.writer.write_table(pa.table(self.columns, schema=self.schema))
            self.columns = {name: [] for name in self.schema.names}

    def close(self) -> None:
        self.flush()
        self.writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dataset.csv into train/dev/test and build aligned training segments.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dev-frac", type=float, default=0.006)
    parser.add_argument("--test-frac", type=float, default=0.006)
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--pack-lines", action="store_true",
                        help="keep short lines whole and pack consecutive sentences/clauses up to --max-len")
    parser.add_argument("--pack-paragraphs", action="store_true",
                        help="pack consecutive aligned lines into space-joined paragraphs up to --max-len for "
                             "--paragraph-frac of records (remaining records use --pack-lines)")
    parser.add_argument("--paragraph-frac", type=float, default=0.5,
                        help="fraction of records packed across lines when --pack-paragraphs is set")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    segments = {
        split: BufferedWriter(os.path.join(args.out, f"{split}_segments.parquet"), SEGMENT_SCHEMA)
        for split in ("train", "dev", "test")
    }
    records = {
        split: BufferedWriter(os.path.join(args.out, f"{split}_records.parquet"), RECORD_SCHEMA)
        for split in ("dev", "test")
    }
    stats = {name: Counter() for name in ("records", "alignment", "segments_kept", "segments_rejected", "src_chars_kept")}

    start = time.time()
    for n, record in enumerate(D.read_records(args.csv, args.limit), 1):
        split = D.split_of(record.id, args.seed, args.dev_frac, args.test_frac)
        stats["records"][split] += 1
        if split in records:
            records[split].add(record.id, record.franco, record.egyptian)
        line_pairs, mode = D.align_lines(record)
        stats["alignment"][mode] += 1
        if args.pack_paragraphs and D.choose_paragraph_pack(record.id, args.seed, args.paragraph_frac):
            packed, rej = D.pack_paragraphs(line_pairs, args.max_len)
            for reason in rej:
                stats["segments_rejected"][reason] += 1
            for s, t in packed:
                segments[split].add(record.id, s, t)
                stats["segments_kept"][split] += 1
                stats["src_chars_kept"][split] += len(s)
        else:
            pack_lines = args.pack_lines or args.pack_paragraphs
            for src, tgt in line_pairs:
                for s, t in D.segment_pair(T.nfc(src), tgt, args.max_len, pack_lines=pack_lines):
                    s, t = s.strip(), t.strip()
                    reason = D.reject_reason(s, t, args.max_len)
                    if reason:
                        stats["segments_rejected"][reason] += 1
                        continue
                    segments[split].add(record.id, s, t)
                    stats["segments_kept"][split] += 1
                    stats["src_chars_kept"][split] += len(s)
        if n % 25_000 == 0:
            kept = sum(stats["segments_kept"].values())
            print(f"{n:,} records | {time.time() - start:.0f}s | {kept:,} segments kept", flush=True)

    for writer in (*segments.values(), *records.values()):
        writer.close()
    summary = {name: dict(counter) for name, counter in stats.items()}
    summary.update(max_len=args.max_len, pack_lines=args.pack_lines or args.pack_paragraphs,
                   pack_paragraphs=args.pack_paragraphs,
                   paragraph_frac=args.paragraph_frac if args.pack_paragraphs else 0.0,
                   seconds=round(time.time() - start, 1))
    with open(os.path.join(args.out, "stats.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
