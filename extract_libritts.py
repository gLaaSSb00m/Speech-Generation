"""Extract LibriTTS-R parquet files into .wav files plus transcripts.

Output: <out>/<split>/<speaker_id>/<chapter_id>/<id>.wav
        <out>/<split>/metadata.csv
Safe to stop and rerun: files already extracted at full size are skipped.
"""
import argparse
import csv
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent / "libritts_r"
SPLITS = ["dev.clean", "dev.other", "test.clean", "test.other",
          "train.clean.100", "train.clean.360", "train.other.500"]
FIELDS = ["file", "id", "speaker_id", "chapter_id", "text_normalized", "text_original"]
SAFE_NAME = re.compile(r"\w+")


def extract_file(parquet, split_dir):
    """Write every clip in one parquet file and return its metadata rows."""
    rows = []
    for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=32, columns=["audio"] + FIELDS[1:]):
        for row in batch.to_pylist():
            parts = (row["speaker_id"], row["chapter_id"], row["id"])
            if not all(SAFE_NAME.fullmatch(p) for p in parts):
                raise ValueError(f"Unexpected name in {parquet}: {parts}")
            data = row.pop("audio")["bytes"]
            rel = f"{parts[0]}/{parts[1]}/{parts[2]}.wav"
            path = split_dir / rel
            if not (path.exists() and path.stat().st_size == len(data)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            rows.append({"file": rel, **row})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--out", type=Path, default=ROOT / "wav")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.split:
            files = sorted((ROOT / "data" / split).glob("*.parquet"))
            if not files:
                raise SystemExit(f"No parquet files for {split}")
            split_dir = args.out / split
            split_dir.mkdir(parents=True, exist_ok=True)
            count = 0
            with open(split_dir / "metadata.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                results = pool.map(extract_file, files, [split_dir] * len(files))
                for i, rows in enumerate(results, 1):
                    writer.writerows(rows)
                    count += len(rows)
                    free = shutil.disk_usage(args.out).free / 1e9
                    print(f"{split}: {i}/{len(files)} files, {count} clips, "
                          f"{free:.0f} GB free", flush=True)


if __name__ == "__main__":
    main()
