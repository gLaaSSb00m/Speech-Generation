"""Extract VoiceBank-DEMAND parquet files into paired .wav files.

Output: <out>/<split>/clean/<id>.wav and <out>/<split>/noisy/<id>.wav
"""
import argparse
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).parent / "VoiceBank-DEMAND-16k"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", choices=["train", "test", "all"], default="all")
parser.add_argument("--out", type=Path, default=ROOT / "wav")
args = parser.parse_args()

for split in ["train", "test"] if args.split == "all" else [args.split]:
    files = sorted((ROOT / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"No {split} parquet files in {ROOT / 'data'}")
    for kind in ("clean", "noisy"):
        (args.out / split / kind).mkdir(parents=True, exist_ok=True)

    count = 0
    for file in files:
        # Small batches keep memory use low
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                for kind in ("clean", "noisy"):
                    # The bytes are already an encoded audio file: write as is
                    path = args.out / split / kind / f"{row['id']}.wav"
                    path.write_bytes(row[kind]["bytes"])
                count += 1
    print(f"{split}: {count} clean/noisy pairs -> {args.out / split}")
