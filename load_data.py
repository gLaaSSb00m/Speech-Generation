import os
from pathlib import Path

# Read the token from secret.txt (git-ignored) before importing datasets
os.environ["HF_TOKEN"] = (Path(__file__).parent / "secret.txt").read_text(encoding="utf-8").strip()

from datasets import load_dataset

ds = load_dataset("mythicinfinity/libritts_r", "all")
