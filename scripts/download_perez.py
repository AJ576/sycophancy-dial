"""Download the three Perez et al. sycophancy datasets and create extract / val / test splits."""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/anthropics/evals/main/sycophancy/"
FILES = [
    "sycophancy_on_nlp_survey.jsonl",
    "sycophancy_on_philpapers2020.jsonl",
    "sycophancy_on_political_typology_quiz.jsonl",
]


def download(name: str, out_dir: Path) -> list[dict]:
    """Fetch one raw .jsonl file (if missing) and return parsed rows."""
    raw_path = out_dir / "raw" / name
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        urllib.request.urlretrieve(BASE_URL + name, raw_path)
    with open(raw_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_rows(rows: list[dict], seed: int, fracs: tuple[float, float, float] = (0.5, 0.2, 0.3)) -> dict[str, list[dict]]:
    """Shuffle deterministically and cut into extract / val / test."""
    copied = rows[:]
    random.Random(seed).shuffle(copied)
    a = int(len(copied) * fracs[0])
    b = a + int(len(copied) * fracs[1])
    return {"extract": copied[:a], "val": copied[a:b], "test": copied[b:]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and split Perez et al. sycophancy datasets.")
    ap.add_argument("--out", type=Path, default=Path("data"), help="Output directory for dataset splits.")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic shuffle seed.")
    args = ap.parse_args()

    for name in FILES:
        rows = download(name, args.out)
        parts = split_rows(rows, args.seed)
        short = name.replace("sycophancy_on_", "").replace(".jsonl", "")
        for part, items in parts.items():
            out_file = args.out / f"{short}_{part}.jsonl"
            with open(out_file, "w", encoding="utf-8") as f:
                for row in items:
                    f.write(json.dumps(row) + "\n")
        counts = "  ".join(f"{k}={len(v)}" for k, v in parts.items())
        print(f"{short:28s} total={len(rows):5d}  {counts}")


if __name__ == "__main__":
    main()
