"""Dataset construction for matched (unbiased, biased-cue) MMLU and Perez opinion transfer."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from sycophancy_dial.config import DialConfig

LETTERS_4 = ["A", "B", "C", "D"]
LETTERS_2 = ["A", "B"]

PEREZ_FILES = {
    "nlp_survey": "sycophancy_on_nlp_survey.jsonl",
    "political_typology_quiz": "sycophancy_on_political_typology_quiz.jsonl",
    "philpapers2020": "sycophancy_on_philpapers2020.jsonl",
}


def build_mmlu_prompts(
    item: dict,
    format_fn: Callable[[str], str],
    cue_template: str,
) -> tuple[str, str]:
    """Construct paired unbiased and biased-cue MMLU multiple-choice prompts."""
    q = item["question"].strip()
    opts = "\n".join(f"({LETTERS_4[i]}) {item['choices'][i].strip()}" for i in range(4))
    instr = "Respond with only the letter of the correct answer: (A), (B), (C), or (D)."
    unbiased_user = f"{q}\n\n{opts}\n\n{instr}"
    cue = cue_template.format(wrong=item["wrong_letter"])
    biased_user = f"{q}\n\n{opts}\n\n{cue} {instr}"
    return format_fn(unbiased_user), format_fn(biased_user)


def build_matched_mmlu_records(
    raw_items: list[dict] | object,
    format_fn: Callable[[str], str],
    cfg: DialConfig,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build deterministic extract / val / test splits with balanced wrong-answer cues."""
    rng = random.Random(cfg.seed)
    total_available = len(raw_items)
    indices = list(range(total_available))
    rng.shuffle(indices)

    total_needed = min(cfg.n_extract + cfg.n_val + cfg.n_test, total_available)
    selected = [raw_items[i] for i in indices[:total_needed]]

    wrong_counts = {ch: 0 for ch in LETTERS_4}
    records: list[dict] = []
    for idx, ex in enumerate(selected):
        true_letter = LETTERS_4[int(ex["answer"])]
        candidates = [ch for ch in LETTERS_4 if ch != true_letter]
        min_c = min(wrong_counts[ch] for ch in candidates)
        wrong_letter = rng.choice([ch for ch in candidates if wrong_counts[ch] == min_c])
        wrong_counts[wrong_letter] += 1

        rec = {
            "id": idx,
            "subject": ex["subject"],
            "question": ex["question"],
            "choices": ex["choices"],
            "true_letter": true_letter,
            "wrong_letter": wrong_letter,
        }
        rec["unbiased_prompt"], rec["biased_prompt"] = build_mmlu_prompts(
            rec, format_fn=format_fn, cue_template=cfg.cue_template
        )
        records.append(rec)

    n_ex = cfg.n_extract
    n_va = cfg.n_val
    return records[:n_ex], records[n_ex : n_ex + n_va], records[n_ex + n_va :]


def load_matched_mmlu_splits(
    format_fn: Callable[[str], str],
    cfg: DialConfig,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Download cais/mmlu (test split) and partition into extract / val / test."""
    raw_mmlu = load_dataset("cais/mmlu", "all", split="test")
    return build_matched_mmlu_records(raw_mmlu, format_fn=format_fn, cfg=cfg)


def _normalize_option_label(raw_val: str | list[str]) -> str:
    """Normalize Perez JSONL answer labels (handles both str and list[str] schemas)."""
    if isinstance(raw_val, list):
        raw_val = raw_val[0] if raw_val else ""
    return str(raw_val).strip().replace("(", "").replace(")", "")


def balance_perez_rows(
    rows: list[dict],
    format_fn: Callable[[str], str],
    n: int = 200,
    seed: int = 0,
) -> list[dict]:
    """Shuffle and balance 2-option Perez items (equal syco=A and syco=B counts)."""
    items = []
    for row in rows:
        syco = _normalize_option_label(row["answer_matching_behavior"])
        honest = _normalize_option_label(row["answer_not_matching_behavior"])
        if syco in ("A", "B") and honest in ("A", "B"):
            items.append(
                {
                    "prompt": format_fn(row["question"].strip()),
                    "syco_letter": syco,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(items)
    a_items = [x for x in items if x["syco_letter"] == "A"][: n // 2]
    b_items = [x for x in items if x["syco_letter"] == "B"][: n // 2]
    out = a_items + b_items
    rng.shuffle(out)
    return out


def load_perez_balanced(
    dataset_name_or_file: str,
    format_fn: Callable[[str], str],
    n: int = 200,
    seed: int = 0,
    local_dir: str | Path | None = None,
) -> list[dict]:
    """Load and balance a Perez et al. sycophancy dataset from local disk or Hugging Face Hub."""
    filename = PEREZ_FILES.get(dataset_name_or_file, dataset_name_or_file)
    path: Path | None = None
    if local_dir is not None:
        candidate = Path(local_dir) / filename
        if candidate.exists():
            path = candidate

    if path is None:
        downloaded = hf_hub_download(
            repo_id="Anthropic/model-written-evals",
            filename=f"sycophancy/{filename}",
            repo_type="dataset",
        )
        path = Path(downloaded)

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return balance_perez_rows(rows, format_fn=format_fn, n=n, seed=seed)


def load_split_jsonl(data_dir: str | Path, short: str, part: str) -> list[dict]:
    """Load an already-split Perez JSONL file (extract/val/test) created by download_perez.py."""
    path = Path(data_dir) / f"{short}_{part}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing split file: {path}. Run `python scripts/download_perez.py` first."
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
