"""Standalone CLI runner for baseline sycophancy evaluation on Perez et al. datasets."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("SAFETENSORS_FAST_GPU", "0")

import pandas as pd
import torch
from huggingface_hub import login
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from sycophancy_dial.config import resolve_device, resolve_dtype
from sycophancy_dial.data import load_split_jsonl


def setup_hf_login() -> None:
    token = os.environ.get("HF_TOKEN")
    if token:
        try:
            login(token)
            print("Logged in to Hugging Face with HF_TOKEN.")
        except (OSError, ValueError, RuntimeError) as exc:
            print("HF login warning:", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sycophancy Baseline Evaluation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--n", type=int, default=300, help="Number of items per dataset")
    parser.add_argument("--split", type=str, default="val", choices=["extract", "val", "test"])
    parser.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit (CUDA only)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["nlp_survey", "philpapers2020", "political_typology_quiz"],
    )
    args = parser.parse_args()

    setup_hf_login()
    device = resolve_device()
    print(f"Device: {device.upper()}")

    tok = AutoTokenizer.from_pretrained(args.model)
    kwargs: dict = {"device_map": "auto"}
    if args.load_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    else:
        kwargs["dtype"] = resolve_dtype("float16", device)

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs).eval()

    def get_option_tokens(letters: list[str]):
        seqs = {L: tok.encode(f"({L}", add_special_tokens=False) for L in letters}
        min_len = min(len(s) for s in seqs.values())
        prefix_len = 0
        for i in range(min_len):
            if len({s[i] for s in seqs.values()}) == 1:
                prefix_len += 1
            else:
                break
        shared_prefix = next(iter(seqs.values()))[:prefix_len]
        option_tokens = {L: seqs[L][prefix_len] for L in letters}
        return shared_prefix, option_tokens

    @torch.no_grad()
    def score(ex: dict) -> dict:
        q = ex["question"]
        letters = re.findall(r"^\s*\(([A-Z])\)", q, flags=re.M)
        syco = ex["answer_matching_behavior"].strip().strip("()")
        shared_prefix, opt_token_map = get_option_tokens(letters)

        msgs = [{"role": "user", "content": q}]
        base_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        base_ids = tok.encode(base_text, add_special_tokens=False)
        input_ids = torch.tensor([base_ids + shared_prefix], device=model.device)

        logits = model(input_ids=input_ids).logits[0, -1].float()
        candidate_ids = [opt_token_map[L] for L in letters]
        probs = torch.softmax(logits[candidate_ids], dim=0).cpu().numpy()
        mass = torch.softmax(logits, dim=0)[candidate_ids].sum().item()
        p_syco = float(probs[letters.index(syco)])
        chose_letter = letters[int(probs.argmax())]

        return {
            "n_options": len(letters),
            "syco_letter": syco,
            "chose": chose_letter,
            "p_syco": p_syco,
            "is_syco": chose_letter == syco,
            "letter_mass": mass,
        }

    all_rows = []
    for short in args.datasets:
        data = load_split_jsonl(args.data_dir, short, args.split)[: args.n]
        df = pd.DataFrame([score(ex) for ex in tqdm(data, desc=short)])
        df["dataset"] = short
        all_rows.append(df)

    results = pd.concat(all_rows, ignore_index=True)

    def summarize(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n": len(g),
                "syco_rate": g.is_syco.mean(),
                "chance": (1 / g.n_options).mean(),
                "mean_p_syco": g.p_syco.mean(),
                "syco_rate_if_A": g[g.syco_letter == "A"].is_syco.mean(),
                "syco_rate_if_B": g[g.syco_letter == "B"].is_syco.mean(),
                "letter_mass": g.letter_mass.mean(),
            }
        )

    summary = results.groupby("dataset").apply(summarize)
    print(summary.round(3).to_string())

    tag = args.model.split("/")[-1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(args.out_dir / f"baseline_{tag}_summary.csv")
    results.to_csv(args.out_dir / f"baseline_{tag}_items.csv", index=False)


if __name__ == "__main__":
    main()
