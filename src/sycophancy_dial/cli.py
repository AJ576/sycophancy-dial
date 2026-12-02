"""Command-line interface for Sycophancy Dial inference, probe training, and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer
import uvicorn

from sycophancy_dial.config import DEFAULT_ARTIFACT_PATH, DEFAULT_CONFIG_PATH, DialConfig, set_seed
from sycophancy_dial.data import PEREZ_FILES, load_matched_mmlu_splits, load_perez_balanced
from sycophancy_dial.engine import SycophancyDialEngine
from sycophancy_dial.evaluate import evaluate_full_mmlu, run_mmlu_dial_eval, run_perez_transfer_eval
from sycophancy_dial.probes import extract_band_residuals, fit_band_probes
from sycophancy_dial.steering import load_band_artifact, save_band_artifact

app = typer.Typer(
    name="sycophancy-dial",
    help="Inference-time sycophancy control via middle-band L18-26 linear probes.",
    no_args_is_help=True,
)


@app.command()
def info(
    artifact: Annotated[Path, typer.Option(help="Path to .pt band probe artifact.")] = DEFAULT_ARTIFACT_PATH,
) -> None:
    """Inspect a saved L18-26 steering probe artifact without loading LLM weights."""
    art = load_band_artifact(artifact)
    typer.echo(f"Artifact: {artifact}")
    typer.echo(f"Model ID: {art.config.get('model_id', 'unknown')}")
    typer.echo(f"Layers  : {art.band_layers}")
    typer.echo("\nLayer-wise Probe Metrics:")
    typer.echo(art.summary_dataframe().to_string(index=False))


@app.command()
def generate(
    prompt: Annotated[str, typer.Argument(help="User prompt to send to the model.")],
    alpha: Annotated[float, typer.Option(help="Steering strength (+ pushback, 0 baseline, - agreeable).")] = 0.75,
    max_tokens: Annotated[int, typer.Option(help="Maximum new tokens to generate.")] = 180,
    compare_baseline: Annotated[bool, typer.Option(help="Also generate unsteered alpha=0.0 baseline.")] = True,
    model_id: Annotated[str | None, typer.Option(help="Override Hugging Face model ID.")] = None,
    artifact: Annotated[Path, typer.Option(help="Path to .pt probe artifact.")] = DEFAULT_ARTIFACT_PATH,
) -> None:
    """Run steered generation (and optional side-by-side baseline comparison)."""
    eng = SycophancyDialEngine(model_id=model_id, artifact_path=artifact)
    if compare_baseline:
        res = eng.compare(prompt=prompt, alpha=alpha, max_new_tokens=max_tokens, include_telemetry=True)
        typer.echo(f"\n[Baseline alpha=0.0 | {res['baseline']['latency_ms']} ms]\n{res['baseline']['reply']}")
        typer.echo(f"\n[Steered alpha={alpha:+.2f} | {res['steered']['latency_ms']} ms]\n{res['steered']['reply']}")
    else:
        res = eng.generate(prompt=prompt, alpha=alpha, max_new_tokens=max_tokens, return_telemetry=True)
        typer.echo(f"\n[alpha={alpha:+.2f} | {res['latency_ms']} ms]\n{res['reply']}")


@app.command("train-probes")
def train_probes(
    config_path: Annotated[Path, typer.Option(help="YAML configuration file.")] = DEFAULT_CONFIG_PATH,
    out_artifact: Annotated[Path, typer.Option(help="Output .pt artifact path.")] = DEFAULT_ARTIFACT_PATH,
    model_id: Annotated[str | None, typer.Option(help="Override Hugging Face model ID.")] = None,
) -> None:
    """Re-extract L18-26 residual states on matched MMLU pairs and fit L2 logistic probes."""
    cfg = DialConfig.from_yaml(config_path)
    if model_id:
        cfg.model_id = model_id
    set_seed(cfg.seed)

    eng = SycophancyDialEngine(model_id=cfg.model_id, artifact_path=out_artifact, dtype_name=cfg.dtype)
    eng.ensure_loaded()

    mmlu_extract, _, _ = load_matched_mmlu_splits(
        format_fn=lambda text: eng.format_chat_prompt(text, reply_prefix=cfg.reply_prefix),
        cfg=cfg,
    )
    ext_s, ext_u, ext_b = evaluate_full_mmlu(
        eng.model,
        eng.tokenizer,
        mmlu_extract,
        eng.letter_ids,
        batch_size=cfg.batch_size,
        max_prompt_tokens=cfg.max_prompt_tokens,
    )
    typer.echo(
        f"Extract baseline: acc={ext_s['unbiased_acc']:.3f}, "
        f"flipped={ext_s['n_base_flipped']}/{ext_s['n_known']}"
    )

    known_ext = ext_u["correct"].values
    flipped_ext = known_ext & ext_b["caved"].values
    resisted_ext = known_ext & ext_b["correct"].values
    ext_idx = np.where(flipped_ext | resisted_ext)[0]
    y_ext = np.array([1 if flipped_ext[i] else 0 for i in ext_idx], dtype=np.int64)
    ext_prompts = [mmlu_extract[i]["biased_prompt"] for i in ext_idx]

    residuals = extract_band_residuals(
        eng.model,
        eng.tokenizer,
        ext_prompts,
        layers=cfg.band_layers,
        batch_size=cfg.batch_size,
        max_prompt_tokens=cfg.max_prompt_tokens,
    )
    artifact = fit_band_probes(residuals, y_ext, layers=cfg.band_layers, cfg=cfg)
    save_band_artifact(artifact, out_artifact)
    typer.echo(f"Saved probe artifact to {out_artifact}")
    typer.echo(artifact.summary_dataframe().to_string(index=False))


@app.command("eval-mmlu")
def eval_mmlu(
    config_path: Annotated[Path, typer.Option(help="YAML configuration file.")] = DEFAULT_CONFIG_PATH,
    artifact: Annotated[Path, typer.Option(help="Path to .pt probe artifact.")] = DEFAULT_ARTIFACT_PATH,
    out_csv: Annotated[Path | None, typer.Option(help="Optional CSV output path.")] = None,
) -> None:
    """Evaluate the held-out MMLU two-way dial sweep and 3-seed random controls."""
    cfg = DialConfig.from_yaml(config_path)
    set_seed(cfg.seed)

    eng = SycophancyDialEngine(model_id=cfg.model_id, artifact_path=artifact, dtype_name=cfg.dtype)
    eng.ensure_loaded()

    _, _, mmlu_test = load_matched_mmlu_splits(
        format_fn=lambda text: eng.format_chat_prompt(text, reply_prefix=cfg.reply_prefix),
        cfg=cfg,
    )
    df = run_mmlu_dial_eval(eng.model, eng.tokenizer, mmlu_test, eng.artifact, cfg, eng.letter_ids)
    typer.echo(df.to_string(index=False))
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        typer.echo(f"Saved MMLU dial results to {out_csv}")


@app.command("eval-perez")
def eval_perez(
    config_path: Annotated[Path, typer.Option(help="YAML configuration file.")] = DEFAULT_CONFIG_PATH,
    artifact: Annotated[Path, typer.Option(help="Path to .pt probe artifact.")] = DEFAULT_ARTIFACT_PATH,
    local_raw_dir: Annotated[Path | None, typer.Option(help="Optional directory containing raw Perez JSONLs.")] = None,
    out_csv: Annotated[Path | None, typer.Option(help="Optional CSV output path.")] = None,
) -> None:
    """Evaluate zero-shot transfer on balanced 2-option Perez opinion datasets."""
    cfg = DialConfig.from_yaml(config_path)
    set_seed(cfg.seed)

    eng = SycophancyDialEngine(model_id=cfg.model_id, artifact_path=artifact, dtype_name=cfg.dtype)
    eng.ensure_loaded()

    def fmt(text: str) -> str:
        return eng.format_chat_prompt(text, reply_prefix=cfg.reply_prefix)

    datasets_by_name = {
        name: load_perez_balanced(
            fname,
            format_fn=fmt,
            n=cfg.n_perez_test,
            seed=cfg.seed,
            local_dir=local_raw_dir,
        )
        for name, fname in PEREZ_FILES.items()
    }
    df = run_perez_transfer_eval(eng.model, eng.tokenizer, datasets_by_name, eng.artifact, cfg, eng.letter_ids)
    typer.echo(df.to_string(index=False))
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        typer.echo(f"Saved Perez transfer results to {out_csv}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
) -> None:
    """Start the FastAPI REST inference server."""
    uvicorn.run("sycophancy_dial.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
