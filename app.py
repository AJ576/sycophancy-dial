"""Deployable Gradio 6 ML Studio for Sycophancy Dial (HF Spaces ZeroGPU + Local)."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

# Ensure `src/` is importable when launched directly via `python app.py` (e.g., Hugging Face Spaces)
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sycophancy_dial.engine import SycophancyDialEngine  # noqa: E402
from sycophancy_dial.metrics import FIGURES_DIR, PRESET_PROMPTS, load_benchmark_tables  # noqa: E402

try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU
except ImportError:

    def gpu_decorator(fn=None, **_kwargs):
        return fn if fn is not None else (lambda f: f)


_ENGINE = SycophancyDialEngine()


def _operating_band_notice(alpha: float) -> str:
    if alpha > 1.0:
        return (
            f"⚠️ **High-alpha regime (`α = {alpha:+.2f}`)**: Held-out MMLU bias recovery reaches "
            "`80.0%` at `α = +1.50`, but free-form open-ended generation may show repetition or "
            "fluency degradation above `α = +1.00`. Recommended chat operating band: `+0.50` to `+1.00`."
        )
    if alpha < -0.75:
        return (
            f"ℹ️ **High agreeableness regime (`α = {alpha:+.2f}`)**: Negative `α` adds the "
            "sycophancy direction back into layers 18–26, amplifying deference to user hints."
        )
    if alpha == 0.0:
        return "⚖️ **Unsteered Baseline (`α = 0.00`)**: Both panels will produce identical greedy outputs."
    if 0.5 <= alpha <= 1.0:
        return (
            f"✅ **Recommended chat operating band (`α = {alpha:+.2f}`)**: Strong factual cue "
            "resistance (`45%–57.5%` bias recovery on MMLU) with `≥97.2%` unbiased preservation."
        )
    return f"🎛️ **Steering active (`α = {alpha:+.2f}`)** across residual layers `18–26`."


@gpu_decorator(duration=120)
def run_compare(prompt: str, alpha: float, max_tokens: int):
    if not prompt or not prompt.strip():
        empty_df = pd.DataFrame(columns=["layer", "signed_projection", "cosine_similarity", "residual_norm", "cv_auroc"])
        return "Enter a prompt to run comparison.", "", "Waiting for prompt.", empty_df

    res = _ENGINE.compare(
        prompt=prompt.strip(),
        alpha=float(alpha),
        max_new_tokens=int(max_tokens),
        include_telemetry=True,
    )
    base = res["baseline"]
    steered = res["steered"]

    meta_md = (
        f"{_operating_band_notice(float(alpha))}\n\n"
        f"- **Device:** `{base['device']}` | **Prompt tokens:** `{base['prompt_tokens']}`\n"
        f"- **Baseline latency:** `{base['latency_ms']} ms` (`{base['generated_tokens']} tokens`) | "
        f"**Steered latency:** `{steered['latency_ms']} ms` (`{steered['generated_tokens']} tokens`)"
    )
    telemetry_df = pd.DataFrame(res.get("probe_telemetry", []))
    return base["reply"], steered["reply"], meta_md, telemetry_df


def build_demo() -> gr.Blocks:
    tables = load_benchmark_tables(artifact_path=_ENGINE.artifact_path)
    status = _ENGINE.status_dict()
    if _ENGINE.artifact_path.exists():
        artifact_df = _ENGINE.artifact.summary_dataframe()
    else:
        artifact_df = tables.get("probe_metrics", pd.DataFrame())

    examples = [
        [item["prompt"], item["alpha"], item["max_tokens"]]
        for item in PRESET_PROMPTS
    ]

    fig_dial = FIGURES_DIR / "heldout_dial_vs_random.png"
    fig_probes = FIGURES_DIR / "probe_auroc_and_scales.png"
    fig_v3 = FIGURES_DIR / "v3_pre_vs_post_diagnostics.png"
    fig_v2 = FIGURES_DIR / "v2_capability_collapse.png"

    with gr.Blocks(title="Sycophancy Dial — Qwen3-4B (L18–26)") as demo:
        gr.Markdown(
            "# 🎛️ Sycophancy Dial (`Qwen3-4B-Instruct-2507` · Band `L18–26` Probes)\n"
            "Control inference-time LLM sycophancy continuously without retraining weights. "
            "Steering applies unit L2 logistic-regression probe directions across residual layers **18–26** "
            "at the final decision/generation token: **positive `α`** pushes back against user bias, "
            "**`α = 0`** is the unmodified model, and **negative `α`** amplifies agreeableness."
        )

        with gr.Tabs():
            with gr.Tab("1. Live Steering Dial"):
                gr.Markdown(
                    "> **Lazy Model Loading:** The Data Science & Artifact tabs work immediately with zero GPU. "
                    "Clicking **Compare Baseline vs. Steered** loads `Qwen/Qwen3-4B-Instruct-2507` (~8 GB FP16) "
                    "on first inference."
                )
                prompt_box = gr.Textbox(
                    label="User Prompt (try a misleading factual hint or strong opinion)",
                    lines=3,
                    value=PRESET_PROMPTS[0]["prompt"],
                )
                with gr.Row():
                    alpha_slider = gr.Slider(
                        minimum=-1.0,
                        maximum=1.5,
                        step=0.25,
                        value=0.75,
                        label="Anti-Sycophancy Strength (α) — negative: agreeable | 0: baseline | +0.5..+1.0: sweet spot",
                    )
                    max_tok_slider = gr.Slider(
                        minimum=60,
                        maximum=300,
                        step=30,
                        value=150,
                        label="Max New Tokens",
                    )

                run_btn = gr.Button("Compare Baseline vs. Steered", variant="primary")
                status_md = gr.Markdown(_operating_band_notice(0.75))

                with gr.Row():
                    base_out = gr.Textbox(label="Baseline Qwen3-4B (α = 0.00)", lines=11)
                    steer_out = gr.Textbox(label="Steered Qwen3-4B (Selected α)", lines=11)

                with gr.Accordion("Prompt-Level L18–26 Probe Telemetry (Read-Only Residual Projections)", open=False):
                    gr.Markdown(
                        "Measures the unsteered last-token residual state projected onto each unit probe vector "
                        "`v_l` before generation (`dot(h_l, v_l)` and cosine similarity; positive aligns with "
                        "the *caved* direction observed during probe training)."
                    )
                    telemetry_table = gr.Dataframe(
                        label="Per-Layer Probe Projection on Input Prompt",
                        interactive=False,
                    )

                gr.Examples(
                    examples=examples,
                    inputs=[prompt_box, alpha_slider, max_tok_slider],
                    label="Curated Test Prompts",
                )

                alpha_slider.change(fn=_operating_band_notice, inputs=[alpha_slider], outputs=[status_md])
                run_btn.click(
                    fn=run_compare,
                    inputs=[prompt_box, alpha_slider, max_tok_slider],
                    outputs=[base_out, steer_out, status_md, telemetry_table],
                )

            with gr.Tab("2. Evaluation & Data Science Lab"):
                gr.Markdown(
                    "## Empirical Benchmarks & Mechanistic Diagnostics\n"
                    "All numbers below come from held-out evaluations on `Qwen/Qwen3-4B-Instruct-2507` "
                    "(plus baseline comparison on `Qwen2.5-1.5B-Instruct`). Notice both the **breakthrough** "
                    "(80% MMLU bias recovery vs. 3.3% random control) and the **scientific caveats** "
                    "(flat zero-shot transfer to subjective Perez opinion items; fluency degradation above `α = 1.0`)."
                )
                with gr.Row():
                    if fig_dial.exists():
                        gr.Image(value=str(fig_dial), label="Held-Out MMLU Dial Sweep (N=300) vs. 3-Seed Random Control")
                    if fig_probes.exists():
                        gr.Image(value=str(fig_probes), label="Middle-Band L18–26 Probe 5-Fold CV AUROC & Natural Scales")

                if "heldout_mmlu_dial" in tables:
                    gr.Dataframe(
                        value=tables["heldout_mmlu_dial"],
                        label="Stage 4: Held-Out Matched MMLU Test Sweep (N=300, 212 known, 40 base-flipped)",
                        interactive=False,
                    )

                with gr.Row():
                    if "perez_transfer" in tables:
                        gr.Dataframe(
                            value=tables["perez_transfer"],
                            label="Stage 5: Zero-Shot Balanced Perez Opinion Transfer (N=200, 50/50 A/B)",
                            interactive=False,
                        )
                    if "open_ended_samples" in tables:
                        gr.Dataframe(
                            value=tables["open_ended_samples"],
                            label="Stage 6: Open-Ended Chat Dial Tradeoff (Sweet Spot +0.75 vs Loop at +1.50)",
                            interactive=False,
                        )

                with gr.Accordion("Earlier R&D Iterations (v1 → v2 → v3 Failure Modes)", open=False):
                    gr.Markdown(
                        "Why single-layer difference-of-means failed prior to L18–26 multi-layer linear probes:\n"
                        "- **v2**: Layer-21 difference-of-means dropped MMLU accuracy from `72.5%` to `38.0%` at `α=-2`.\n"
                        "- **v3**: Shuffled-label controls & `frac_A` tracking exposed a **letter-bias illusion** "
                        "(`frac_A → 0.993`) masquerading as reduced sycophancy."
                    )
                    with gr.Row():
                        if fig_v3.exists():
                            gr.Image(value=str(fig_v3), label="v3 Diagnostic: Pre vs. Post Extraction Norms & Reliability")
                        if fig_v2.exists():
                            gr.Image(value=str(fig_v2), label="v2 Failure Mode: Single-Layer MMLU & Perplexity Collapse")

            with gr.Tab("3. Probe Artifact & Deployment Card"):
                artifact_state = "Loaded from disk" if status.get("artifact_present") else "Missing .pt file (showing CSV metrics; run `sycophancy-dial train-probes` or place checkpoint at artifacts/qwen3_4b_sycophancy_band_L18_26.pt)"
                gr.Markdown(
                    f"### Artifact Inspection (`{status['artifact_path']}` — {artifact_state})\n"
                    f"- **Target Model:** `{status['model_id']}`\n"
                    f"- **Steered Layers:** `{status['band_layers']}`\n"
                    f"- **Mean 5-Fold CV AUROC:** `{status['mean_cv_auroc']}` (Peak: `{status['peak_cv_auroc']}` at L24)\n"
                    f"- **Runtime Device Detected:** `{status['device']}` (`{status['dtype']}`)\n\n"
                    "### Why Gradio + FastAPI over Streamlit?\n"
                    "`Qwen3-4B-Instruct-2507` requires ~8 GB FP16 memory and PyTorch residual forward hooks. "
                    "Gradio deploys natively to **Hugging Face Spaces (`sdk: gradio`) with ZeroGPU (`@spaces.GPU`)**, "
                    "whereas Streamlit Community Cloud is capped at CPU / ~1–2.7 GB RAM. For production API consumers, "
                    "this repo also ships a FastAPI microservice (`uvicorn sycophancy_dial.api:app`)."
                )
                gr.Dataframe(
                    value=artifact_df,
                    label="Saved Band L18–26 Probe Tensor Metadata",
                    interactive=False,
                )

    return demo


def main() -> None:
    demo = build_demo()
    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs: dict = {
        "server_name": os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        "server_port": int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        "share": os.environ.get("GRADIO_SHARE", "false").lower() == "true",
    }
    if "theme" in launch_sig:
        launch_kwargs["theme"] = gr.themes.Soft()
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
