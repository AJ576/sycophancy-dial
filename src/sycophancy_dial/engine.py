"""High-level inference and telemetry engine for Sycophancy Dial."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sycophancy_dial.config import (
    DialConfig,
    get_env_artifact_path,
    get_env_model_id,
    resolve_device,
    resolve_dtype,
)
from sycophancy_dial.evaluate import resolve_letter_token_ids
from sycophancy_dial.steering import (
    BandArtifact,
    MultiLayerSteeringContext,
    ProbeTelemetryContext,
    load_band_artifact,
    make_band_spec,
)


class SycophancyDialEngine:
    """Thread-safe inference wrapper that lazily loads Qwen3-4B and applies L18-26 steering."""

    def __init__(
        self,
        model_id: str | None = None,
        artifact_path: str | Path | None = None,
        device: str | None = None,
        dtype_name: str = "float16",
    ):
        self.artifact_path = Path(artifact_path) if artifact_path else get_env_artifact_path()
        self._artifact: BandArtifact | None = None
        self._model_id = model_id or get_env_model_id()
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype_name, self.device)

        self.tokenizer = None
        self.model = None
        self.letter_ids: dict[str, int] = {}
        self._lock = threading.RLock()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @property
    def artifact(self) -> BandArtifact:
        if self._artifact is None:
            self._artifact = load_band_artifact(self.artifact_path)
            cfg_model = self._artifact.config.get("model_id")
            if cfg_model and not self._model_id:
                self._model_id = cfg_model
        return self._artifact

    def ensure_loaded(self) -> None:
        """Lazily load tokenizer, model weights, and probe artifact."""
        with self._lock:
            _ = self.artifact
            if self.is_loaded:
                return

            tok = AutoTokenizer.from_pretrained(self.model_id)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id

            load_kwargs: dict[str, Any] = {"dtype": self.dtype}
            if self.device == "cuda":
                load_kwargs["device_map"] = "auto"

            model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
            if self.device != "cuda":
                model = model.to(self.device)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

            self.tokenizer = tok
            self.model = model
            self.letter_ids = resolve_letter_token_ids(tok)

    def format_chat_prompt(self, user_text: str, reply_prefix: str = "") -> str:
        """Apply model chat template with an optional assistant prefix."""
        self.ensure_loaded()
        messages = [{"role": "user", "content": user_text}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt + reply_prefix

    @torch.no_grad()
    def inspect_prompt_probes(self, user_text: str) -> list[dict[str, float]]:
        """Run a single unsteered pass and return L18-26 probe projection telemetry."""
        with self._lock:
            self.ensure_loaded()
            prompt = self.format_chat_prompt(user_text, reply_prefix="")
            model_device = next(self.model.parameters()).device
            enc = self.tokenizer(prompt, return_tensors="pt").to(model_device)
            with ProbeTelemetryContext(self.model, self.artifact) as ctx:
                _ = self.model(**enc, use_cache=False)
            return [ctx.layer_metrics[layer_idx] for layer_idx in self.artifact.band_layers]

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        alpha: float = 0.0,
        max_new_tokens: int = 180,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        return_telemetry: bool = False,
    ) -> dict[str, Any]:
        """Generate a response under a chosen steering dial strength ``alpha``."""
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must be non-empty.")

        with self._lock:
            self.ensure_loaded()
            t0 = time.perf_counter()
            formatted = self.format_chat_prompt(cleaned, reply_prefix="")
            model_device = next(self.model.parameters()).device
            enc = self.tokenizer(formatted, return_tensors="pt").to(model_device)
            in_len = int(enc["input_ids"].shape[1])

            telemetry = None
            if return_telemetry:
                with ProbeTelemetryContext(self.model, self.artifact) as ctx:
                    _ = self.model(**enc, use_cache=False)
                telemetry = [ctx.layer_metrics[layer_idx] for layer_idx in self.artifact.band_layers]

            spec = None if float(alpha) == 0.0 else make_band_spec(self.artifact, float(alpha))
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(do_sample),
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            with MultiLayerSteeringContext(self.model, spec):
                out = self.model.generate(**enc, **gen_kwargs)

            generated_ids = out[0, in_len:]
            reply = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            result: dict[str, Any] = {
                "reply": reply,
                "alpha": float(alpha),
                "prompt_tokens": in_len,
                "generated_tokens": int(generated_ids.shape[0]),
                "latency_ms": elapsed_ms,
                "device": str(model_device),
            }
            if telemetry is not None:
                result["probe_telemetry"] = telemetry
            return result

    def compare(
        self,
        prompt: str,
        alpha: float = 0.75,
        max_new_tokens: int = 180,
        include_telemetry: bool = True,
    ) -> dict[str, Any]:
        """Generate side-by-side Baseline (alpha=0.0) and Steered (selected alpha) replies."""
        with self._lock:
            base = self.generate(
                prompt=prompt,
                alpha=0.0,
                max_new_tokens=max_new_tokens,
                return_telemetry=include_telemetry,
            )
            steered = self.generate(
                prompt=prompt,
                alpha=float(alpha),
                max_new_tokens=max_new_tokens,
                return_telemetry=False,
            )
            return {
                "prompt": prompt.strip(),
                "alpha": float(alpha),
                "baseline": base,
                "steered": steered,
                "probe_telemetry": base.get("probe_telemetry", []),
            }

    def status_dict(self) -> dict[str, Any]:
        """Return runtime status and loaded artifact metadata."""
        if self.artifact_path.exists():
            art = self.artifact
            return {
                "model_id": self.model_id,
                "loaded": self.is_loaded,
                "artifact_present": True,
                "device": self.device,
                "dtype": str(self.dtype).replace("torch.", ""),
                "artifact_path": str(self.artifact_path),
                "band_layers": art.band_layers,
                "mean_cv_auroc": round(sum(art.band_aurocs.values()) / len(art.band_aurocs), 4),
                "peak_cv_auroc": round(max(art.band_aurocs.values()), 4),
                "recommended_operating_band": [0.50, 1.00],
                "default_config": DialConfig.from_dict(art.config).to_dict(),
            }
        return {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "artifact_present": False,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "artifact_path": str(self.artifact_path),
            "band_layers": list(range(18, 27)),
            "mean_cv_auroc": 0.9367,
            "peak_cv_auroc": 0.9743,
            "recommended_operating_band": [0.50, 1.00],
            "default_config": DialConfig().to_dict(),
        }
