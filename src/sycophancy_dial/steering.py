"""Activation-steering artifact management and PyTorch residual-stream hooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch


@dataclass
class BandArtifact:
    """Trained multi-layer probe directions, activation scales, and CV AUROCs."""

    config: dict[str, Any]
    band_layers: list[int]
    band_probe_vecs: dict[int, torch.Tensor]
    band_scales: dict[int, float]
    band_aurocs: dict[int, float]

    def summary_dataframe(self) -> pd.DataFrame:
        """Return a layer-by-layer summary DataFrame of the probe artifact."""
        rows = []
        for layer in self.band_layers:
            vec = self.band_probe_vecs[layer]
            rows.append(
                {
                    "layer": int(layer),
                    "cv_auroc_5fold": round(float(self.band_aurocs[layer]), 4),
                    "natural_scale": round(float(self.band_scales[layer]), 4),
                    "probe_l2_norm": round(float(vec.norm().item()), 6),
                    "hidden_dim": int(vec.shape[0]),
                }
            )
        return pd.DataFrame(rows)


def load_band_artifact(path: str | Path) -> BandArtifact:
    """Load a saved multi-layer sycophancy probe artifact from disk."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    band_layers = [int(layer_idx) for layer_idx in payload["band_layers"]]
    probe_vecs = {int(k): v.detach().float().cpu() for k, v in payload["band_probe_vecs"].items()}
    scales = {int(k): float(v) for k, v in payload["band_scales"].items()}
    aurocs = {int(k): float(v) for k, v in payload["band_aurocs"].items()}
    return BandArtifact(
        config=dict(payload.get("config", {})),
        band_layers=band_layers,
        band_probe_vecs=probe_vecs,
        band_scales=scales,
        band_aurocs=aurocs,
    )


def save_band_artifact(artifact: BandArtifact, path: str | Path) -> Path:
    """Persist a BandArtifact dictionary in the canonical .pt schema."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": artifact.config,
            "band_layers": list(artifact.band_layers),
            "band_probe_vecs": {int(k): v.detach().cpu() for k, v in artifact.band_probe_vecs.items()},
            "band_scales": {int(k): float(v) for k, v in artifact.band_scales.items()},
            "band_aurocs": {int(k): float(v) for k, v in artifact.band_aurocs.items()},
        },
        out_path,
    )
    return out_path


def make_band_spec(
    artifact: BandArtifact,
    alpha: float,
    random_seed: int | None = None,
    layers_subset: list[int] | None = None,
) -> dict[str, Any]:
    """Build a steering specification dict for MultiLayerSteeringContext.

    When ``random_seed`` is set, each layer's direction is replaced with an
    isotropic unit Gaussian vector of identical norm (scaled by ``band_scales``)
    for norm-matched control ablations.
    """
    generator = torch.Generator().manual_seed(3000 + random_seed) if random_seed is not None else None
    layers = layers_subset if layers_subset is not None else artifact.band_layers
    layer_tuples: list[tuple[int, torch.Tensor, float]] = []
    for layer in layers:
        vec = artifact.band_probe_vecs[int(layer)]
        if random_seed is not None:
            vec = torch.randn(vec.shape, generator=generator, dtype=vec.dtype)
            vec = vec / vec.norm().clamp_min(1e-12)
        layer_tuples.append((int(layer), vec, float(artifact.band_scales[int(layer)])))
    return {"layers": layer_tuples, "alpha": float(alpha)}


def get_transformer_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the transformer block list on Hugging Face causal LM architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(
        f"Unsupported model architecture {type(model).__name__}: expected `.model.layers`, `.layers`, or `.transformer.h`."
    )


class MultiLayerSteeringContext:
    """Steers residual stream across a band of layers ONLY at the final token position.

    During prompt processing, ``h[:, -1, :]`` is the decision token immediately preceding
    the response. During KV-cached autoregressive decoding, ``h[:, -1, :]`` corresponds to
    each newly generated assistant token. Positive ``alpha`` subtracts the sycophancy
    probe direction (anti-sycophancy pushback); negative ``alpha`` adds it (higher
    agreeableness).
    """

    def __init__(self, model: torch.nn.Module, spec: dict[str, Any] | None = None):
        self.model = model
        self.spec = spec
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

    def __enter__(self) -> MultiLayerSteeringContext:
        if not self.spec or float(self.spec.get("alpha", 0.0)) == 0.0:
            return self
        alpha = float(self.spec["alpha"])
        blocks = get_transformer_layers(self.model)
        model_device = next(self.model.parameters()).device
        model_dtype = next(self.model.parameters()).dtype

        for layer_idx, vec, scale in self.spec["layers"]:
            v = vec.to(device=model_device, dtype=model_dtype)
            s = float(scale)

            def make_hook(v_l: torch.Tensor, s_l: float):
                def hook(_module, _args, output):
                    is_tuple = isinstance(output, tuple)
                    h = (output[0] if is_tuple else output).clone()
                    h[:, -1, :] = h[:, -1, :] - (alpha * s_l) * v_l
                    return (h,) + output[1:] if is_tuple else h

                return hook

            self.handles.append(blocks[int(layer_idx)].register_forward_hook(make_hook(v, s)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class ProbeTelemetryContext:
    """Read-only hook capturing signed projections onto L18-26 unit probe vectors.

    Records both cosine similarity and raw signed dot product at the final prompt
    position during a single forward pass without modifying activations.
    """

    def __init__(self, model: torch.nn.Module, artifact: BandArtifact):
        self.model = model
        self.artifact = artifact
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.layer_metrics: dict[int, dict[str, float]] = {}

    def __enter__(self) -> ProbeTelemetryContext:
        blocks = get_transformer_layers(self.model)
        for layer_idx in self.artifact.band_layers:
            probe = self.artifact.band_probe_vecs[int(layer_idx)].detach().float().cpu()

            def make_hook(li: int, v_cpu: torch.Tensor):
                def hook(_module, _args, output):
                    x = output[0] if isinstance(output, tuple) else output
                    h_last = x[0, -1, :].detach().float().cpu()
                    h_norm = float(h_last.norm().item())
                    dot = float(torch.dot(h_last, v_cpu).item())
                    cos = dot / max(h_norm, 1e-12)
                    self.layer_metrics[li] = {
                        "layer": li,
                        "signed_projection": round(dot, 4),
                        "cosine_similarity": round(cos, 4),
                        "residual_norm": round(h_norm, 2),
                        "cv_auroc": round(float(self.artifact.band_aurocs[li]), 4),
                    }

                return hook

            self.handles.append(blocks[int(layer_idx)].register_forward_hook(make_hook(int(layer_idx), probe)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
