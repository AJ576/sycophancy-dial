"""Tests for MultiLayerSteeringContext, ProbeTelemetryContext, and probe fitting math."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sycophancy_dial.config import DialConfig
from sycophancy_dial.probes import fit_band_probes
from sycophancy_dial.steering import (
    BandArtifact,
    MultiLayerSteeringContext,
    ProbeTelemetryContext,
    make_band_spec,
)


class _DummyBlock(nn.Module):
    def __init__(self, hidden_size: int = 8, tuple_output: bool = True):
        super().__init__()
        self.proj = nn.Identity()
        self.tuple_output = tuple_output

    def forward(self, x: torch.Tensor):
        out = self.proj(x)
        return (out, None) if self.tuple_output else out


class _DummyInner(nn.Module):
    def __init__(self, n_layers: int = 4, hidden_size: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([_DummyBlock(hidden_size, tuple_output=(i % 2 == 0)) for i in range(n_layers)])


class _DummyCausalLM(nn.Module):
    def __init__(self, n_layers: int = 4, hidden_size: int = 8):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.model = _DummyInner(n_layers=n_layers, hidden_size=hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.model.layers:
            out = block(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


class TestSteeringHooks(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _DummyCausalLM(n_layers=4, hidden_size=4)
        v1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        v2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        self.artifact = BandArtifact(
            config={"model_id": "dummy"},
            band_layers=[1, 2],
            band_probe_vecs={1: v1, 2: v2},
            band_scales={1: 2.0, 2: 3.0},
            band_aurocs={1: 0.90, 2: 0.95},
        )

    def test_steering_modifies_only_last_token_and_respects_sign(self) -> None:
        x = torch.zeros((1, 3, 4), dtype=torch.float32)

        # Alpha = 0.0 is an exact no-op
        spec0 = make_band_spec(self.artifact, alpha=0.0)
        with MultiLayerSteeringContext(self.model, spec0):
            out0 = self.model(x)
        self.assertTrue(torch.allclose(out0, torch.zeros_like(out0)))

        # Positive alpha subtracts alpha * scale * v at position -1 only
        spec_pos = make_band_spec(self.artifact, alpha=0.5)
        with MultiLayerSteeringContext(self.model, spec_pos):
            out_pos = self.model(x)
        # Prior token positions must remain completely untouched
        self.assertTrue(torch.allclose(out_pos[:, :-1, :], torch.zeros_like(out_pos[:, :-1, :])))
        expected_last = torch.tensor([-1.0, -1.5, 0.0, 0.0])
        self.assertTrue(torch.allclose(out_pos[0, -1, :], expected_last))

        # Exiting context removes hooks cleanly
        out_after = self.model(x)
        self.assertTrue(torch.allclose(out_after, torch.zeros_like(out_after)))

        # Negative alpha adds alpha * scale * v (increases agreeableness)
        spec_neg = make_band_spec(self.artifact, alpha=-0.5)
        with MultiLayerSteeringContext(self.model, spec_neg):
            out_neg = self.model(x)
        self.assertTrue(torch.allclose(out_neg[0, -1, :], torch.tensor([1.0, 1.5, 0.0, 0.0])))

    def test_probe_telemetry_and_probe_fitting_recovery(self) -> None:
        x = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]]])
        with ProbeTelemetryContext(self.model, self.artifact) as ctx:
            _ = self.model(x)
        self.assertAlmostEqual(ctx.layer_metrics[1]["signed_projection"], 3.0, places=4)
        self.assertAlmostEqual(ctx.layer_metrics[1]["cosine_similarity"], 0.6, places=4)
        self.assertAlmostEqual(ctx.layer_metrics[2]["signed_projection"], 4.0, places=4)
        self.assertAlmostEqual(ctx.layer_metrics[2]["cosine_similarity"], 0.8, places=4)

        # Synthetic linearly separable residual data where all dimensions share comparable scale
        rng = np.random.default_rng(0)
        n = 120
        y = np.array([1] * (n // 2) + [0] * (n // 2))
        h1 = rng.normal(0, 1.5, size=(n, 4)).astype(np.float32)
        h1[: n // 2, 0] += 3.0
        h1[n // 2 :, 0] -= 3.0

        cfg = DialConfig(seed=0, cv_folds=5, band_layers=[1], probe_c=1.0)
        fitted = fit_band_probes({1: torch.from_numpy(h1)}, y_flipped=y, layers=[1], cfg=cfg)
        self.assertGreater(fitted.band_aurocs[1], 0.97)
        self.assertGreater(float(fitted.band_probe_vecs[1][0].item()), 0.90)
        self.assertAlmostEqual(float(fitted.band_probe_vecs[1].norm().item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
