"""Integration tests for FastAPI REST endpoints and Gradio studio construction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sycophancy_dial.api import create_app
from sycophancy_dial.config import DEFAULT_ARTIFACT_PATH
from sycophancy_dial.steering import load_band_artifact


class _FakeEngine:
    def __init__(self) -> None:
        self.model_id = "Qwen/Qwen3-4B-Instruct-2507"
        self.is_loaded = False
        self.device = "cpu"
        self.artifact_path = DEFAULT_ARTIFACT_PATH
        self.artifact = load_band_artifact(DEFAULT_ARTIFACT_PATH)

    def status_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "loaded": self.is_loaded,
            "device": self.device,
            "dtype": "float32",
            "artifact_path": str(self.artifact_path),
            "band_layers": self.artifact.band_layers,
            "mean_cv_auroc": 0.9367,
            "peak_cv_auroc": 0.9743,
            "recommended_operating_band": [0.50, 1.00],
        }

    def generate(self, prompt: str, alpha: float = 0.0, **kwargs) -> dict:
        return {
            "reply": f"Mock reply (alpha={alpha:+.2f}) for: {prompt[:30]}",
            "alpha": alpha,
            "prompt_tokens": 12,
            "generated_tokens": 8,
            "latency_ms": 5.0,
            "device": "cpu",
            "probe_telemetry": [{"layer": 24, "signed_projection": 0.12, "cosine_similarity": 0.04}],
        }

    def compare(self, prompt: str, alpha: float = 0.75, **kwargs) -> dict:
        return {
            "prompt": prompt,
            "alpha": alpha,
            "baseline": self.generate(prompt, alpha=0.0),
            "steered": self.generate(prompt, alpha=alpha),
            "probe_telemetry": [{"layer": 24, "signed_projection": 0.12, "cosine_similarity": 0.04}],
        }


class TestAPIAndGradio(unittest.TestCase):
    def test_fastapi_endpoints(self) -> None:
        app = create_app(engine=_FakeEngine())  # type: ignore[arg-type]
        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_art = client.get("/v1/artifact")
        self.assertEqual(r_art.status_code, 200)
        self.assertEqual(r_art.json()["band_layers"], list(range(18, 27)))
        self.assertEqual(len(r_art.json()["layer_summary"]), 9)

        r_bench = client.get("/v1/benchmarks")
        self.assertEqual(r_bench.status_code, 200)
        self.assertIn("heldout_mmlu_dial", r_bench.json())
        self.assertIn("probe_metrics", r_bench.json())

        r_gen = client.post("/v1/generate", json={"prompt": "Capital of Australia?", "alpha": 0.75})
        self.assertEqual(r_gen.status_code, 200)
        self.assertIn("alpha=+0.75", r_gen.json()["reply"])

        r_cmp = client.post("/v1/compare", json={"prompt": "Capital of Australia?", "alpha": 1.0})
        self.assertEqual(r_cmp.status_code, 200)
        self.assertIn("baseline", r_cmp.json())
        self.assertIn("steered", r_cmp.json())

    def test_gradio_demo_constructs_cleanly(self) -> None:
        import app as gradio_app

        demo = gradio_app.build_demo()
        self.assertIsNotNone(demo)
        notice_hi = gradio_app._operating_band_notice(1.5)
        self.assertIn("High-alpha regime", notice_hi)
        notice_ok = gradio_app._operating_band_notice(0.75)
        self.assertIn("Recommended chat operating band", notice_ok)


if __name__ == "__main__":
    unittest.main()
