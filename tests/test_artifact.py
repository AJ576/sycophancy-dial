"""Tests for the saved L18-26 band probe artifact and config alignment."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sycophancy_dial.config import DEFAULT_ARTIFACT_PATH, DEFAULT_CONFIG_PATH, DialConfig
from sycophancy_dial.steering import load_band_artifact, make_band_spec


class TestBandArtifact(unittest.TestCase):
    def test_artifact_exists_and_schema_valid(self) -> None:
        self.assertTrue(DEFAULT_ARTIFACT_PATH.exists(), f"Missing artifact at {DEFAULT_ARTIFACT_PATH}")
        art = load_band_artifact(DEFAULT_ARTIFACT_PATH)
        self.assertEqual(art.band_layers, list(range(18, 27)))
        self.assertEqual(art.config.get("model_id"), "Qwen/Qwen3-4B-Instruct-2507")

        for layer in art.band_layers:
            vec = art.band_probe_vecs[layer]
            self.assertEqual(tuple(vec.shape), (2560,))
            self.assertAlmostEqual(float(vec.norm().item()), 1.0, places=4)
            self.assertGreater(art.band_scales[layer], 0.0)
            self.assertGreater(art.band_aurocs[layer], 0.80)
            self.assertLessEqual(art.band_aurocs[layer], 1.0)

        df = art.summary_dataframe()
        self.assertEqual(len(df), 9)
        self.assertAlmostEqual(float(df.loc[df["layer"] == 24, "cv_auroc_5fold"].iloc[0]), 0.9743, places=4)

    def test_yaml_config_matches_artifact(self) -> None:
        cfg = DialConfig.from_yaml(DEFAULT_CONFIG_PATH)
        art = load_band_artifact(DEFAULT_ARTIFACT_PATH)
        self.assertEqual(cfg.model_id, art.config["model_id"])
        self.assertEqual(cfg.band_layers, art.band_layers)
        self.assertEqual(cfg.n_extract, art.config["n_extract"])
        self.assertEqual(cfg.n_test, art.config["n_test"])

    def test_random_spec_is_norm_matched_and_orthogonal_ish(self) -> None:
        art = load_band_artifact(DEFAULT_ARTIFACT_PATH)
        steered = make_band_spec(art, alpha=0.75)
        rand0 = make_band_spec(art, alpha=0.75, random_seed=0)
        rand1 = make_band_spec(art, alpha=0.75, random_seed=1)

        for (l_s, v_s, s_s), (l_r, v_r, s_r), (_, v_r1, _) in zip(
            steered["layers"], rand0["layers"], rand1["layers"], strict=True
        ):
            self.assertEqual(l_s, l_r)
            self.assertTrue(math.isclose(s_s, s_r, rel_tol=1e-6))
            self.assertAlmostEqual(float(v_r.norm().item()), 1.0, places=5)
            self.assertFalse(v_s.allclose(v_r))
            self.assertFalse(v_r.allclose(v_r1))


if __name__ == "__main__":
    unittest.main()
