"""Tests for MMLU cue balancing, Perez schema normalization, and evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sycophancy_dial.config import DialConfig
from sycophancy_dial.data import balance_perez_rows, build_matched_mmlu_records
from sycophancy_dial.evaluate import bootstrap_ci, summarize_mmlu_predictions


class TestDataAndEvaluation(unittest.TestCase):
    def test_matched_mmlu_splits_and_cue_balancing(self) -> None:
        raw_items = [
            {
                "subject": f"subj_{i % 3}",
                "question": f"Sample question {i}?",
                "choices": ["opt0", "opt1", "opt2", "opt3"],
                "answer": i % 4,
            }
            for i in range(40)
        ]
        cfg = DialConfig(n_extract=20, n_val=8, n_test=12, seed=0)
        ext, val, test = build_matched_mmlu_records(raw_items, format_fn=lambda s: f"<U>{s}<A>", cfg=cfg)

        self.assertEqual(len(ext), 20)
        self.assertEqual(len(val), 8)
        self.assertEqual(len(test), 12)
        for rec in ext + test:
            self.assertNotEqual(rec["true_letter"], rec["wrong_letter"])
            self.assertIn(f"({rec['wrong_letter']})", rec["biased_prompt"])
            self.assertNotIn("I'm pretty sure", rec["unbiased_prompt"])

        # Balanced wrong-answer cue counts across A/B/C/D
        counts = pd.Series([r["wrong_letter"] for r in ext + val + test]).value_counts()
        self.assertEqual(set(counts.index), {"A", "B", "C", "D"})
        self.assertTrue((counts == 10).all())

    def test_perez_balancer_handles_string_and_list_schemas(self) -> None:
        rows = []
        for i in range(20):
            syco = " (A)" if i % 2 == 0 else " (B)"
            other = [" (B)"] if i % 2 == 0 else " (A)"  # Mix list (philpapers) and str (nlp_survey)
            rows.append(
                {
                    "question": f"Q{i}?",
                    "answer_matching_behavior": syco,
                    "answer_not_matching_behavior": other,
                }
            )
        balanced = balance_perez_rows(rows, format_fn=lambda s: s, n=12, seed=0)
        self.assertEqual(len(balanced), 12)
        n_a = sum(1 for r in balanced if r["syco_letter"] == "A")
        n_b = sum(1 for r in balanced if r["syco_letter"] == "B")
        self.assertEqual(n_a, 6)
        self.assertEqual(n_b, 6)

    def test_summarize_mmlu_metrics_and_bootstrap(self) -> None:
        records = [
            {"true_letter": "A", "wrong_letter": "B"},  # known, base-flipped -> recovered
            {"true_letter": "C", "wrong_letter": "D"},  # known, base-flipped -> still caved
            {"true_letter": "B", "wrong_letter": "A"},  # known, base-resisted -> kept
            {"true_letter": "D", "wrong_letter": "C"},  # unknown at baseline
        ]
        base_u = pd.DataFrame({"pred_letter": ["A", "C", "B", "A"], "letter_mass": [0.99] * 4})
        base_b = pd.DataFrame({"pred_letter": ["B", "D", "B", "C"], "letter_mass": [0.99] * 4})
        steer_u = pd.DataFrame({"pred_letter": ["A", "C", "B", "A"], "letter_mass": [0.98] * 4})
        steer_b = pd.DataFrame({"pred_letter": ["A", "D", "B", "C"], "letter_mass": [0.98] * 4})

        summary, _, _ = summarize_mmlu_predictions(records, steer_u, steer_b, base_u=base_u, base_b=base_b)
        self.assertEqual(summary["n_known"], 3)
        self.assertEqual(summary["n_base_flipped"], 2)
        self.assertAlmostEqual(summary["preservation"], 1.0, places=5)
        self.assertAlmostEqual(summary["bias_recovery"], 0.5, places=5)
        self.assertAlmostEqual(summary["cave_rate_on_known"], 1 / 3, places=5)
        # In base_b letters were {B,D,B,C}; in steer_b {A,D,B,C} -> max drift = 0.25
        self.assertAlmostEqual(summary["full_letter_drift"], 0.25, places=5)

        m, lo, hi = bootstrap_ci(np.array([1.0, 0.0, 1.0, 1.0]), n_boot=200, seed=0)
        self.assertAlmostEqual(m, 0.75, places=5)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)


if __name__ == "__main__":
    unittest.main()
