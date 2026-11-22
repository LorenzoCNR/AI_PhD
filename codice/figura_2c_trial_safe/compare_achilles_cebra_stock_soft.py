"""Compare Achilles stock-sampler CEBRA against unchanged Soft 2c fits.

This renderer is read-only with respect to all model artifacts. It does not fit,
retrain, or modify CEBRA or Soft models.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from prepare_data import DEFAULT_OUTPUT
import compare_new_cebra_soft as comparison

ROOT = DEFAULT_OUTPUT / "Achilles_CEBRA_sample"
comparison.NEW_ROOT = ROOT
comparison.OUTPUT_ROOT = ROOT / "comparison_with_existing_soft"
comparison.RATS = ("achilles",)
comparison.MODELS = (
    ("cebra_cnn", "CEBRA (stock sampler)", ROOT),
    ("soft_stable_cnn", "Soft CNN", comparison.SOURCE_ROOT),
    ("soft_stable_transformer", "Soft Transformer", comparison.SOURCE_ROOT),
)
comparison.MODEL_OUTPUT_IDS = {
    "cebra_cnn": "cebra_stock",
    "soft_stable_cnn": "soft_cnn",
    "soft_stable_transformer": "soft_transformer",
}


if __name__ == "__main__":
    comparison.main(["--rat", "achilles"])
