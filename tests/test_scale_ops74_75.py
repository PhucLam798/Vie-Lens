"""Regression tests for family-keyed S7 readers and the stored-table S5 evaluator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.e8_summary import summarize
from scripts.scale_evaluate_s5 import evaluate_label
from vilens.config import load_config
from vilens.scale_analysis import apply_analysis_selection, input_unit_paths


@pytest.mark.parametrize(
    ("label", "family"),
    (("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
     ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama")),
)
def test_scale_e8_summary_finds_family_keyed_tables_and_emits_family_key(
    tmp_path: Path, label: str, family: str,
) -> None:
    cfg = load_config("configs/experiments.yaml")
    scope = apply_analysis_selection(cfg, label, repo=tmp_path)[0]
    ps = scope.results_root / "ps"
    ps.mkdir(parents=True)
    common = {
        "format": ["translation"], "setting": ["k1"], "layer": [2],
        "competence_class": ["EN"], "shared_ru_source": [False],
        "concept_id": ["c1"],
    }
    generation = ps / f"family={family}__format=translation__kind=generation-k1__layer=2__pass=ps__source=primary.parquet"
    delta = ps / f"family={family}__format=translation__kind=delta-k1__layer=2__pass=ps__source=primary.parquet"
    pd.DataFrame(common).to_parquet(generation, index=False)
    pd.DataFrame({**common, "value": [0.25]}).to_parquet(delta, index=False)
    rates, deltas = summarize(cfg, label, repo=tmp_path)
    assert rates["family"].tolist() == [family]
    assert deltas["family"].tolist() == [family]
    assert deltas["bootstrap_key"].iloc[0] == f"bootstrap|e8|{family}|translation"


def test_family_glob_rejects_mixed_scale_keys(tmp_path: Path) -> None:
    cfg = load_config("configs/experiments.yaml")
    root = tmp_path / "ps"
    root.mkdir()
    (root / "family=gemma__format=translation.parquet").touch()
    (root / "family=gemma12b__format=translation.parquet").touch()
    with pytest.raises(ValueError, match="mixed label/family keyed"):
        input_unit_paths(root, cfg, "gemma12b", "family={family}__format=*.parquet")


def test_original_s5_input_mapping_is_identity() -> None:
    cfg = load_config("configs/experiments.yaml")
    row = evaluate_label("gemma", "original", cfg, repo=Path.cwd())
    assert row["family"] == "gemma"
    assert row["status"] == "HOLDS"
    assert row["rate_ci_low"] == pytest.approx(0.75)
    assert row["contrast_ci_low"] == pytest.approx(-0.140083, abs=1e-6)


def test_s5_missing_c_outputs_are_not_evaluable(tmp_path: Path) -> None:
    cfg = load_config("configs/experiments.yaml")
    row = evaluate_label("gemma12b", "large", cfg, repo=tmp_path)
    assert row["status"] == "NOT EVALUABLE"
    assert row["n_rate"] is None and row["n_contrast"] is None


@pytest.mark.parametrize(
    ("rate_low", "contrast_low", "expected"),
    ((0.50, -0.20, "HOLDS"), (0.499999, -0.20, "FAILS"), (0.50, -0.200001, "FAILS")),
)
def test_s5_thresholds_are_inclusive_and_use_only_stored_ci_bounds(
    tmp_path: Path, rate_low: float, contrast_low: float, expected: str,
) -> None:
    cfg = load_config("configs/experiments.yaml")
    label, family = "gemma12b", "gemma"
    rates = tmp_path / "reports/scale/gemma12b/posthoc/C_rates.csv"
    contrasts = tmp_path / "reports/scale/gemma12b/posthoc/C_contrasts.csv"
    rates.parent.mkdir(parents=True)
    pd.DataFrame([{
        "family": family, "arm": "norm_matched_fr", "subset": "all", "class": "TARGET_L",
        "n": 100, "rate": 0.6, "ci_low": rate_low, "ci_high": 0.7,
    }]).to_csv(rates, index=False)
    pd.DataFrame([{
        "family": family, "arm": "norm_matched_fr", "comparison": "TARGET_L minus EN-arm EN",
        "n": 100, "contrast": -0.1, "ci_low": contrast_low, "ci_high": 0.0,
    }]).to_csv(contrasts, index=False)
    assert evaluate_label(label, "large", cfg, repo=tmp_path)["status"] == expected


def test_s5_does_not_write_lock_tables() -> None:
    source = Path("scripts/scale_evaluate_s5.py").read_text(encoding="utf-8")
    assert '"S_eval_large.csv"' not in source
    assert '"S_eval_small.csv"' not in source
    assert '"S_eval.csv"' not in source
