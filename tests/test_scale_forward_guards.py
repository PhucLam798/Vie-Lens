from __future__ import annotations

import json
import logging

import pandas as pd

import job_posthoc_c
import job_ps_steer
from vilens.scale_analysis import AnalysisScope


def test_scale_e8_uses_registered_n_under_100_not_estimable_without_generation(tmp_path, monkeypatch) -> None:
    cfg = {
        "_active_model_label": "gemma1b",
        "scale": {"models": {"gemma1b": {}}, "results_root": "results/scale", "reports_root": "reports/scale"},
    }
    monkeypatch.setattr(job_ps_steer, "REPO", tmp_path)
    monkeypatch.setattr(job_ps_steer, "FAMILIES", ("gemma",))
    result = job_ps_steer._run_job(
        cfg, "primary", {"gemma": {"translation": [{}] * 99}}, {},
        logging.getLogger("test-scale-e8"), None,
    )
    output = tmp_path / "reports/scale/gemma1b/E8_not_estimable.json"
    record = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert record == {"model_label": "gemma1b", "status": "NOT ESTIMABLE", "n": 99, "minimum": 100}


def test_scale_c_peak_uses_own_e8_rates_and_earliest_layer_on_ties(monkeypatch, tmp_path) -> None:
    scope = AnalysisScope("gemma1b", "gemma", "gemma", tmp_path, tmp_path, scale=True)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", scope)
    monkeypatch.setattr(job_posthoc_c, "FAMILIES", ("gemma",))
    monkeypatch.setattr(job_posthoc_c, "_reports_root", lambda: tmp_path)
    monkeypatch.setattr(
        job_posthoc_c.pd, "read_csv",
        lambda _path: pd.DataFrame({
            "family": ["gemma", "gemma", "gemma"],
            "format": ["translation"] * 3,
            "setting": ["k1"] * 3,
            "layer": [8, 12, 14],
            "en_rate": [0.2, 0.9, 0.9],
        }),
    )
    assert job_posthoc_c._peak_layers() == {"gemma": 12}
