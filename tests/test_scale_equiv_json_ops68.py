"""OPS-68 checks for JSON provenance and equivalence-root path mapping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import job_scale_equiv


REPO = Path(__file__).parents[1]
SCRATCH = "_equiv_ops67_r4"


def _json_pair(tmp_path: Path, family: str = "gemma") -> tuple[Path, Path]:
    original = tmp_path / "results/analysis/primary" / f"family={family}" / "core_summary.json"
    reproduced = (
        tmp_path / "results/scale" / SCRATCH / family / "analysis/primary" / f"family={family}" /
        "core_summary.json"
    )
    original.parent.mkdir(parents=True, exist_ok=True)
    reproduced.parent.mkdir(parents=True, exist_ok=True)
    original.write_text(json.dumps({
        "family": family,
        "executed_commit": "original-run-commit",
        "wall_time_seconds": 10.0,
        "peak_rss_bytes": 1000,
        "frozen_analysis_commit": "frozen-analysis-commit",
        "delta_output_rows": 17,
        "outputs": [f"results/analysis/primary/family={family}/scores.parquet"],
    }), encoding="utf-8")
    reproduced.write_text(json.dumps({
        "family": family,
        "executed_commit": "equivalence-run-commit",
        "wall_time_seconds": 8.0,
        "peak_rss_bytes": 1100,
        "frozen_analysis_commit": "frozen-analysis-commit",
        "delta_output_rows": 17,
        "outputs": [
            f"results/scale/{SCRATCH}/{family}/analysis/primary/family={family}/scores.parquet"
        ],
    }), encoding="utf-8")
    return original, reproduced


def test_all_three_recorded_core_summary_pairs_pass_with_expected_leaf_lists(monkeypatch):
    monkeypatch.setenv("VIELENS_EQUIV_NAME", SCRATCH)
    for family in ("gemma", "qwen", "llama"):
        original = REPO / "results/analysis/primary" / f"family={family}" / "core_summary.json"
        reproduced = (
            REPO / "results/scale" / SCRATCH / family / "analysis/primary" / f"family={family}" /
            "core_summary.json"
        )
        result = job_scale_equiv._compare_data_table(original, reproduced, "json")
        assert result["status"] == "PASS"
        assert len(result["excluded_leaves"].split(";")) == 3
        assert set(result["excluded_leaves"].split(";")) == {
            "executed_commit", "peak_rss_bytes", "wall_time_seconds",
        }
        assert len(result["root_mapped_leaves"].split(";")) == 8
        assert set(result["root_mapped_leaves"].split(";")) == {
            f"outputs[{index}]" for index in range(8)
        }


def test_ops68_fixture_passes_and_lists_excluded_and_root_mapped_leaves(tmp_path, monkeypatch):
    monkeypatch.setenv("VIELENS_EQUIV_NAME", SCRATCH)
    original, reproduced = _json_pair(tmp_path)
    result = job_scale_equiv._compare_data_table(original, reproduced, "json")
    assert result["status"] == "PASS"
    assert set(result["excluded_leaves"].split(";")) == {
        "executed_commit", "wall_time_seconds", "peak_rss_bytes",
    }
    assert result["root_mapped_leaves"] == "outputs[0]"
    assert "delta_output_rows" in result["compared_columns"]


@pytest.mark.parametrize(
    "mutation",
    ("count", "path", "frozen_commit", "unknown_key"),
)
def test_ops68_json_non_metadata_differences_fail(tmp_path, monkeypatch, mutation):
    monkeypatch.setenv("VIELENS_EQUIV_NAME", SCRATCH)
    original, reproduced = _json_pair(tmp_path)
    data = json.loads(reproduced.read_text(encoding="utf-8"))
    if mutation == "count":
        data["delta_output_rows"] += 1
    elif mutation == "path":
        data["outputs"][0] = (
            f"results/scale/{SCRATCH}/{data['family']}/analysis/primary/other=scores.parquet"
        )
    elif mutation == "frozen_commit":
        data["frozen_analysis_commit"] = "different-frozen-analysis-commit"
    elif mutation == "unknown_key":
        data["new_unrecognized_key"] = "unexpected"
    reproduced.write_text(json.dumps(data), encoding="utf-8")
    result = job_scale_equiv._compare_data_table(original, reproduced, "json")
    assert result["status"] == "FAIL"
