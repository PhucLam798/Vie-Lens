"""Synthetic checks for R5 R0 row alignment and diagnostic summaries."""

from __future__ import annotations

import pandas as pd
import pytest

from vilens.r5_diagnostics import (
    align_diagnostic_rows,
    delta_summary,
    grouped_delta_summaries,
    layer_band,
)


def _row(tok_idx: int, token_id: int, value: float, layer: int = 2) -> dict[str, object]:
    return {
        "model": "tiny",
        "model_revision": "rev",
        "pass": "pl",
        "format": "repetition",
        "condition": "diac",
        "fewshot_set": 1,
        "concept_id": "c1",
        "target_lang": "vi",
        "target_variant": "released",
        "role": "correct",
        "ref_concept_id": "c1",
        "tok_idx": tok_idx,
        "token_id": token_id,
        "is_content": True,
        "layer": layer,
        "metric": "lens_logprob",
        "value": value,
    }


def test_diagnostic_marks_token_id_mismatch_without_losing_row_alignment() -> None:
    actual = pd.DataFrame([_row(0, 13, -1.0)])
    stored = pd.DataFrame([_row(0, 14, -1.2)])
    aligned = align_diagnostic_rows(actual, stored, mode="A")
    assert len(aligned) == 1
    assert bool(aligned.loc[0, "row_match"])
    assert not bool(aligned.loc[0, "token_id_match"])
    assert aligned.loc[0, "abs_delta"] == pytest.approx(0.2)
    assert delta_summary(aligned)["token_id_match_rate"] == 0.0


def test_alignment_ignores_extra_rows_from_the_same_stored_unit() -> None:
    actual = pd.DataFrame([_row(0, 13, -1.0)])
    stored = pd.DataFrame([_row(0, 13, -1.1), _row(1, 15, -2.0)])
    aligned = align_diagnostic_rows(actual, stored, mode="A")
    assert len(aligned) == len(actual)
    assert aligned["row_match"].all()
    assert delta_summary(aligned)["max_abs_delta"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("column", "actual_value", "stored_value"),
    [("pass", "pl", 1), ("fewshot_set", 1, "1")],
)
def test_type_mismatch_in_row_key_is_reported_not_silently_matched(
    column: str, actual_value: object, stored_value: object
) -> None:
    actual = pd.DataFrame([{**_row(0, 13, -1.0), column: actual_value}])
    stored = pd.DataFrame([{**_row(0, 13, -1.2), column: stored_value}])
    aligned = align_diagnostic_rows(actual, stored, mode="A")
    summary = delta_summary(aligned)
    assert summary["n_rows"] == 1
    assert summary["n_matched"] == 0
    assert summary["row_match_rate"] == 0.0
    assert column in aligned.attrs["mismatch_key_columns"]
    assert aligned.loc[0, "mismatch_key_columns"] == column
    assert len(aligned.attrs["unmatched_examples"]) == 1
    by_role = grouped_delta_summaries(aligned, "role")
    assert by_role["correct"]["n_rows"] == 1
    assert by_role["correct"]["n_matched"] == 0
    assert by_role["correct"]["row_match_rate"] == 0.0


def test_shifted_tok_idx_control_compares_neighboring_token_rows() -> None:
    actual = pd.DataFrame([_row(0, 13, -1.0), _row(1, 15, -2.0)])
    stored = pd.DataFrame([_row(1, 15, -2.5), _row(2, 18, -3.0)])
    shifted = align_diagnostic_rows(actual, stored, mode="shift", shifted_control=True)
    assert len(shifted) == 2
    assert shifted["row_match"].all()
    assert not shifted["token_id_match"].any()
    assert delta_summary(shifted)["max_abs_delta"] == pytest.approx(1.5)


def test_diagnostic_summary_reports_quantiles_and_layer_groups() -> None:
    actual = pd.DataFrame([_row(0, 13, -1.0, 0), _row(1, 15, -2.0, 5)])
    stored = pd.DataFrame([_row(0, 13, -1.1, 0), _row(1, 15, -2.4, 5)])
    aligned = align_diagnostic_rows(actual, stored, mode="B")
    summary = delta_summary(aligned, group_column="layer")
    assert summary["n_rows"] == 2
    assert summary["token_id_match_rate"] == 1.0
    assert summary["max_abs_delta"] == pytest.approx(0.4)
    assert layer_band(0, 28) == "embedding"
    assert layer_band(5, 28) == "early"
    assert layer_band(14, 28) == "middle"
    assert layer_band(28, 28) == "final"


def test_grouped_summaries_cover_every_present_role_and_variant() -> None:
    actual = pd.DataFrame([
        {**_row(0, 13, -1.0), "role": "correct", "target_variant": "released"},
        {**_row(0, 13, -1.2), "role": "path", "target_variant": "vi_nodiac"},
    ])
    stored = pd.DataFrame([
        {**_row(0, 13, -1.1), "role": "correct", "target_variant": "released"},
        {**_row(0, 13, -1.7), "role": "path", "target_variant": "vi_nodiac"},
    ])
    aligned = align_diagnostic_rows(actual, stored, mode="A")
    by_role = grouped_delta_summaries(aligned, "role")
    by_variant = grouped_delta_summaries(aligned, "target_variant")
    assert set(by_role) == {"correct", "path"}
    assert by_role["path"]["max_abs_delta"] == pytest.approx(0.5)
    assert set(by_variant) == {"released", "vi_nodiac"}
