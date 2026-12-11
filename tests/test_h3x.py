"""Unit tests for factual H3X post-hoc diagnostics."""

from __future__ import annotations

import csv

import pytest
import pandas as pd

from scripts.posthoc.h3x.diagnostics import (
    FROZEN_E6_DZH,
    classify_cognate,
    cognate_subset_ids,
    dzh_reproduction_gate,
    apply_zh_layer_baseline,
    baseline_la_test_gate,
    baseline_reference_gate,
    corrected_dzh_by_construction,
)
from scripts.posthoc.h3x import run as h3x_run
from scripts.posthoc.h3x.run import _analysis_results_root, _require_ops70_equivalence


def test_cognate_classification_preserves_exact_overlap_none_and_missing() -> None:
    assert classify_cognate("漢字", "汉字", "汉字") == "EXACT"
    assert classify_cognate("漢字", "汉字", "汉") == "OVERLAP"
    assert classify_cognate("漢", "汉", "字") == "NONE"
    assert classify_cognate(None, None, "汉字") == "NO_HAN"


def test_h3x_subset_construction_keeps_sino_classes_and_excludes_other_strata() -> None:
    rows = [
        {"concept_id": "a", "stratum": "sino", "class": "EXACT"},
        {"concept_id": "b", "stratum": "sino", "class": "NONE"},
        {"concept_id": "c", "stratum": "sino", "class": "OVERLAP"},
        {"concept_id": "d", "stratum": "sino", "class": "NO_HAN"},
        {"concept_id": "e", "stratum": "nonsino", "class": "EXACT"},
        {"concept_id": "f", "stratum": "ambiguous", "class": "NONE"},
    ]
    subsets = cognate_subset_ids(rows)
    assert subsets == {"sino-EXACT": {"a"}, "sino-NONE+OVERLAP": {"b", "c"}}


def test_h2_reproduction_gate_passes_within_tolerance_and_fails_outside() -> None:
    frozen = {
        model: {"estimate": 1.0, "ci_low": 0.5, "ci_high": 1.5}
        for model in ("gemma", "qwen", "llama")
    }
    close = {
        model: {"estimate": 1.0 + 1e-7, "ci_low": 0.5, "ci_high": 1.5}
        for model in frozen
    }
    passed, rows = dzh_reproduction_gate(close, frozen)
    assert passed
    assert len(rows) == 9
    assert {row["status"] for row in rows} == {"PASS"}

    far = {model: dict(values) for model, values in close.items()}
    far["llama"]["ci_high"] = 1.50001
    passed, rows = dzh_reproduction_gate(far, frozen)
    assert not passed
    assert [row["status"] for row in rows if row["model"] == "llama" and row["field"] == "ci_high"] == ["FAIL"]


def test_h2_gate_uses_hard_coded_frozen_e6_pooled_point_and_ci() -> None:
    assert FROZEN_E6_DZH == {
        "gemma": {"estimate": -0.0377752821647459, "ci_low": -0.0475678153507898, "ci_high": -0.0272009126225887},
        "qwen": {"estimate": -0.0103255175520915, "ci_low": -0.0126786712142546, "ci_high": -0.0080612072546271},
        "llama": {"estimate": 0.0076093341924023, "ci_low": 0.0042128379811695, "ci_high": 0.0108412209675329},
    }
    passed, rows = dzh_reproduction_gate(FROZEN_E6_DZH, FROZEN_E6_DZH)
    assert passed
    assert len(rows) == 9
    assert {row["status"] for row in rows} == {"PASS"}


def test_baseline_reference_gate_checks_concept_means_and_requires_all_layers() -> None:
    import pandas as pd

    corrected = {
        model: pd.DataFrame([
            {"metric": "LA", "target_lang": "zh", "format": "repetition", "layer": 1, "value": 0.2},
            {"metric": "LA", "target_lang": "zh", "format": "repetition", "layer": 1, "value": 0.4},
        ])
        for model in ("gemma", "qwen", "llama")
    }
    reference = pd.DataFrame([
        {"family": model, "target_lang": "zh", "format": "repetition", "layer": 1, "LA_corrected": 0.3}
        for model in ("gemma", "qwen", "llama")
    ])
    status, rows = baseline_reference_gate(corrected, reference)
    assert status == "PASS"
    assert len(rows) == 3
    assert {row["status"] for row in rows} == {"PASS"}

    reference = reference.iloc[:-1].copy()
    status, rows = baseline_reference_gate(corrected, reference)
    assert status == "FAIL"
    assert any(row["status"] == "FAIL" for row in rows)


def test_baseline_reference_gate_is_unavailable_without_zh_rows() -> None:
    import pandas as pd

    corrected = {model: pd.DataFrame() for model in ("gemma", "qwen", "llama")}
    reference = pd.DataFrame([{"target_lang": "en"}])
    status, rows = baseline_reference_gate(corrected, reference)
    assert status == "UNAVAILABLE"
    assert rows == []


def test_baseline_la_test_gate_compares_stored_concept_means_to_a_test_curve() -> None:
    import pandas as pd

    stored = {
        model: pd.DataFrame([
            {"metric": "LA", "target_lang": "zh", "format": "repetition", "layer": 1, "value": 0.2},
            {"metric": "LA", "target_lang": "zh", "format": "repetition", "layer": 1, "value": 0.4},
            {"metric": "LA", "target_lang": "en", "format": "repetition", "layer": 1, "value": 7.0},
        ])
        for model in ("gemma", "qwen", "llama")
    }
    reference = pd.DataFrame([
        {"family": model, "target_lang": "zh", "format": "repetition", "layer": 1, "LA_test": 0.3}
        for model in ("gemma", "qwen", "llama")
    ])
    status, rows = baseline_la_test_gate(stored, reference)
    assert status == "PASS"
    assert len(rows) == 3
    assert {row["status"] for row in rows} == {"PASS"}

    reference.loc[0, "LA_test"] = 0.30001
    status, rows = baseline_la_test_gate(stored, reference)
    assert status == "FAIL"
    assert any(row["status"] == "FAIL" for row in rows)

    status, rows = baseline_la_test_gate(stored, reference.iloc[0:0])
    assert status == "UNAVAILABLE"
    assert rows == []


def test_curve_level_baseline_corrected_dzh_is_raw_exactly() -> None:
    raw = [{
        "model": "gemma", "format": "repetition", "estimate": -0.03,
        "ci_low": -0.04, "ci_high": -0.02, "bootstrap_key": "bootstrap|h3x|gemma|repetition|all",
        "correction": "raw", "label": "POST-HOC", "status": "COMPUTED",
    }]
    corrected = corrected_dzh_by_construction(raw)
    assert corrected[0]["estimate"] == raw[0]["estimate"]
    assert corrected[0]["ci_low"] == raw[0]["ci_low"]
    assert corrected[0]["ci_high"] == raw[0]["ci_high"]
    assert corrected[0]["bootstrap_key"] == raw[0]["bootstrap_key"]
    assert corrected[0]["correction"] == "A_vibase_curve_cancelled"
    assert corrected[0]["status"] == "COMPUTED_BY_CONSTRUCTION"


@pytest.mark.parametrize(("baseline_status", "expect_corrected"), (("PASS", True), ("FAIL", False)))
def test_h2a_persists_raw_before_isolated_corrected_gate(
    tmp_path, monkeypatch, baseline_status: str, expect_corrected: bool
) -> None:
    import shutil

    shutil.copytree("configs", tmp_path / "configs")
    reference_path = tmp_path / "reports/posthoc/A_vibase_curves.csv"
    reference_path.parent.mkdir(parents=True)
    pd.DataFrame([{"family": "gemma", "target_lang": "zh", "LA_test": 0.2}]).to_csv(reference_path, index=False)
    analysis_root = tmp_path / "results/analysis/primary"
    for model in ("gemma", "qwen", "llama"):
        family_root = analysis_root / f"family={model}"
        family_root.mkdir(parents=True)
        pd.DataFrame([{
            "format": "repetition", "layer": 1, "target_lang": "zh", "metric": "LA",
            "value": 0.2, "concept_id": "c1",
        }]).to_parquet(family_root / "la.parquet", index=False)

    raw_rows = [{
        "model": "gemma", "model_id": "model-id", "format": "repetition", "subset": "all",
        "correction": "raw", "estimate": 0.1, "ci_low": 0.0, "ci_high": 0.2,
        "n_sino": 1, "n_nonsino": 1, "layers": "1",
        "bootstrap_key": "bootstrap|h3x|gemma|repetition|all",
        "label": "POST-HOC", "status": "COMPUTED",
    }]
    monkeypatch.setattr(h3x_run, "_require_ops70_equivalence", lambda _repo: None)
    monkeypatch.setattr(h3x_run, "_dzh_frames", lambda _cfg, _repo: (
        [{"model": "gemma", "field": "estimate", "status": "PASS"}], raw_rows, {}
    ))
    observed_order = []

    def baseline_gate(_stored, _reference):
        assert (tmp_path / "results/posthoc/H3X/dzh_raw.csv").is_file()
        observed_order.append("baseline")
        return baseline_status, [{"status": baseline_status}]

    monkeypatch.setattr(h3x_run, "baseline_la_test_gate", baseline_gate)
    monkeypatch.setattr(
        h3x_run, "corrected_dzh_by_construction",
        lambda rows: [dict(rows[0], correction="A_vibase_curve_cancelled")],
    )
    monkeypatch.setattr(h3x_run, "capture_run_git", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        h3x_run, "build_provenance",
        lambda *_args, **kwargs: {"expected_row_count": kwargs["expected_row_count"]},
    )
    assert h3x_run.run_h2(repo=tmp_path) == 0
    result_root = tmp_path / "results/posthoc/H3X"
    assert (result_root / "dzh_raw.csv").is_file()
    assert (result_root / "baseline_la_test_gate.csv").is_file()
    assert (result_root / "dzh_baseline_corrected.csv").is_file() is expect_corrected
    assert observed_order == ["baseline"]


def test_h2a_reproduction_gate_failure_writes_no_outputs(tmp_path, monkeypatch) -> None:
    import shutil

    shutil.copytree("configs", tmp_path / "configs")
    monkeypatch.setattr(h3x_run, "_require_ops70_equivalence", lambda _repo: None)
    monkeypatch.setattr(h3x_run, "_dzh_frames", lambda _cfg, _repo: (
        [{"model": "gemma", "field": "estimate", "status": "FAIL"}], [], {}
    ))
    assert h3x_run.run_h2(repo=tmp_path) == 2
    assert not (tmp_path / "results/posthoc/H3X").exists()


def test_h3x_analysis_root_uses_validated_nested_e7_setting(tmp_path) -> None:
    assert _analysis_results_root({"e7": {"analysis_results_dir": "results/analysis/primary"}}, tmp_path) == (
        tmp_path / "results/analysis/primary"
    )


def test_h3x_equivalence_gate_requires_32_chain_rows_and_rejects_8677_record(tmp_path) -> None:
    root = tmp_path / "reports/scale/_equiv_ops67"
    root.mkdir(parents=True)
    path = root / "equivalence.csv"
    fields = ("table", "status", "expected_verdict", "reproduced_path")

    def write(rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    old_8677 = [
        {"table": f"required-{index}", "status": "PASS", "expected_verdict": "PASS|PASS_TOL",
         "reproduced_path": f"results/scale/_equiv_ops69/required-{index}"}
        for index in range(96)
    ] + [
        {"table": f"trial-{index}", "status": "NOT_APPLICABLE_GENERATION_TIME",
         "expected_verdict": "NOT_APPLICABLE_GENERATION_TIME",
         "reproduced_path": f"results/scale/_equiv_ops69/trial-{index}"}
        for index in range(3)
    ]
    write(old_8677)
    with pytest.raises(RuntimeError, match=r"required 96 \+ 32 \+ 3 rows"):
        _require_ops70_equivalence(tmp_path)

    complete = [
        {"table": f"required-{index}", "status": "PASS", "expected_verdict": "PASS|PASS_TOL",
         "reproduced_path": f"results/scale/_equiv_ops70/required-{index}"}
        for index in range(96)
    ] + [
        {"table": f"legacy_chain/table-{index}", "status": "PASS_TOL",
         "expected_verdict": "PASS|PASS_TOL",
         "reproduced_path": f"results/scale/_equiv_ops70/chain-{index}"}
        for index in range(32)
    ] + [
        {"table": f"trial-{index}", "status": "NOT_APPLICABLE_GENERATION_TIME",
         "expected_verdict": "NOT_APPLICABLE_GENERATION_TIME",
         "reproduced_path": f"results/scale/_equiv_ops70/trial-{index}"}
        for index in range(3)
    ]
    write(complete)
    _require_ops70_equivalence(tmp_path)
    stale = [dict(row, reproduced_path=row["reproduced_path"].replace("_equiv_ops70", "_equiv_ops69")) for row in complete]
    write(stale)
    with pytest.raises(RuntimeError, match="fresh complete all-pass _equiv_ops70"):
        _require_ops70_equivalence(tmp_path)
    missing_chain = [dict(row) for row in complete]
    missing_chain[96]["table"] = "required-extra"
    write(missing_chain)
    with pytest.raises(RuntimeError, match="32 derived chain rows"):
        _require_ops70_equivalence(tmp_path)


def test_h2_zh_baseline_subtraction_uses_matching_format_and_layer() -> None:
    import pandas as pd

    la = pd.DataFrame([
        {"format": "repetition", "layer": 2, "target_lang": "zh", "metric": "LA", "value": 0.8},
        {"format": "repetition", "layer": 2, "target_lang": "zh", "metric": "LA", "value": 0.6},
        {"format": "translation", "layer": 2, "target_lang": "zh", "metric": "LA", "value": 0.7},
    ])
    baseline = pd.DataFrame([
        {"format": "repetition", "layer": 2, "target_lang": "zh", "LA_vibase": 0.1},
        {"format": "translation", "layer": 2, "target_lang": "zh", "LA_vibase": 0.2},
    ])
    corrected = apply_zh_layer_baseline(la, baseline)
    assert corrected["value"].tolist() == pytest.approx([0.7, 0.5, 0.5])
