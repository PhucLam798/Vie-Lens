"""Regression tests for scale-label C0 stored E8 resolution and coverage."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

import job_posthoc_c
import pandas as pd
from vilens.scale_analysis import AnalysisScope, current_scope, input_unit_path


def _write_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"concept_id": ids}), path)


def test_scale_c0_uses_label_e8_when_label_selection_differs_from_original(tmp_path, monkeypatch):
    """The prior original-root lookup misses seven label-selected IDs; scoped lookup covers all 20."""
    label = "llama8b"
    family = "llama"
    repo = tmp_path / "repo"
    monkeypatch.setattr(job_posthoc_c, "REPO", repo)
    original_ids = [f"orig-{i:02d}" for i in range(13)]
    label_ids = original_ids + [f"label-{i:02d}" for i in range(7)]
    name = "family=llama__format=translation__kind=generation-k1__layer=15__pass=ps__source=primary.parquet"
    original_path = repo / "results/ps" / name
    label_path = repo / "results/scale/llama8b/ps" / name
    _write_ids(original_path, original_ids)
    _write_ids(label_path, label_ids)
    cfg = {
        "scale": {"models": {label: {"family": family}}},
        "_active_model_label": label,
    }
    scope = AnalysisScope(
        label=label,
        family=family,
        rng_key=family,
        results_root=repo / "results/scale/llama8b",
        reports_root=repo / "reports/scale/llama8b",
        scale=True,
    )
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", scope)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_CONFIG", cfg)
    monkeypatch.setattr(job_posthoc_c, "FAMILIES", (family,))

    # This is the old resolution rule: configure_forward_scope sets the active
    # model label but does not install current_scope(cfg), so it fell back to
    # results/ and the seven label-only IDs were MISSING_STORED.
    legacy_scope = current_scope(cfg)
    legacy_root = legacy_scope.results_root if legacy_scope and legacy_scope.results_root else repo / "results"
    legacy_path = input_unit_path(legacy_root / "ps", cfg, label, "family={family}__format=translation__kind=generation-k1__layer=15__pass=ps__source=primary.parquet")
    legacy_ids = set(pq.read_table(legacy_path, columns=["concept_id"]).column("concept_id").to_pylist())
    expected = [{"concept_id": concept_id} for concept_id in label_ids[:20]]
    assert len(set(label_ids[:20]) - legacy_ids) == 7

    actual_root = job_posthoc_c._c_results_root(cfg)
    actual_path = job_posthoc_c._family_input_path(
        actual_root / "ps",
        family,
        "family={family}__format=translation__kind=generation-k1__layer=15__pass=ps__source=primary.parquet",
    )
    assert actual_path == label_path
    checks = job_posthoc_c._c0_stored_coverage(cfg, {family: expected}, {family: 15})
    assert [(check.name, check.status) for check in checks] == [("c0_stored_coverage", "PASS")]
    assert "20/20 present" in checks[0].detail


def test_c0_stored_coverage_fails_for_a_missing_id(tmp_path, monkeypatch):
    label = "llama8b"
    family = "llama"
    repo = tmp_path / "repo"
    monkeypatch.setattr(job_posthoc_c, "REPO", repo)
    path = repo / "results/scale/llama8b/ps/family=llama__format=translation__kind=generation-k1__layer=15__pass=ps__source=primary.parquet"
    _write_ids(path, ["present"] + [f"other-{i}" for i in range(19)])
    cfg = {"scale": {"models": {label: {"family": family}}}, "_active_model_label": label}
    scope = AnalysisScope(label, family, family, repo / "results/scale/llama8b", repo / "reports/scale/llama8b", scale=True)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", scope)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_CONFIG", cfg)
    monkeypatch.setattr(job_posthoc_c, "FAMILIES", (family,))

    checks = job_posthoc_c._c0_stored_coverage(
        cfg,
        {family: [{"concept_id": "present"}] + [{"concept_id": f"other-{i}"} for i in range(18)] + [{"concept_id": "missing"}]},
        {family: 15},
    )
    assert [(check.name, check.status) for check in checks] == [("c0_stored_coverage", "FAIL")]
    assert "19/20 present" in checks[0].detail


def test_original_c_stored_root_is_unchanged(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    monkeypatch.setattr(job_posthoc_c, "REPO", repo)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", None)
    assert job_posthoc_c._c_results_root({}) == repo / "results"


def _install_resummarize_fixture(
    tmp_path, monkeypatch, *, scale: bool, posthoc_class: str = "EN", a10_class: str = "EN", e8_text: str = "E8"
):
    label, family = "gemma12b", "gemma"
    repo = tmp_path / "repo"
    monkeypatch.setattr(job_posthoc_c, "REPO", repo)
    cfg = {"scale": {"models": {label: {"family": family}}}, "_active_model_label": label}
    scope = (
        AnalysisScope(
            label, family, label, repo / "results/scale" / label,
            repo / "reports/scale" / label, scale=True,
        )
        if scale else None
    )
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", scope)
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_CONFIG", cfg if scale else None)
    monkeypatch.setattr(job_posthoc_c, "FAMILIES", (family,))
    results_root = scope.results_root if scope else repo / "results"
    reports_root = scope.reports_root if scope else repo / "reports"
    arms = ("raw_en", "raw_fr", "raw_zh", "raw_id", "norm_matched_fr", "norm_matched_zh", "norm_matched_id")
    generated = {}
    paths = []
    for arm in arms:
        path = results_root / "posthoc_c" / f"family={family}__arm={arm}.jsonl"
        paths.append(path)
        generated[path] = [{
            "family": family, "arm": arm, "concept_id": "c1", "layer": 18,
            "answer_text": "C text" if arm == "raw_en" else arm,
            "competence_class_a10": a10_class if arm == "raw_en" else "VI",
            "posthoc_class": posthoc_class if arm == "raw_en" else "VI",
            "delta": 0.0, "zh_script_any": False, "fr_cognate_or_equal_en": False,
        }]
    monkeypatch.setattr(job_posthoc_c, "_saved_arm_paths", lambda *args, **kwargs: paths)
    monkeypatch.setattr(job_posthoc_c, "_read_jsonl", lambda path: [dict(row) for row in generated[path]])
    monkeypatch.setattr(
        job_posthoc_c, "_target_forms",
        lambda: {("c1", language, variant): "target" for language in job_posthoc_c.LANGUAGES for variant in ("released", "nospace")},
    )
    monkeypatch.setattr(
        job_posthoc_c, "target_language_class",
        lambda text, _concepts, language, *, base_class, **kwargs: posthoc_class if language == "en" else base_class,
    )
    monkeypatch.setattr(job_posthoc_c, "_peak_layers", lambda labels: {family: 18})
    monkeypatch.setattr(
        job_posthoc_c, "_classify_and_summarize",
        lambda fam, arm, rows, deltas, cfg: (
            [{"family": fam, "arm": arm, "subset": "all", "n": 1, "class": "VI", "count": 1,
              "rate": 1.0, "ci_low": 1.0, "ci_high": 1.0, "valid_draws": 1}],
            {"family": fam, "arm": arm, "n": 1, "mean_delta": 0.0, "ci_low": 0.0,
             "ci_high": 0.0, "valid_draws": 1},
        ),
    )
    monkeypatch.setattr(job_posthoc_c, "_bootstrap_values", lambda *args, **kwargs: (0.0, 0.0, 0.0, 1))
    monkeypatch.setattr(
        job_posthoc_c, "_direction_vectors",
        lambda *args: (
            {language: np.array([1.0]) for language in job_posthoc_c.LANGUAGES},
            {language: 1 for language in job_posthoc_c.LANGUAGES},
        ),
    )
    monkeypatch.setattr(
        job_posthoc_c, "_crosstab_rows",
        lambda generated: pd.DataFrame.from_records([{
            "family": family, "arm": "raw_en", "posthoc_class": posthoc_class,
            "competence_class_a10": a10_class, "count": 1,
        }]),
    )
    e8_path = job_posthoc_c._family_input_path(
        results_root / "ps", family,
        "family={family}__format=translation__kind=generation-k1__layer=18__pass=ps__source=primary.parquet",
    )
    _write_ids(e8_path, ["c1"])
    pq.write_table(pa.table({"concept_id": ["c1"], "answer_text": [e8_text], "competence_class": ["EN"]}), e8_path)
    original_read_csv = pd.read_csv

    def fake_read_csv(path, *args, **kwargs):
        name = Path(path).name
        if name == "E8_rates.csv":
            return pd.DataFrame([{"family": family, "format": "translation", "setting": "k1", "layer": 18, "en_count": 2}])
        if name == "C_delta.csv":
            return pd.DataFrame([{"family": family, "arm": arm, "n": 1, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "valid_draws": 1} for arm in arms])
        if name == "C_norms.csv":
            return pd.DataFrame([{"family": family, "language": language, "vector_norm": 1.0, "ratio_to_en": 1.0, "fit_count": 1} for language in job_posthoc_c.LANGUAGES])
        if name in {"C_rates.csv", "C_contrasts.csv"}:
            return pd.DataFrame()
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    output_root = reports_root / "posthoc"
    output_paths = [
        output_root / "C_raw_en_vs_E8.csv", output_root / "C_rates.csv", output_root / "C_contrasts.csv",
        output_root / "C_class_crosstab.csv", output_root / "C_steer_control.md",
        output_root / "superseded_bug_C_en",
    ]
    fixture = {
        "cfg": cfg, "repo": repo, "results_root": results_root, "reports_root": reports_root,
        "arm_paths": paths, "e8_path": e8_path, "output_paths": output_paths,
    }
    _assert_inside_tmp(tmp_path, fixture)
    return fixture


def _assert_inside_tmp(tmp_path, fixture):
    root = tmp_path.resolve()
    all_paths = [
        fixture["repo"], fixture["results_root"], fixture["reports_root"], fixture["e8_path"],
        *fixture["arm_paths"], *fixture["output_paths"],
    ]
    for path in all_paths:
        assert Path(path).resolve().is_relative_to(root), f"path escaped tmp_path: {path}"


def test_scale_resummarize_allows_e8_string_difference_and_writes_comparison(tmp_path, monkeypatch):
    fixture = _install_resummarize_fixture(tmp_path, monkeypatch, scale=True, e8_text="different E8")
    assert job_posthoc_c._resummarize(fixture["cfg"]) == 0
    comparison_path = fixture["output_paths"][0]
    comparison = pd.read_csv(comparison_path)
    assert comparison.loc[0, "e8_text"] == "different E8"
    assert comparison.loc[0, "c_text"] == "C text"
    assert not bool(comparison.loc[0, "string_equal"])
    assert list(comparison.columns) == ["table_title",
        "concept_id", "e8_text", "c_text", "e8_class", "c_a10_class", "string_equal", "class_equal",
    ]
    assert comparison_path.is_relative_to(tmp_path.resolve())
    assert all(path.resolve().is_relative_to(tmp_path.resolve()) for path in fixture["repo"].rglob("*"))


def test_scale_resummarize_rejects_posthoc_a10_count_mismatch(tmp_path, monkeypatch):
    fixture = _install_resummarize_fixture(tmp_path, monkeypatch, scale=True, posthoc_class="EN", a10_class="VI")
    import pytest
    with pytest.raises(AssertionError, match="raw_en/A10 count mismatch"):
        job_posthoc_c._resummarize(fixture["cfg"])
    assert all(path.resolve().is_relative_to(tmp_path.resolve()) for path in fixture["repo"].rglob("*"))


def test_original_resummarize_still_rejects_e8_count_mismatch(tmp_path, monkeypatch):
    fixture = _install_resummarize_fixture(tmp_path, monkeypatch, scale=False)
    import pytest
    with pytest.raises(AssertionError, match="raw_en count mismatch"):
        job_posthoc_c._resummarize(fixture["cfg"])
    assert all(path.resolve().is_relative_to(tmp_path.resolve()) for path in fixture["repo"].rglob("*"))
