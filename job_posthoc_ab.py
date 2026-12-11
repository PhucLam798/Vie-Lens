"""CPU analysis job for exploratory LA calibration and token-count analyses."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

from vilens import env_guard

env_guard.guard(offline=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import json
import logging
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vilens.analysis.bootstrap import bootstrap_means, concept_indices
from vilens.analysis.freeze import assert_frozen_analysis_tree
from vilens.analysis.la import (
    classification_accuracy,
    fit_layer_directions,
    native_validation_cosines,
    normalized_alignment,
    random_cosine_values,
    random_unit_directions,
)
from vilens.analysis.rise import concept_rise_curves, decision_rule_quantities, maxima_by_language
from vilens.analysis.scores import content_token_scores, matched_distractor_deltas
from vilens.config import load_config, study_models
from vilens.scale_analysis import AnalysisScope, apply_analysis_selection, current_scope, input_unit_path, scoped_output_root, tier_labels
from vilens.derived import stream
from vilens.posthoc import (
    AGGREGATIONS,
    direction_geometry,
    LANGUAGES,
    POSTHOC_TITLE,
    category_design,
    cluster_bootstrap_ols,
    lens_rule_flags,
    percentile_ci,
    pooled_language_design,
)
from vilens.preflight import Check, format_checks, preflight_ok, run_preflight

LOGGER = logging.getLogger("job_posthoc_ab")
FORMATS = ("repetition", "translation")
LA_LANGUAGES = ("en", "zh", "fr", "id")
PRIMARY_VARIANTS = {"vi": "released", "en": "released", "zh": "nospace", "fr": "released", "id": "released"}
LONG_COLUMNS = [
    "model", "model_revision", "pass", "format", "condition", "fewshot_set",
    "concept_id", "target_lang", "target_variant", "role", "ref_concept_id",
    "tok_idx", "token_id", "is_content", "layer", "metric", "value",
]
_ACTIVE_SCOPE: AnalysisScope | None = None


def _reports_root() -> Path:
    """Resolve the selected report root while retaining the original default."""
    return _ACTIVE_SCOPE.reports_root if _ACTIVE_SCOPE and _ACTIVE_SCOPE.reports_root else REPO / "reports"


def _frozen_summary_root() -> Path:
    """Resolve primary summary inputs without changing their original row layout."""
    if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.equiv:
        return REPO / "reports/scale/_equiv/_group"
    return _reports_root()


def _analysis_results_root(cfg: Mapping[str, Any]) -> Path:
    """Resolve inputs from the selected scale or equivalence run root."""
    scope = current_scope(cfg)
    if scope is not None and (scope.scale or scope.equiv):
        return scope.results_root / "analysis/primary"
    return REPO / "results/analysis/primary"


def _rng_model(model: str) -> str:
    """Preserve original keys and map scale model keys to their family stream."""
    return _ACTIVE_SCOPE.rng_key if _ACTIVE_SCOPE and _ACTIVE_SCOPE.scale else model


def _rng_key(key: str) -> str:
    """Map only the selected scale label component inside a frozen stream key."""
    if _ACTIVE_SCOPE is None or not _ACTIVE_SCOPE.scale:
        return key
    return key.replace(f"|{_ACTIVE_SCOPE.label}|", f"|{_ACTIVE_SCOPE.rng_key}|")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file as typed row dictionaries."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a POSTHOC-ABC CSV with a title column on every row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    if "table_title" in output.columns:
        output["table_title"] = POSTHOC_TITLE
    else:
        output.insert(0, "table_title", POSTHOC_TITLE)
    output.to_csv(path, index=False)


def _logger() -> logging.Logger:
    """Configure timestamps to stdout and the configured logs directory."""
    from vilens.cli import setup_logging

    return setup_logging("job_posthoc_ab", "logs")


def _preflight(cfg: dict[str, Any], gpu: bool) -> tuple[bool, list[dict[str, Any]]]:
    """Check source manifests, P-D/P-L units, pins, locks, and output directories."""
    from vilens.data import load_prompt_file, prompt_file_paths
    from scripts.analyze_core import _primary_prompt_records, _planned_primary_units, _primary_scope_ids, _read_jsonl_rows

    inputs: list[str] = [str(cfg["paths"]["concepts_jsonl"])]
    prompt_paths = prompt_file_paths(cfg)
    for stem in cfg["pl"]["primary"]["files"]:
        selected = Path(prompt_paths[str(stem)])
        inputs.append(str(selected if selected.is_absolute() else REPO / selected))
    relative_inputs = [str(Path(value).resolve().relative_to(REPO.resolve())) for value in inputs]
    records = _primary_prompt_records(cfg, REPO)
    main_ids, _ = _primary_scope_ids(REPO, cfg)
    selected_records = [row for row in records if str(row.get("concept_id")) in main_ids]
    checks = run_preflight(
        cfg,
        repo_root=REPO,
        step="POSTHOC-ABC",
        gpu=gpu,
        inputs=relative_inputs,
        families=[str(value) for value in cfg["pd"]["families"]],
        records=selected_records,
        output_dirs=[_reports_root() / "posthoc", scoped_output_root(cfg, "results", repo=REPO) / "posthoc_c"],
        entrypoint=Path(__file__),
    )
    inventory: list[dict[str, Any]] = []
    for frozen_path in (
        _frozen_summary_root() / "E2-E5_rules.csv",
        _frozen_summary_root() / "E2-E5_la_curves.csv",
    ):
        if frozen_path.is_file():
            checks.append(Check(
                "frozen primary summary", "PASS",
                f"{frozen_path.relative_to(REPO)}; bytes={frozen_path.stat().st_size}",
            ))
        else:
            checks.append(Check(
                "frozen primary summary", "FAIL", f"missing {frozen_path}",
            ))
    for family in cfg["pd"]["families"]:
        la_path = _analysis_results_root(cfg) / f"family={family}" / "la.parquet"
        summary_path = _analysis_results_root(cfg) / f"family={family}" / "la_summary.parquet"
        for stored_path in (la_path, summary_path):
            if stored_path.is_file():
                checks.append(Check(
                    "stored primary LA", "PASS",
                    f"{stored_path.relative_to(REPO)}; bytes={stored_path.stat().st_size}; rows={pq.ParquetFile(stored_path).metadata.num_rows}",
                ))
            else:
                checks.append(Check("stored primary LA", "FAIL", f"missing {stored_path}"))
    for family in cfg["pd"]["families"]:
        for fmt, parquet_path in _planned_primary_units(
            selected_records, str(family), REPO / str(cfg["pl"]["results_dir"]), cfg
        ):
            if fmt not in FORMATS:
                continue
            index_path = parquet_path.with_suffix(".resid_index.jsonl")
            residual_path = parquet_path.with_suffix(".resid.npy")
            required = (parquet_path, index_path, residual_path)
            missing = [str(value) for value in required if not value.is_file()]
            if missing:
                checks.append(Check("P-L test residuals", "FAIL", "; ".join(missing)))
                continue
            index_rows = _read_jsonl_rows(index_path)
            residual = np.load(residual_path, mmap_mode="r", allow_pickle=False)
            table_schema = pq.read_schema(parquet_path)
            missing_columns = sorted(set(LONG_COLUMNS) - set(table_schema.names))
            if missing_columns:
                checks.append(Check(
                    "P-L token scores", "FAIL",
                    f"{parquet_path}: missing required columns {missing_columns}",
                ))
            else:
                checks.append(Check(
                    "P-L token scores", "PASS",
                    f"{parquet_path.relative_to(REPO)}; bytes={parquet_path.stat().st_size}; rows={pq.ParquetFile(parquet_path).metadata.num_rows}; columns={len(table_schema.names)}",
                ))
            if residual.ndim != 3 or residual.shape[0] != len(index_rows):
                checks.append(Check(
                    "P-L test residuals", "FAIL",
                    f"{residual_path}: shape={residual.shape}, index_rows={len(index_rows)}",
                ))
            else:
                checks.append(Check(
                    "P-L test residuals", "PASS",
                    f"{family}/{fmt}: {residual_path}; shape={residual.shape}",
                ))
            inventory.append({
                "family": str(family), "format": str(fmt),
                "parquet_path": str(parquet_path.relative_to(REPO)),
                "parquet_bytes": parquet_path.stat().st_size,
                "parquet_rows": int(pq.ParquetFile(parquet_path).metadata.num_rows),
                "parquet_shape": json.dumps([int(pq.ParquetFile(parquet_path).metadata.num_rows), len(pq.ParquetFile(parquet_path).schema.names)]),
                "index_path": str(index_path.relative_to(REPO)),
                "index_bytes": index_path.stat().st_size,
                "residual_path": str(residual_path.relative_to(REPO)),
                "residual_bytes": residual_path.stat().st_size,
                "residual_shape": json.dumps(list(residual.shape)),
                "index_rows": len(index_rows), "table_title": POSTHOC_TITLE,
            })
    # P-D residuals and associated row-index parquet must match the frozen five-way split.
    for family in cfg["pd"]["families"]:
        for fmt in FORMATS:
            p = input_unit_path(
                REPO / str(cfg["pd"]["results_dir"]), cfg, str(family),
                f"family={{family}}__format={fmt}__pass=pd__source=matched.parquet",
            )
            arr = p.with_suffix(".resid.npy")
            if not p.is_file() or not arr.is_file():
                checks.append(Check("P-D residuals", "FAIL", f"missing {p} or {arr}"))
                continue
            idx = pq.read_table(p, columns=["row", "lang", "split"]).to_pandas()
            values = np.load(arr, mmap_mode="r", allow_pickle=False)
            if values.ndim != 3 or values.shape[0] != len(idx):
                checks.append(Check("P-D residuals", "FAIL", f"shape/index mismatch {family}/{fmt}"))
            else:
                checks.append(Check("P-D residuals", "PASS", f"{family}/{fmt}: {values.shape}"))
    try:
        assert_frozen_analysis_tree(REPO)
        checks.append(Check("frozen analysis tree", "PASS", "primary analysis identity verified"))
    except Exception as exc:
        checks.append(Check("frozen analysis tree", "FAIL", f"{type(exc).__name__}: {exc}"))
    return preflight_ok(checks), [{"check": x.name, "status": x.status, "detail": x.detail} for x in checks] + inventory


def _primary_la_recompute(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thin wrapper over the exact primary LA implementation and P-L unit plan."""
    from scripts.analyze_core import _compute_la_source, _primary_scope_ids

    main_ids, _ = _primary_scope_ids(REPO, cfg)
    return _compute_la_source(
        "primary",
        config=cfg,
        repo=REPO,
        main_ids=main_ids,
        formats_override=FORMATS,
    )


def _stored_la_comparisons(
    recomputed: pd.DataFrame, family_by_model: Mapping[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare recomputed English curves to both frozen primary LA sources."""
    root = _reports_root() / "posthoc"
    report_curves = pd.read_csv(_frozen_summary_root() / "E2-E5_la_curves.csv")
    report_curves = report_curves.loc[
        report_curves["metric"].astype(str).eq("LA")
        & report_curves["target_lang"].astype(str).eq("en")
        & report_curves["format"].astype(str).isin(FORMATS)
        & report_curves["model"].astype(str).isin(family_by_model)
    ].copy()
    report_curves["family"] = report_curves["model"].astype(str).map(family_by_model)
    stored_rows: list[pd.DataFrame] = []
    for family in family_by_model.values():
        path = _analysis_results_root({"_analysis_scope": _ACTIVE_SCOPE}) / f"family={family}" / "la.parquet"
        frame = pq.read_table(path).to_pandas()
        frame = frame.loc[
            frame["metric"].astype(str).eq("LA")
            & frame["target_lang"].astype(str).eq("en")
            & frame["format"].astype(str).isin(FORMATS)
        ].copy()
        frame["family"] = family
        stored_rows.append(frame[["family", "format", "layer", "value"]])
    parquet_curves = pd.concat(stored_rows, ignore_index=True)
    recomputed_curves = (
        recomputed.loc[
            recomputed["metric"].astype(str).eq("LA")
            & recomputed["target_lang"].astype(str).eq("en")
        ]
        .groupby(["model", "format", "layer"], sort=True, as_index=False)["value"]
        .mean()
    )
    recomputed_curves["family"] = recomputed_curves["model"].astype(str).map(family_by_model)
    parquet_curves = (
        parquet_curves.groupby(["family", "format", "layer"], sort=True, as_index=False)["value"]
        .mean().rename(columns={"value": "stored_parquet"})
    )
    report_point = report_curves[["family", "format", "layer", "value"]].rename(
        columns={"value": "stored_report"}
    )
    rebuilt = recomputed_curves[["family", "format", "layer", "value"]].rename(
        columns={"value": "recomputed"}
    )
    comparison = rebuilt.merge(parquet_curves, on=["family", "format", "layer"], how="outer", validate="one_to_one")
    comparison = comparison.merge(report_point, on=["family", "format", "layer"], how="outer", validate="one_to_one")
    comparison["delta_parquet"] = comparison["recomputed"] - comparison["stored_parquet"]
    comparison["delta_report"] = comparison["recomputed"] - comparison["stored_report"]
    comparison["match_parquet"] = np.isfinite(comparison["delta_parquet"]) & (comparison["delta_parquet"].abs() <= 1e-5)
    comparison["match_report"] = np.isfinite(comparison["delta_report"]) & (comparison["delta_report"].abs() <= 1e-5)
    comparison["match"] = comparison["match_parquet"] & comparison["match_report"]
    _write_csv(comparison, root / "A0_la_gate.csv")
    return comparison, report_curves, parquet_curves


def _p_d_bundle(family: str, fmt: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Load one P-D residual unit by memory map and validate frozen split counts."""
    path = input_unit_path(
        REPO / str(cfg["pd"]["results_dir"]), cfg, family,
        f"family={{family}}__format={fmt}__pass=pd__source=matched.parquet",
    )
    index = pq.read_table(path, columns=["row", "lang", "split"]).to_pandas()
    values = np.load(path.with_suffix(".resid.npy"), mmap_mode="r", allow_pickle=False)
    if values.shape[0] != len(index) or values.dtype != np.float32:
        raise ValueError(f"P-D index/residual mismatch for {family}/{fmt}")
    index = index.sort_values("row", kind="stable").reset_index(drop=True)
    if not np.array_equal(index["row"].to_numpy(dtype=np.int64), np.arange(len(index))):
        raise AssertionError(f"P-D row coordinates are not contiguous for {family}/{fmt}")
    fit = index["split"].astype(str).eq("fit").to_numpy()
    valid = index["split"].astype(str).eq("validate").to_numpy()
    languages = LANGUAGES
    if int(fit.sum()) != 530 or int(valid.sum()) != 130:
        raise AssertionError(f"Expected 530 fit/130 validate rows, got {fit.sum()}/{valid.sum()}")
    for split_mask in (fit, valid):
        counts = index.loc[split_mask, "lang"].astype(str).value_counts().to_dict()
        expected = 106 if split_mask is fit else 26
        if any(int(counts.get(language, 0)) != expected for language in languages):
            raise AssertionError(f"P-D class counts differ for {family}/{fmt}: {counts}")
    return {"path": path, "index": index, "values": values, "fit": fit, "valid": valid}


def _a_geometry_and_vibase(
    cfg: dict[str, Any],
    gate_layers: Mapping[tuple[str, str], Sequence[int]],
    recomputed: pd.DataFrame,
    family_by_model: Mapping[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    """Compute direction geometry, test and VI-baseline curves, and cache bundles."""
    geometry_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    bundles: dict[tuple[str, str], dict[str, Any]] = {}
    for model, family in family_by_model.items():
        for fmt in FORMATS:
            pd_bundle = _p_d_bundle(family, fmt, cfg)
            bundles[(family, fmt)] = pd_bundle
            index = pd_bundle["index"]
            values = pd_bundle["values"]
            fit_pos = np.flatnonzero(pd_bundle["fit"])
            valid_pos = np.flatnonzero(pd_bundle["valid"])
            fit_labels = index.iloc[fit_pos]["lang"].astype(str).to_numpy()
            valid_labels = index.iloc[valid_pos]["lang"].astype(str).to_numpy()
            for layer in sorted(map(int, gate_layers[(family, fmt)])):
                center, directions, means = fit_layer_directions(
                    np.asarray(values[fit_pos, layer, :], dtype=np.float32),
                    fit_labels,
                    class_order=LANGUAGES,
                )
                valid_acts = np.asarray(values[valid_pos, layer, :], dtype=np.float32)
                native = native_validation_cosines(valid_acts, valid_labels, center, directions)
                # The random stream and 1,000 directions match the primary A6 implementation.
                from vilens.config import study_models
                la_subset = recomputed.loc[
                    recomputed["model"].astype(str).eq(model)
                    & recomputed["format"].astype(str).eq(fmt)
                    & recomputed["metric"].astype(str).eq("LA")
                    & pd.to_numeric(recomputed["layer"]).eq(layer)
                ]
                test_by_lang = {
                    language: float(group["value"].mean())
                    for language, group in la_subset.groupby("target_lang", sort=True)
                }
                random_rows = recomputed.loc[
                    recomputed["model"].astype(str).eq(model)
                    & recomputed["format"].astype(str).eq(fmt)
                    & recomputed["metric"].astype(str).eq("c_random")
                    & pd.to_numeric(recomputed["layer"]).eq(layer)
                ]
                if len(random_rows) != 1:
                    raise AssertionError(f"Expected one primary c_random for {family}/{fmt}/{layer}")
                c_random = float(random_rows["value"].iloc[0])
                vi_pos = np.flatnonzero(pd_bundle["valid"] & index["lang"].astype(str).eq("vi").to_numpy())
                vi_acts = np.asarray(values[vi_pos, layer, :], dtype=np.float32)
                baseline = normalized_alignment(
                    vi_acts,
                    center,
                    directions,
                    native_cosines=native,
                    c_random=c_random,
                )
                baseline_means = {language: float(np.mean(curve)) for language, curve in baseline.items()}
                corrected = {language: test_by_lang[language] - baseline_means[language] for language in LA_LANGUAGES}
                observed_d = test_by_lang["en"] - (test_by_lang["fr"] + test_by_lang["id"]) / 2.0
                baseline_d = baseline_means["en"] - (baseline_means["fr"] + baseline_means["id"]) / 2.0
                corrected_d = observed_d - baseline_d
                matrix = direction_geometry(directions)
                class_order = tuple(directions)
                for i, lang_i in enumerate(class_order):
                    for j, lang_j in enumerate(class_order):
                        geometry_rows.append({
                            "family": family, "model": model, "format": fmt, "layer": layer,
                            "lang_i": lang_i, "lang_j": lang_j, "cosine": float(matrix[i, j]),
                            "cos_vi_en": float(matrix[class_order.index("vi"), class_order.index("en")]),
                            "equal_angle_reference": -0.25,
                        })
                for language in LA_LANGUAGES:
                    curve_rows.append({
                        "family": family, "model": model, "format": fmt, "layer": layer,
                        "target_lang": language, "LA_test": test_by_lang[language],
                        "LA_vibase": baseline_means[language], "LA_corrected": corrected[language],
                    })
                curve_rows.append({
                    "family": family, "model": model, "format": fmt, "layer": layer,
                    "target_lang": "D_en", "LA_test": observed_d,
                    "LA_vibase": baseline_d, "LA_corrected": corrected_d,
                })
    geometry = pd.DataFrame.from_records(geometry_rows)
    curves = pd.DataFrame.from_records(curve_rows)
    return geometry, curves, bundles


def _a3_direction_bootstrap(
    cfg: Mapping[str, Any],
    bundles: Mapping[tuple[str, str], Mapping[str, Any]],
    gate_layers: Mapping[tuple[str, str], Sequence[int]],
    family_by_model: Mapping[str, str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run 200 nested fit-prompt/test-concept draws using the registered LA helpers."""
    results: dict[tuple[str, str], dict[str, Any]] = {}
    b_draws = 200
    for model, family in family_by_model.items():
        for fmt in FORMATS:
            bundle = bundles[(family, fmt)]
            index = bundle["index"]
            values = bundle["values"]
            fit_positions = np.flatnonzero(bundle["fit"])
            valid_positions = np.flatnonzero(bundle["valid"])
            fit_labels_all = index.iloc[fit_positions]["lang"].astype(str).to_numpy()
            valid_labels = index.iloc[valid_positions]["lang"].astype(str).to_numpy()
            valid_vi_positions = np.flatnonzero(bundle["valid"] & index["lang"].astype(str).eq("vi").to_numpy())
            # Query residuals are rebuilt from the exact P-L unit plan used by primary LA.
            from scripts.analyze_core import _primary_prompt_records, _planned_primary_units, _read_jsonl_rows
            from scripts.analyze_core import _primary_scope_ids
            main_ids, _ = _primary_scope_ids(REPO, dict(cfg))
            prompt_records = [
                r for r in _primary_prompt_records(dict(cfg), REPO)
                if str(r.get("format")) == fmt and str(r.get("concept_id")) in main_ids
            ]
            query_refs: list[tuple[str, np.ndarray, int]] = []
            for unit_fmt, parquet in _planned_primary_units(
                prompt_records, family, REPO / str(cfg["pl"]["results_dir"]), cfg
            ):
                if unit_fmt != fmt:
                    continue
                idx = _read_jsonl_rows(parquet.with_suffix(".resid_index.jsonl"))
                arr = np.load(parquet.with_suffix(".resid.npy"), mmap_mode="r", allow_pickle=False)
                for row in idx:
                    extension = row.get("m1_extension", False) is True or str(row.get("m1_extension", "false")).lower() == "true"
                    if str(row.get("format")) == fmt and str(row.get("concept_id")) in main_ids and str(row.get("split")) == "test" and not extension:
                        query_refs.append((str(row["concept_id"]), arr, int(row["array_row"])))
            query_refs.sort(key=lambda row: row[0])
            query_ids = [item[0] for item in query_refs]
            if len(query_ids) != len(set(query_ids)):
                raise AssertionError(f"Duplicate primary query ids {family}/{fmt}")
            p_d_fits = {
                language: fit_positions[fit_labels_all == language]
                for language in LANGUAGES
            }
            rng = stream(int(cfg["seed"]), f"posthoc_A3|{_rng_model(model)}|{fmt}")
            random_units_by_layer = {}
            for layer in gate_layers[(family, fmt)]:
                key = str(cfg["analysis"]["la_random_key_template"]).format(family=family, format=fmt, layer=int(layer))
                random_units_by_layer[int(layer)] = random_unit_directions(
                    int(values.shape[2]), rng=stream(int(cfg["seed"]), _rng_key(key)), n_directions=1_000
                )
            # c_random remains the primary full-test estimate for each layer.
            c_random_by_layer: dict[int, float] = {}
            for layer in gate_layers[(family, fmt)]:
                query_acts = np.stack([np.asarray(arr[row, layer, :], dtype=np.float32) for _, arr, row in query_refs])
                fit_acts = np.asarray(values[fit_positions, layer, :], dtype=np.float32)
                center, dirs, _means = fit_layer_directions(fit_acts, fit_labels_all, class_order=LANGUAGES)
                c_random_by_layer[int(layer)] = float(np.mean(random_cosine_values(query_acts - center, random_units_by_layer[int(layer)])))
            observed_draws = np.full(b_draws, np.nan, dtype=np.float64)
            corrected_draws = np.full(b_draws, np.nan, dtype=np.float64)
            for draw in range(b_draws):
                sampled_fit_positions: list[int] = []
                sampled_fit_labels: list[str] = []
                for language in LANGUAGES:
                    pool = p_d_fits[language]
                    chosen = rng.choice(pool, size=len(pool), replace=True)
                    sampled_fit_positions.extend(map(int, chosen))
                    sampled_fit_labels.extend([language] * len(chosen))
                concept_sample = rng.integers(0, len(query_refs), size=len(query_refs), endpoint=False)
                test_by_layer: list[float] = []
                corrected_by_layer: list[float] = []
                for layer in gate_layers[(family, fmt)]:
                    fit_acts = np.asarray(values[sampled_fit_positions, int(layer), :], dtype=np.float32)
                    center, directions, _means = fit_layer_directions(
                        fit_acts, sampled_fit_labels, class_order=LANGUAGES
                    )
                    valid_acts = np.asarray(values[valid_positions, int(layer), :], dtype=np.float32)
                    native = native_validation_cosines(valid_acts, valid_labels, center, directions)
                    random_value = c_random_by_layer[int(layer)]
                    query_acts = np.stack([
                        np.asarray(query_refs[int(i)][1][query_refs[int(i)][2], int(layer), :], dtype=np.float32)
                        for i in concept_sample
                    ])
                    test_curve = normalized_alignment(
                        query_acts, center, directions,
                        native_cosines=native, c_random=random_value,
                    )["en"]
                    baseline_acts = np.asarray(values[valid_vi_positions, int(layer), :], dtype=np.float32)
                    baseline_curve = normalized_alignment(
                        baseline_acts, center, directions,
                        native_cosines=native, c_random=random_value,
                    )["en"]
                    test_by_layer.append(float(np.mean(test_curve)))
                    corrected_by_layer.append(float(np.mean(test_curve) - np.mean(baseline_curve)))
                observed_draws[draw] = float(np.max(test_by_layer))
                corrected_draws[draw] = float(np.max(corrected_by_layer))
            results[(family, fmt)] = {"observed_draws": observed_draws, "corrected_draws": corrected_draws}
    return results


def _run_a(cfg: dict[str, Any], family_by_model: Mapping[str, str], inventory: list[dict[str, Any]]) -> bool:
    """Run A; return false only when A0 blocks its downstream analyses."""
    from scripts.analyze_core import _primary_scope_ids

    output = _reports_root() / "posthoc"
    try:
        recomputed, recomputed_summary = _primary_la_recompute(cfg)
    except Exception:
        LOGGER.exception("A0 primary LA recomputation failed")
        return False
    comparison, _report, _parquet = _stored_la_comparisons(recomputed, family_by_model)
    inventory_frame = pd.DataFrame.from_records(inventory)
    _write_csv(inventory_frame, output / "A_preflight_residuals.csv")
    if comparison.empty or not bool(comparison["match"].fillna(False).all()):
        LOGGER.error("A0 FAILED; A stopped; B continues")
        return False
    LOGGER.info("A0 PASS across %d layer/model/format comparisons", len(comparison))
    gate_layers: dict[tuple[str, str], list[int]] = {}
    for family in family_by_model.values():
        la_path = _analysis_results_root(cfg) / f"family={family}" / "la.parquet"
        frame = pq.read_table(la_path).to_pandas()
        layer_rows = frame.loc[
            frame["metric"].astype(str).eq("layer_pass")
            & pd.to_numeric(frame["value"], errors="coerce").eq(1.0)
            & frame["format"].astype(str).isin(FORMATS)
        ]
        for fmt in FORMATS:
            selected = layer_rows.loc[layer_rows["format"].astype(str).eq(fmt)]
            gate_layers[(family, fmt)] = sorted(set(pd.to_numeric(selected["layer"]).astype(int)))
            if not gate_layers[(family, fmt)]:
                raise AssertionError(f"No Checkpoint-H gate-usable layers for {family}/{fmt}")
    geometry, curves, bundles = _a_geometry_and_vibase(cfg, gate_layers, recomputed, family_by_model)
    _write_csv(geometry, output / "A_geometry.csv")
    _write_csv(curves, output / "A_vibase_curves.csv")
    a3 = _a3_direction_bootstrap(cfg, bundles, gate_layers, family_by_model)
    summary_rows: list[dict[str, Any]] = []
    report_curves = pd.read_csv(_frozen_summary_root() / "E2-E5_la_curves.csv")
    stored_summary = pd.concat([
        pq.read_table(_analysis_results_root(cfg) / f"family={family}" / "la_summary.parquet").to_pandas()
        for family in family_by_model.values()
    ], ignore_index=True)
    threshold_rows = stored_summary.loc[
        stored_summary["metric"].astype(str).eq("max_LA")
        & stored_summary["target_lang"].astype(str).eq("en")
    ]
    for (family, fmt), group in curves.groupby(["family", "format"], sort=True):
        model = str(group["model"].iloc[0])
        observed = group.loc[group["target_lang"].eq("en")].sort_values("layer")
        corrected = observed["LA_corrected"].to_numpy(dtype=np.float64)
        obs_values = observed["LA_test"].to_numpy(dtype=np.float64)
        max_obs_idx = int(np.nanargmax(obs_values))
        max_corr_idx = int(np.nanargmax(corrected))
        primary = threshold_rows.loc[
            threshold_rows["model"].astype(str).eq(model)
            & threshold_rows["format"].astype(str).eq(fmt)
        ]
        if primary.empty:
            raise AssertionError(f"No stored primary max-LA CI for {family}/{fmt}")
        primary_row = primary.iloc[0]
        draw_result = a3[(family, fmt)]
        obs_ci = percentile_ci(draw_result["observed_draws"])
        corr_ci = percentile_ci(draw_result["corrected_draws"])
        if pd.isna(primary_row.get("threshold")):
            raise AssertionError(f"Frozen LA threshold is absent for {family}/{fmt}")
        threshold = float(primary_row["threshold"])
        summary_rows.append({
            "family": family, "model": model, "format": fmt,
            "max_LA_en_test": float(obs_values[max_obs_idx]),
            "max_LA_en_test_layer": int(observed.iloc[max_obs_idx]["layer"]),
            "query_only_ci_low": float(primary_row["ci_low"]),
            "query_only_ci_high": float(primary_row["ci_high"]),
            "A3_refit_ci_low": obs_ci[0], "A3_refit_ci_high": obs_ci[1],
            "A3_refit_valid_draws": obs_ci[2],
            "max_LA_en_corrected": float(corrected[max_corr_idx]),
            "max_LA_en_corrected_layer": int(observed.iloc[max_corr_idx]["layer"]),
            "A3_corrected_ci_low": corr_ci[0], "A3_corrected_ci_high": corr_ci[1],
            "A3_corrected_valid_draws": corr_ci[2],
            "H1_LA_threshold": threshold,
            "observed_clears_threshold_descriptive_not_verdict": bool(obs_values[max_obs_idx] >= threshold),
            "corrected_clears_threshold_descriptive_not_verdict": bool(corrected[max_corr_idx] >= threshold),
            "comparison_label": "descriptive; not a verdict",
        })
    summary = pd.DataFrame.from_records(summary_rows)
    _write_csv(summary, output / "A_summary.csv")
    lines = [f"# {POSTHOC_TITLE} — LA calibration", ""]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.family}/{row.format}: observed max LA_en {row.max_LA_en_test:.6f} "
            f"(layer {row.max_LA_en_test_layer}; query-only CI [{row.query_only_ci_low:.6f}, "
            f"{row.query_only_ci_high:.6f}]; refit CI [{row.A3_refit_ci_low:.6f}, {row.A3_refit_ci_high:.6f}]); "
            f"corrected max {row.max_LA_en_corrected:.6f} (layer {row.max_LA_en_corrected_layer}; "
            f"CI [{row.A3_corrected_ci_low:.6f}, {row.A3_corrected_ci_high:.6f}]); threshold "
            f"{row.H1_LA_threshold:.6f}; observed clear={row.observed_clears_threshold_descriptive_not_verdict}; "
            f"corrected clear={row.corrected_clears_threshold_descriptive_not_verdict} (descriptive; not a verdict)."
        )
    (output / "A_la_calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _read_pl_scores(family: str, fmt: str, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Load one primary model-format's token-level teacher-forced records."""
    from scripts.analyze_core import _primary_prompt_records, _planned_primary_units

    records = _primary_prompt_records(dict(cfg), REPO)
    selected = [r for r in records if str(r.get("format")) == fmt]
    paths = [
        path for unit_fmt, path in _planned_primary_units(
            selected, family, REPO / str(cfg["pl"]["results_dir"]), cfg
        ) if unit_fmt == fmt
    ]
    frames = [pq.read_table(path, columns=LONG_COLUMNS).to_pandas() for path in paths]
    if not frames:
        raise FileNotFoundError(f"No primary P-L token rows for {family}/{fmt}")
    frame = pd.concat(frames, ignore_index=True)
    expected_variant = frame["target_lang"].astype(str).map(PRIMARY_VARIANTS)
    frame = frame.loc[
        frame["condition"].astype(str).eq("diac")
        & pd.to_numeric(frame["fewshot_set"], errors="coerce").eq(1)
        & frame["target_lang"].astype(str).isin(LANGUAGES)
        & frame["target_variant"].astype(str).eq(expected_variant)
    ].copy()
    flags = frame["m1_extension"] if "m1_extension" in frame.columns else None
    if flags is not None:
        frame = frame.loc[~flags.fillna(False).astype(bool)].copy()
    return frame


def _lookup_rule_value(
    rules: pd.DataFrame, model: str, fmt: str, metric: str, language: str, agg: str
) -> tuple[pd.Series, int]:
    """Get an exact frozen summary row and its CSV line number."""
    selection = rules.loc[
        rules["model"].astype(str).eq(model)
        & rules["format"].astype(str).eq(fmt)
        & rules["metric"].astype(str).eq(metric)
        & rules["target_lang"].astype(str).eq(language)
        & rules["item_set"].astype(str).eq("cf729")
        & rules["metric_variant"].astype(str).eq(agg)
    ]
    if len(selection) != 1:
        raise AssertionError(f"Expected one E2-E5 rule row for {model}/{fmt}/{metric}/{language}/{agg}, found {len(selection)}")
    return selection.iloc[0], int(selection.index[0]) + 2


def _b0_gate(
    rise: pd.DataFrame, stored_curve: pd.DataFrame, model: str, fmt: str, rules: pd.DataFrame
) -> list[dict[str, Any]]:
    """Recompute registered s quantities and layer means and compare at 1e-6."""
    selected = rise.loc[
        rise["model"].astype(str).eq(model)
        & rise["format"].astype(str).eq(fmt)
        & rise["target_lang"].astype(str).isin(LANGUAGES)
        & rise["concept_id"].astype(str).isin(_cf729_ids())
    ]
    curves = (
        selected.groupby(["target_lang", "layer"], sort=True, as_index=False)["rise"]
        .mean().rename(columns={"rise": "mean_rise"})
    )
    maxima = maxima_by_language(curves)
    quantities = decision_rule_quantities(maxima)
    rows: list[dict[str, Any]] = []
    stored_means = (
        stored_curve.loc[stored_curve["target_lang"].astype(str).isin(LANGUAGES)]
        .groupby(["target_lang", "layer"], sort=True, as_index=False)["value"]
        .mean().rename(columns={"value": "stored_mean_rise"})
    )
    compare = curves.merge(
        stored_means, on=["target_lang", "layer"], how="outer", validate="one_to_one", indicator=True
    )
    for item in compare.to_dict(orient="records"):
        present = item["_merge"] == "both"
        matched = present and abs(float(item["mean_rise"]) - float(item["stored_mean_rise"])) <= 1e-6
        rows.append({
            "model": model, "format": fmt, "metric": "mean_rise_curve",
            "target_lang": item["target_lang"], "layer": item["layer"],
            "recomputed": item["mean_rise"], "stored": item["stored_mean_rise"],
            "source": "results/analysis/primary/family=<family>/rise.parquet metric=rise_cf729",
            "match": bool(matched),
        })
    for language in LANGUAGES:
        source, line = _lookup_rule_value(rules, model, fmt, "M_L", language, "s")
        rows.append({"model": model, "format": fmt, "metric": "M_L", "target_lang": language,
                     "recomputed": maxima[language], "stored": float(source["value"]),
                     "source_row": line, "match": abs(maxima[language] - float(source["value"])) <= 1e-6})
    for metric in ("h1_q", "h1_ratio", "control_mean", "h2_band_ratio"):
        source, line = _lookup_rule_value(rules, model, fmt, metric, "__H1_H2__", "s")
        value = quantities[metric] if metric in quantities else (maxima["fr"] + maxima["id"]) / 2.0
        value = float("nan") if value is None else float(value)
        stored = float(source["value"]) if pd.notna(source["value"]) else float("nan")
        match = (math.isnan(float(value)) and math.isnan(stored)) or (
            np.isfinite(float(value)) and np.isfinite(stored) and abs(float(value) - stored) <= 1e-6
        )
        rows.append({"model": model, "format": fmt, "metric": metric, "target_lang": "__H1_H2__",
                     "recomputed": value, "stored": stored, "source_row": line, "match": bool(match)})
    return rows


def _cf729_ids() -> set[str]:
    """Read the frozen cognate-free IDs without exposing concept metadata."""
    return {
        str(row["concept_id"])
        for row in _read_jsonl(REPO / "derived/cognate_flags.jsonl")
        if bool(row.get("cognate_free"))
    }


def _bootstrap_mean(values: np.ndarray, *, ids: Sequence[str], cfg: Mapping[str, Any], key: str) -> tuple[float, float, float, int]:
    """Return point and registered concept-bootstrap interval for an item vector."""
    unique = sorted(map(str, ids))
    lookup = {concept_id: position for position, concept_id in enumerate(unique)}
    arr = np.asarray(values, dtype=np.float64)
    index = np.asarray([lookup[str(concept_id)] for concept_id in ids], dtype=np.int64)
    per_id = np.full(len(unique), np.nan, dtype=np.float64)
    for position in range(len(unique)):
        selected = arr[index == position]
        finite = selected[np.isfinite(selected)]
        if finite.size:
            per_id[position] = float(finite.mean())
    valid = np.isfinite(per_id)
    per_id = per_id[valid]
    if per_id.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    draws = concept_indices(
        [unique[i] for i in np.flatnonzero(valid)],
        resamples=int(cfg["analysis"]["bootstrap_resamples"]),
        seed=int(cfg["seed"]), key=key,
    )
    samples = bootstrap_means(per_id, draws)
    low, high, _ = percentile_ci(samples)
    return float(per_id.mean()), low, high, int(per_id.size)


def _b_rule_table(
    rules: pd.DataFrame, la_summary: pd.DataFrame, model: str, fmt: str
) -> pd.DataFrame:
    """Reuse frozen E2-E5 rule estimates and combine with unchanged LA values."""
    from scripts.analyze_core import _first_summary_row, _outcome_for_format

    records: list[dict[str, Any]] = []
    for agg in AGGREGATIONS:
        row: dict[str, Any] = {"model": model, "format": fmt, "aggregation": agg}
        source_lines: list[str] = []
        for language in LANGUAGES:
            source, line = _lookup_rule_value(rules, model, fmt, "M_L", language, agg)
            prefix = f"M_{language}"
            row[f"{prefix}_point"] = float(source["value"])
            row[f"{prefix}_ci_low"] = float(source["ci_low"])
            row[f"{prefix}_ci_high"] = float(source["ci_high"])
            row[f"{prefix}_source_row"] = line
            source_lines.append(str(line))
        for metric in ("h1_q", "h1_ratio", "control_mean", "h2_band_ratio"):
            source, line = _lookup_rule_value(rules, model, fmt, metric, "__H1_H2__", agg)
            row[f"{metric}_point"] = float(source["value"]) if pd.notna(source["value"]) else np.nan
            row[f"{metric}_ci_low"] = float(source["ci_low"]) if pd.notna(source["ci_low"]) else np.nan
            row[f"{metric}_ci_high"] = float(source["ci_high"]) if pd.notna(source["ci_high"]) else np.nan
            row[f"{metric}_source_row"] = line
            source_lines.append(str(line))
        la_en = _first_summary_row(la_summary, model=model, fmt=fmt, metric="max_LA", target_lang="en")
        la_controls = {
            language: _first_summary_row(la_summary, model=model, fmt=fmt, metric="max_LA", target_lang=language)
            for language in ("en", "zh", "fr", "id")
        }
        if la_en is None or any(value is None for value in la_controls.values()):
            raise AssertionError(f"Missing frozen LA summaries for {model}/{fmt}")
        la_h1 = bool(float(la_en["value"]) >= float(la_en["threshold"]))
        la_h2 = all(
            float(value["value"]) < float(value.get("threshold", 0.20))
            for value in la_controls.values()
        )
        maxima = {language: row[f"M_{language}_point"] for language in LANGUAGES}
        # Reuse the frozen rise helper's threshold logic: H1 uses Q_H1 >= 0;
        # H2 requires all five maxima > 0 and the 1.5 positive band.
        lens_h1, lens_h2 = lens_rule_flags(maxima)
        combined = _outcome_for_format(rules, la_summary, model=model, fmt=fmt, metric_variant=agg)
        frozen = _outcome_for_format(rules, la_summary, model=model, fmt=fmt, metric_variant="s")
        row.update({
            "lens_H1_pass": lens_h1,
            "lens_H2_pass": lens_h2,
            "LA_H1_pass": la_h1,
            "LA_H2_pass": la_h2,
            "combined_outcome_posthoc": combined,
            "frozen_primary_outcome": frozen,
            "source_rows": ";".join(source_lines),
        })
        records.append(row)
    return pd.DataFrame.from_records(records)


def _token_category(count: int) -> str:
    """Map content-token count to the frozen regression category."""
    return str(count) if count in (1, 2, 3) else "4+"


def _middle_item_outcomes(
    deltas: pd.DataFrame,
    scores: pd.DataFrame,
    cfg: Mapping[str, Any],
    model: str,
    fmt: str,
    agg: str,
) -> tuple[pd.DataFrame, int]:
    """Apply frozen score, distractor, and rise functions to the requested aggregation."""
    delta_column = f"delta_{agg}"
    renamed = deltas.rename(columns={delta_column: "delta_value"})
    per_item = concept_rise_curves(
        renamed,
        early_depth_max=float(cfg["e1"]["early_depth_max"]),
        value_column="delta_value",
    )
    low, high = map(float, cfg["analysis"]["window"])
    per_item["depth"] = pd.to_numeric(per_item["layer"]) / pd.to_numeric(per_item["n_layers"])
    selected = per_item.loc[
        per_item["depth"].between(low, high, inclusive="both")
        & per_item["target_lang"].astype(str).isin(LANGUAGES)
        & per_item["concept_id"].astype(str).isin(_cf729_ids())
    ].copy()
    y = selected.groupby(
        ["concept_id", "target_lang"], sort=True, as_index=False
    )["rise"].mean().rename(columns={"rise": "y"})
    counts = scores.loc[
        scores["role"].astype(str).eq("correct")
        & scores["target_lang"].astype(str).isin(LANGUAGES)
        & scores["concept_id"].astype(str).isin(_cf729_ids())
    ][["concept_id", "target_lang", "n_content"]].drop_duplicates(
        ["concept_id", "target_lang"], keep="first"
    )
    output = y.merge(counts, on=["concept_id", "target_lang"], how="left", validate="one_to_one")
    concepts = _read_jsonl(REPO / "data/external/viLens-concepts/concepts.jsonl")
    zipf = {str(row["concept_id"]): row.get("zipf_en") for row in concepts}
    output["zipf_en"] = output["concept_id"].astype(str).map(zipf)
    output["ntok_cat"] = output["n_content"].map(lambda value: _token_category(int(value)) if pd.notna(value) else None)
    output["model"] = model
    output["format"] = fmt
    valid_splus = int(output["n_content"].ge(2).sum()) if agg == "s_plus" else 0
    return output, valid_splus


def _b_regressions(items: pd.DataFrame, cfg: Mapping[str, Any], model: str, fmt: str, agg: str) -> pd.DataFrame:
    """Fit registered per-language and pooled OLS models with concept-cluster CIs."""
    records: list[dict[str, Any]] = []
    boot_n = int(cfg["analysis"]["bootstrap_resamples"])
    seed = int(cfg["seed"])
    stream_key = f"posthoc_B2|{_rng_model(model)}|{fmt}|{agg}"
    complete = items.loc[
        items["zipf_en"].notna() & items["y"].notna() & items["n_content"].notna()
    ].copy()

    def category_counts(frame: pd.DataFrame) -> dict[str, int]:
        counts = frame["ntok_cat"].astype(str).value_counts()
        return {f"category_n_{level}": int(counts.get(level, 0)) for level in ("1", "2", "3", "4+")}

    for language in (*LA_LANGUAGES, "vi"):
        group = complete.loc[complete["target_lang"].astype(str).eq(language)]
        if group.empty:
            continue
        x, names = category_design(group["ntok_cat"].astype(str), group["zipf_en"].to_numpy(dtype=float))
        category_levels = sorted(group["ntok_cat"].astype(str).unique())
        reference_category = "1" if "1" in category_levels else category_levels[0]
        cat_counts = category_counts(group)
        point, draws = cluster_bootstrap_ols(
            x, group["y"].to_numpy(dtype=float), group["concept_id"].astype(str),
            resamples=boot_n, seed=seed, key=stream_key,
        )
        for position, name in enumerate(names):
            low, high, valid = percentile_ci(draws[:, position])
            records.append({
                "model": model, "format": fmt, "aggregation": agg,
                "model_type": "per_language", "language": language,
                "term": name, "estimate": float(point[position]), "ci_low": low,
                "ci_high": high, "valid_draws": valid, "n": len(group),
                "reference_category": reference_category, **cat_counts,
            })
    pooled = complete.loc[complete["target_lang"].astype(str).isin(("en", "fr", "id", "zh"))].copy()
    pooled_categories = sorted(pooled["ntok_cat"].astype(str).unique())
    pooled_reference = "1" if "1" in pooled_categories else pooled_categories[0]
    pooled_cat_counts = category_counts(pooled)
    model_coefs: dict[str, dict[str, float]] = {}
    model_draws: dict[str, dict[str, np.ndarray]] = {}
    for label, cats in (("pooled_1", None), ("pooled_2", pooled["ntok_cat"].astype(str).to_numpy())):
        x, names = pooled_language_design(
            pooled["target_lang"].astype(str), cats, pooled["zipf_en"].to_numpy(dtype=float)
        )
        point, draws = cluster_bootstrap_ols(
            x, pooled["y"].to_numpy(dtype=float), pooled["concept_id"].astype(str),
            resamples=boot_n, seed=seed, key=stream_key,
        )
        by_name = dict(zip(names, point, strict=True))
        model_coefs[label] = by_name
        model_draws[label] = {name: draws[:, position] for position, name in enumerate(names)}
        for position, name in enumerate(names):
            if not name.startswith("lang["):
                continue
            low, high, valid = percentile_ci(draws[:, position])
            records.append({
                "model": model, "format": fmt, "aggregation": agg,
                "model_type": label, "language": "pooled", "term": name,
                "estimate": float(point[position]), "ci_low": low, "ci_high": high,
                "valid_draws": valid, "n": len(pooled),
                "reference_category": "none" if label == "pooled_1" else pooled_reference,
                **pooled_cat_counts,
            })
    for language in ("fr", "id", "zh"):
        term = f"lang[{language}]"
        first = model_coefs.get("pooled_1", {}).get(term, float("nan"))
        second = model_coefs.get("pooled_2", {}).get(term, float("nan"))
        change_draws = model_draws["pooled_2"][term] - model_draws["pooled_1"][term]
        low, high, valid = percentile_ci(change_draws)
        records.append({
            "model": model, "format": fmt, "aggregation": agg,
            "model_type": "pooled_change", "language": language,
            "term": term, "estimate": second - first,
            "ci_low": low, "ci_high": high, "valid_draws": valid,
            "n": len(pooled), "model1_coefficient": first,
            "model2_coefficient": second,
            "reference_category": pooled_reference, **pooled_cat_counts,
        })
    return pd.DataFrame.from_records(records)


def _b_matched(items: pd.DataFrame, cfg: Mapping[str, Any], model: str, fmt: str, agg: str) -> pd.DataFrame:
    """Compute token-count-matched Q by k stratum and pooled concept bootstrap."""
    records: list[dict[str, Any]] = []
    boot_n = int(cfg["analysis"]["bootstrap_resamples"])
    seed = int(cfg["seed"])
    ids_set = _cf729_ids()
    for language in ("fr", "id", "zh"):
        en = items.loc[items["target_lang"].astype(str).eq("en"), ["concept_id", "y", "n_content"]].rename(
            columns={"y": "y_en", "n_content": "ntok_en"}
        )
        other = items.loc[items["target_lang"].astype(str).eq(language), ["concept_id", "y", "n_content"]].rename(
            columns={"y": "y_other", "n_content": "ntok_other"}
        )
        paired = en.merge(other, on="concept_id", how="inner", validate="one_to_one")
        paired = paired.loc[
            paired["concept_id"].astype(str).isin(ids_set)
            & paired["ntok_en"].eq(paired["ntok_other"])
            & paired["y_en"].notna() & paired["y_other"].notna()
        ].copy()
        paired["difference"] = paired["y_en"] - paired["y_other"]
        paired = paired.sort_values("concept_id", kind="stable").reset_index(drop=True)
        paired["stratum"] = paired["ntok_en"].map(lambda value: str(int(value)) if int(value) in (1, 2) else "3+")
        for stratum in ("1", "2", "3+"):
            subset = paired.loc[paired["stratum"].eq(stratum)].sort_values("concept_id", kind="stable")
            n = len(subset)
            estimate = float(subset["difference"].mean()) if n else np.nan
            if n >= 30:
                indices = concept_indices(
                    subset["concept_id"].astype(str).tolist(), resamples=boot_n, seed=seed,
                    key=f"posthoc_B3|{_rng_model(model)}|{fmt}|{agg}|{language}|{stratum}",
                )
                samples = bootstrap_means(subset["difference"].to_numpy(dtype=float), indices)
                low, high, valid = percentile_ci(samples)
            else:
                low = high = np.nan
                valid = 0
            records.append({
                "model": model, "format": fmt, "aggregation": agg,
                "comparison": f"en-{language}", "stratum": stratum,
                "n": n, "Q": estimate, "ci_low": low, "ci_high": high,
                "valid_draws": valid, "inference_skipped_n_lt_30": n < 30,
            })
        if len(paired):
            indices = concept_indices(
                paired["concept_id"].astype(str).tolist(), resamples=boot_n, seed=seed,
                key=f"posthoc_B3|{_rng_model(model)}|{fmt}|{agg}|{language}|pooled",
            )
            samples = bootstrap_means(paired["difference"].to_numpy(dtype=float), indices)
            low, high, valid = percentile_ci(samples)
            q = float(paired["difference"].mean())
        else:
            q = low = high = np.nan
            valid = 0
        records.append({
            "model": model, "format": fmt, "aggregation": agg,
            "comparison": f"en-{language}", "stratum": "n-weighted pooled",
            "n": len(paired), "Q": q, "ci_low": low, "ci_high": high,
            "valid_draws": valid, "inference_skipped_n_lt_30": len(paired) < 30,
        })
    return pd.DataFrame.from_records(records)


def _run_b(cfg: dict[str, Any], family_by_model: Mapping[str, str]) -> bool:
    """Run B gates, frozen rule reuse, regressions, and matched-count comparisons."""
    output = _reports_root() / "posthoc"
    rules = pd.read_csv(_frozen_summary_root() / "E2-E5_rules.csv")
    b0_rows: list[dict[str, Any]] = []
    b_rules_parts: list[pd.DataFrame] = []
    b_regression_parts: list[pd.DataFrame] = []
    b_matched_parts: list[pd.DataFrame] = []
    # Complete and enforce B0 before computing any post-hoc B1/B2/B3 results.
    for model, family in family_by_model.items():
        for fmt in FORMATS:
            token_rows = _read_pl_scores(family, fmt, cfg)
            scores = content_token_scores(token_rows)
            deltas = matched_distractor_deltas(scores)
            rise_s = concept_rise_curves(
                deltas.rename(columns={"delta": "delta_s_value"}),
                early_depth_max=float(cfg["e1"]["early_depth_max"]),
                value_column="delta_s_value",
            )
            primary_rise_path = _analysis_results_root(cfg) / f"family={family}" / "rise.parquet"
            stored_curve = pq.read_table(
                primary_rise_path,
                columns=["model", "format", "condition", "fewshot_set", "target_lang", "layer", "metric", "value"],
                filters=[
                    ("model", "=", model), ("format", "=", fmt), ("condition", "=", "diac"),
                    ("fewshot_set", "=", 1), ("metric", "=", "rise_cf729"),
                ],
            ).to_pandas()
            b0_rows.extend(_b0_gate(rise_s, stored_curve, model, fmt, rules))
    gate = pd.DataFrame.from_records(b0_rows)
    _write_csv(gate, output / "B0_gate.csv")
    if gate.empty or not bool(gate["match"].all()):
        LOGGER.error("B0 FAILED; B stopped")
        return False
    LOGGER.info("B0 PASS across %d comparisons", len(gate))

    for model, family in family_by_model.items():
        for fmt in FORMATS:
            token_rows = _read_pl_scores(family, fmt, cfg)
            scores = content_token_scores(token_rows)
            deltas = matched_distractor_deltas(scores)
            # All rule-table metrics/CIs already exist in the frozen E2-E5 table.
            la_summary = pq.read_table(
                _analysis_results_root(cfg) / f"family={family}" / "la_summary.parquet"
            ).to_pandas()
            b_rules_parts.append(_b_rule_table(rules, la_summary, model, fmt))
            for agg in AGGREGATIONS:
                items, splus_n = _middle_item_outcomes(deltas, scores, cfg, model, fmt, agg)
                regression = _b_regressions(items, cfg, model, fmt, agg)
                if agg == "s_plus":
                    regression["s_plus_n"] = splus_n
                b_regression_parts.append(regression)
                b_matched_parts.append(_b_matched(items, cfg, model, fmt, agg))
    rule_table = pd.concat(b_rules_parts, ignore_index=True)
    regression = pd.concat(b_regression_parts, ignore_index=True)
    matched = pd.concat(b_matched_parts, ignore_index=True)
    _write_csv(rule_table, output / "B_rules.csv")
    _write_csv(regression, output / "B_regression.csv")
    _write_csv(matched, output / "B_matched.csv")
    lines = [f"# {POSTHOC_TITLE} — token-count analysis", "", "All B0 comparisons matched within 1e-6.", ""]
    for row in rule_table.itertuples(index=False):
        lines.append(
            f"- {row.model}/{row.format}/{row.aggregation}: combined outcome {row.combined_outcome_posthoc}; "
            f"frozen primary outcome {row.frozen_primary_outcome}."
        )
    for row in regression.loc[regression["model_type"].eq("pooled_change")].itertuples(index=False):
        lines.append(
            f"- {row.model}/{row.format}/{row.aggregation}/lang[{row.language}]: "
            f"token-adjusted coefficient change {row.estimate:.6f} "
            f"[95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
        )
    for row in matched.loc[matched["stratum"].eq("n-weighted pooled")].itertuples(index=False):
        lines.append(
            f"- {row.model}/{row.format}/{row.aggregation}/{row.comparison}: "
            f"Q={row.Q:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
        )
    (output / "B_token_count.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _main(argv: Sequence[str] | None = None) -> int:
    """Run CPU preflight and analyses A and B."""
    parser = argparse.ArgumentParser(description=POSTHOC_TITLE)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--only-b", action="store_true", help="run B after A has already completed")
    parser.add_argument("--model", help="one original family or registered scale model label")
    parser.add_argument("--tier", choices=("large", "small"), help="run the registered tier serially")
    parser.add_argument("--equiv", action="store_true", help="write an original-family equivalence run under the isolated _equiv root")
    args = parser.parse_args(argv)
    if args.tier is not None:
        if args.model is not None or args.equiv:
            parser.error("--tier cannot be combined with --model or --equiv")
        cfg = load_config(args.config)
        base = list(argv) if argv is not None else sys.argv[1:]
        tier_position = base.index("--tier")
        del base[tier_position:tier_position + 2]
        for label in tier_labels(cfg, args.tier):
            result = _main([*base, "--model", label])
            if result != 0:
                return result
        return 0
    cfg = load_config(args.config)
    global LOGGER
    LOGGER = _logger()
    global _ACTIVE_SCOPE
    try:
        scopes = apply_analysis_selection(cfg, args.model, repo=REPO, equiv=args.equiv)
    except ValueError as exc:
        parser.error(str(exc))
    _ACTIVE_SCOPE = scopes[0] if args.model is not None else None
    started = time.monotonic()
    ok, preflight = _preflight(cfg, gpu=False)
    LOGGER.info("POSTHOC-ABC preflight: %s", json.dumps(preflight, ensure_ascii=False))
    if not ok:
        LOGGER.error("Job 1 preflight failed")
        return 2
    if args.preflight_only:
        LOGGER.info("Job 1 preflight-only complete; no analyses computed")
        return 0
    if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale:
        model_specs = {args.model: cfg["scale"]["models"][args.model]}
    else:
        model_specs = study_models(cfg)
    family_by_model = {
        str(spec["hf_id"]): str(family)
        for family, spec in model_specs.items()
        if family in cfg["pd"]["families"]
    }
    if args.only_b:
        a_ok = True
        a_label = "SKIPPED (prior A0 PASS)"
    else:
        try:
            a_ok = _run_a(cfg, family_by_model, [row for row in preflight if "residual_shape" in row])
        except Exception:
            LOGGER.exception("A failed unexpectedly")
            a_ok = False
        a_label = "PASS" if a_ok else "FAILED/STOPPED"
    try:
        b_ok = _run_b(cfg, family_by_model)
    except Exception:
        LOGGER.exception("B failed unexpectedly")
        b_ok = False
    LOGGER.info("Job 1 summary: A0=%s B0=%s runtime_seconds=%.3f", a_label, "PASS" if b_ok else "FAILED/STOPPED", time.monotonic() - started)
    return 0 if b_ok else 3


if __name__ == "__main__":
    raise SystemExit(_main())
