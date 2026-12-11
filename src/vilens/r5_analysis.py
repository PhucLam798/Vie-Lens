"""R5 reuse of the frozen core statistics and post-hoc B functions."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import io
from .analysis.bootstrap import bootstrap_means, concept_indices, percentile_interval
from .analysis.rise import concept_rise_curves, decision_rule_quantities, maxima_by_language, mean_rise_curves
from .analysis.scores import content_token_scores, matched_distractor_deltas
from .r5_data import R5_TITLE

LANGUAGES = ("vi", "en", "zh", "fr", "id")
AGGREGATIONS = ("s", "s1", "s_plus", "sequence_sum")


def reuse_analysis_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Point R5 analysis at the verified attempt-2 reuse gates and scoring units."""
    selected = deepcopy(dict(cfg))
    r5 = selected["r5"]
    reuse = r5["attempt2"]["reuse"]
    report_dir = str(reuse["reports_dir"])
    r5["gates"]["c0"]["report"] = f"{report_dir}/R5_pack.csv"
    r5["gates"]["t1"]["report"] = f"{report_dir}/R5_T1_kl.csv"
    r5["gates"]["r0"]["report"] = f"{report_dir}/R5_R0_gate.csv"
    r5["scoring"]["output_dir"] = reuse["scoring_output_dir"]
    r5["analysis"]["outputs"]["araw_gate"] = f"{report_dir}/R5_araw_gate.csv"
    return selected


def smoke_analysis_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Restrict an R5 analysis run to its configured smoke subset and output tree."""
    selected = deepcopy(dict(cfg))
    selected["analysis"]["bootstrap_resamples"] = 20
    selected["r5"]["analysis"]["bootstrap_resamples"] = 20
    output_dir = Path(selected["r5"]["analysis"]["smoke_output_dir"])
    for name, relative in selected["r5"]["analysis"]["outputs"].items():
        selected["r5"]["analysis"]["outputs"][name] = str(output_dir / Path(relative).name)
    selected["r5"]["analysis"]["outputs"]["araw_gate"] = str(output_dir / "R5_araw_gate.csv")
    return selected


def _rules_long_schema(rules: pd.DataFrame, *, model_revision: str) -> pd.DataFrame:
    """Adapt frozen-core wide rule summaries to the E2–E5 long table schema."""
    schema = [
        "model", "model_revision", "pass", "format", "condition", "fewshot_set",
        "concept_id", "target_lang", "target_variant", "role", "ref_concept_id",
        "tok_idx", "token_id", "is_content", "layer", "ci_low", "ci_high",
        "n_concepts", "valid_draws", "n_layers", "item_set", "metric_variant",
        "category_value", "metric", "value",
    ]
    records: list[dict[str, Any]] = []
    combined = {
        "h1_q": ("h1_q", "h1_q_ci_low", "h1_q_ci_high"),
        "h1_ratio": ("h1_ratio", "h1_ratio_ci_low", "h1_ratio_ci_high"),
        "control_mean": ("control_mean", "control_mean_ci_low", "control_mean_ci_high"),
        "h2_band_ratio": ("h2_band_ratio", "h2_band_ci_low", "h2_band_ci_high"),
    }
    for row in rules.to_dict(orient="records"):
        base = {
            "model": row["model"], "model_revision": model_revision, "pass": "analysis",
            "format": row["format"], "condition": "diac", "fewshot_set": 1,
            "concept_id": None, "target_variant": None, "role": "path",
            "ref_concept_id": None, "tok_idx": None, "token_id": None,
            "is_content": None, "layer": None, "n_concepts": row.get("n_concepts"),
            "valid_draws": row.get("valid_draws", row.get("bootstrap_resamples")),
            "n_layers": row.get("n_layers"), "item_set": row["item_set"],
            "metric_variant": row["metric_variant"], "category_value": None,
        }
        if row.get("target_lang") == "__H1_H2__":
            for metric, (value_key, low_key, high_key) in combined.items():
                records.append({
                    **base, "target_lang": "__H1_H2__", "metric": metric,
                    "value": row.get(value_key), "ci_low": row.get(low_key),
                    "ci_high": row.get(high_key),
                })
        else:
            records.append({
                **base, "target_lang": row["target_lang"], "metric": "M_L",
                "value": row.get("M_L"), "ci_low": row.get("ci_low"),
                "ci_high": row.get("ci_high"),
            })
    return pd.DataFrame.from_records(records, columns=schema)


def _maxima_from_wide_rules(rules: pd.DataFrame) -> dict[str, float]:
    """Read per-language M_L values from the frozen core's wide summary frame."""
    language_rows = rules.loc[rules["target_lang"].astype(str).isin(LANGUAGES)]
    if language_rows["target_lang"].astype(str).duplicated().any():
        raise ValueError("R5 wide rules contain duplicate language maxima")
    maxima = {
        str(row["target_lang"]): float(row["M_L"])
        for row in language_rows.to_dict(orient="records")
        if pd.notna(row.get("M_L"))
    }
    if set(maxima) != set(LANGUAGES):
        raise ValueError(f"R5 wide rules lack five language maxima: {sorted(maxima)}")
    return maxima


def _araw_gate_rows(
    raw_rules: Mapping[tuple[str, str], pd.DataFrame],
    frozen_rules: pd.DataFrame,
    frozen_la: pd.DataFrame,
    *,
    model: str,
    formats: tuple[str, ...],
    aggregations: tuple[str, ...],
    model_revision: str,
    core: Any,
) -> pd.DataFrame:
    """Compare raw R5 point quantities and primary outcomes with frozen E2–E5."""
    rows: list[dict[str, Any]] = []
    for fmt in formats:
        for aggregation in aggregations:
            long_rules = raw_rules[(fmt, aggregation)]
            frozen_cell = frozen_rules.loc[
                frozen_rules["model"].astype(str).eq(model)
                & frozen_rules["format"].astype(str).eq(fmt)
                & frozen_rules["metric_variant"].astype(str).eq(aggregation)
            ]
            quantities = [("M_L", lang) for lang in LANGUAGES] + [
                (metric, "__H1_H2__") for metric in ("h1_q", "h1_ratio", "control_mean", "h2_band_ratio")
            ]
            for metric, language in quantities:
                actual_row = long_rules.loc[
                    long_rules["metric"].astype(str).eq(metric)
                    & long_rules["target_lang"].astype(str).eq(language)
                ]
                frozen_row = frozen_cell.loc[
                    frozen_cell["metric"].astype(str).eq(metric)
                    & frozen_cell["target_lang"].astype(str).eq(language)
                ]
                available = not frozen_row.empty
                actual = float(actual_row.iloc[0]["value"]) if not actual_row.empty and pd.notna(actual_row.iloc[0]["value"]) else np.nan
                expected = float(frozen_row.iloc[0]["value"]) if available and pd.notna(frozen_row.iloc[0]["value"]) else np.nan
                rows.append({
                    "check": "quantity", "format": fmt, "aggregation": aggregation,
                    "metric": metric, "target_lang": language, "available_in_frozen": available,
                    "actual": actual, "frozen": expected,
                    "difference": actual - expected if np.isfinite(actual) and np.isfinite(expected) else np.nan,
                    "point_pass": (abs(actual - expected) <= 1e-6) if available and np.isfinite(actual) and np.isfinite(expected) else (None if not available else False),
                    "ci_actual_low": actual_row.iloc[0].get("ci_low") if not actual_row.empty else np.nan,
                    "ci_actual_high": actual_row.iloc[0].get("ci_high") if not actual_row.empty else np.nan,
                    "ci_frozen_low": frozen_row.iloc[0].get("ci_low") if available else np.nan,
                    "ci_frozen_high": frozen_row.iloc[0].get("ci_high") if available else np.nan,
                    "ci_note": "bootstrap stream differs; CIs reported separately",
                })
            if aggregation == "s":
                actual_outcome = core._outcome_for_format(
                    long_rules, frozen_la, model=model, fmt=fmt, metric_variant="s"
                )
                frozen_outcome = core._outcome_for_format(
                    frozen_rules, frozen_la, model=model, fmt=fmt, metric_variant="s"
                )
                rows.append({
                    "check": "combined_outcome", "format": fmt, "aggregation": aggregation,
                    "metric": "combined_outcome", "target_lang": "__H1_H2__",
                    "available_in_frozen": True, "actual_outcome": actual_outcome,
                    "frozen_outcome": frozen_outcome,
                    "point_pass": actual_outcome == frozen_outcome,
                    "ci_note": "unchanged primary LA summary",
                })
    return pd.DataFrame(rows)


def _with_title(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the required title to an R5 output table."""
    result = frame.copy()
    result.insert(0, "table_title", R5_TITLE)
    return result


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write one title-bearing R5 summary CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _with_title(frame).to_csv(path, index=False)


def _paired_layer_tensor(frame: pd.DataFrame, fmt: str, aggregation: str) -> tuple[list[str], list[int], np.ndarray]:
    """Build a complete concept × language × block-layer tensor for one cell."""
    selected = frame.loc[
        frame["format"].astype(str).eq(fmt)
        & frame["target_lang"].astype(str).isin(LANGUAGES)
        & pd.to_numeric(frame["layer"], errors="raise").ge(1)
    ].copy()
    layers = sorted(pd.to_numeric(selected["layer"], errors="raise").astype(int).unique().tolist())
    if not layers:
        raise ValueError(f"R5 {fmt}/{aggregation} has no block output layers")
    matrices = []
    concept_sets = []
    for language in LANGUAGES:
        group = selected.loc[selected["target_lang"].astype(str).eq(language)]
        pivot = group.pivot(index="concept_id", columns="layer", values="rise").reindex(columns=layers)
        concept_sets.append(set(pivot.index.astype(str)))
        matrices.append(pivot)
    ids = sorted(set.intersection(*concept_sets))
    if not ids:
        raise ValueError(f"R5 {fmt}/{aggregation} has no concepts complete in all five languages")
    tensor = np.stack([matrix.reindex(index=ids).to_numpy(dtype=np.float64) for matrix in matrices], axis=1)
    complete = np.isfinite(tensor).all(axis=(1, 2))
    tensor = tensor[complete]
    ids = [concept for concept, keep in zip(ids, complete, strict=True) if keep]
    if not ids:
        raise ValueError(f"R5 {fmt}/{aggregation} has no complete finite concepts")
    return ids, layers, tensor


def _paired_rows(
    raw: pd.DataFrame,
    tuned: pd.DataFrame,
    *,
    fmt: str,
    aggregation: str,
    seed: int,
    stream_suffix: str,
    resamples: int,
) -> list[dict[str, Any]]:
    """Calculate paired tuned-minus-raw contrasts on identical concept draws."""
    raw_ids, raw_layers, raw_values = _paired_layer_tensor(raw, fmt, aggregation)
    tuned_ids, tuned_layers, tuned_values = _paired_layer_tensor(tuned, fmt, aggregation)
    ids = sorted(set(raw_ids).intersection(tuned_ids))
    if not ids or raw_layers != tuned_layers:
        raise ValueError("R5 paired raw/tuned concept or layer coverage differs")
    raw_lookup = {concept: index for index, concept in enumerate(raw_ids)}
    tuned_lookup = {concept: index for index, concept in enumerate(tuned_ids)}
    raw_values = raw_values[[raw_lookup[concept] for concept in ids]]
    tuned_values = tuned_values[[tuned_lookup[concept] for concept in ids]]
    draw_key = f"bootstrap|cf729|meta-llama/Llama-3.2-3B|{fmt}{stream_suffix}"
    indices = concept_indices(ids, resamples=resamples, seed=seed, key=draw_key)
    raw_boot = bootstrap_means(raw_values, indices)
    tuned_boot = bootstrap_means(tuned_values, indices)
    raw_mean = raw_values.mean(axis=0)
    tuned_mean = tuned_values.mean(axis=0)
    raw_max = raw_mean.max(axis=1)
    tuned_max = tuned_mean.max(axis=1)
    raw_boot_max = raw_boot.max(axis=2)
    tuned_boot_max = tuned_boot.max(axis=2)
    raw_quant = decision_rule_quantities(dict(zip(LANGUAGES, raw_max, strict=True)))
    tuned_quant = decision_rule_quantities(dict(zip(LANGUAGES, tuned_max, strict=True)))
    raw_q = raw_boot_max[:, 1] - raw_boot_max[:, 3] - raw_boot_max[:, 4]
    tuned_q = tuned_boot_max[:, 1] - tuned_boot_max[:, 3] - tuned_boot_max[:, 4]
    raw_ratio = np.divide(raw_boot_max[:, 1], (raw_boot_max[:, 3] + raw_boot_max[:, 4]) / 2,
                          out=np.full(resamples, np.nan), where=(raw_boot_max[:, 3] + raw_boot_max[:, 4]) > 0)
    tuned_ratio = np.divide(tuned_boot_max[:, 1], (tuned_boot_max[:, 3] + tuned_boot_max[:, 4]) / 2,
                            out=np.full(resamples, np.nan), where=(tuned_boot_max[:, 3] + tuned_boot_max[:, 4]) > 0)
    records: list[dict[str, Any]] = []
    for metric, raw_point, tuned_point, raw_draw, tuned_draw in (
        ("h1_q", raw_quant["h1_q"], tuned_quant["h1_q"], raw_q, tuned_q),
        ("h1_ratio", raw_quant["h1_ratio"], tuned_quant["h1_ratio"], raw_ratio, tuned_ratio),
    ):
        difference = tuned_draw - raw_draw
        low, high = percentile_interval(difference)
        records.append({
            "lens": "paired_tuned_minus_raw", "format": fmt, "aggregation": aggregation,
            "metric": metric, "target_lang": "__H1_H2__",
            "raw": raw_point, "tuned": tuned_point, "difference": tuned_point - raw_point,
            "ci_low": low, "ci_high": high, "n_concepts": len(ids),
            "bootstrap_resamples": resamples, "bootstrap_stream": draw_key,
        })
    for language_index, language in enumerate(LANGUAGES):
        raw_draw = raw_boot_max[:, language_index]
        tuned_draw = tuned_boot_max[:, language_index]
        difference = tuned_draw - raw_draw
        low, high = percentile_interval(difference)
        records.append({
            "lens": "paired_tuned_minus_raw", "format": fmt, "aggregation": aggregation,
            "metric": "M_L", "target_lang": language,
            "raw": float(raw_max[language_index]), "tuned": float(tuned_max[language_index]),
            "difference": float(tuned_max[language_index] - raw_max[language_index]),
            "ci_low": low, "ci_high": high, "n_concepts": len(ids),
            "bootstrap_resamples": resamples, "bootstrap_stream": draw_key,
        })
    return records


def run_analysis_stage(
    cfg: Mapping[str, Any], *, repo_root: str | Path, smoke: bool = False
) -> dict[str, int]:
    """Run R5's frozen-statistic analysis, landmarks, paired contrasts and tuned B models."""
    from scripts import analyze_core as core
    import job_posthoc_ab as posthoc_b

    root = Path(repo_root)
    r5 = cfg["r5"]
    outputs = r5["analysis"]["outputs"]
    c0 = pd.read_csv(root / r5["gates"]["c0"]["report"])
    t1 = pd.read_csv(root / r5["gates"]["t1"]["report"])
    r0 = pd.read_csv(root / r5["gates"]["r0"]["report"])
    if not c0["gate"].astype(str).isin({"PASS", "PASS (reused)"}).all():
        raise RuntimeError("R5 analysis requires all C0 language rows to PASS")
    final_optimizer = str(r0.iloc[0].get("optimizer", ""))
    final_t1 = t1.loc[t1["optimizer"].astype(str).eq(final_optimizer)]
    if final_t1.empty or not final_t1["gate"].astype(str).eq("PASS").all():
        raise RuntimeError("R5 analysis requires T1 PASS for the optimizer used in R0")
    if not r0["gate"].astype(str).isin({"PASS", "PASS_OPS19_TOLERANCE"}).all():
        raise RuntimeError("R5 analysis requires R0 to PASS")

    cognate_ids = set(core._load_cognate_free_ids(root))
    smoke_ids = sorted(cognate_ids)[:20] if smoke else []
    score_paths = sorted((root / r5["scoring"]["output_dir"]).glob("*family=llama*pass=r5*.parquet"))
    if not score_paths:
        raise FileNotFoundError("R5 paired scoring parquet units are missing")
    if smoke:
        long = pd.concat([
            pd.read_parquet(path, filters=[[('concept_id', 'in', smoke_ids)]])
            for path in score_paths
        ], ignore_index=True)
    else:
        long = pd.concat([pd.read_parquet(path) for path in score_paths], ignore_index=True)
    if "lens" not in long or not set(long["lens"].astype(str).unique()).issubset({"raw", "tuned"}):
        raise ValueError("R5 scoring output has an invalid lens column")

    raw_by_lens: dict[str, dict[str, pd.DataFrame]] = {}
    delta_by_lens: dict[str, dict[str, pd.DataFrame]] = {}
    rise_by_lens: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    score_by_lens: dict[str, dict[str, pd.DataFrame]] = {}
    analysis_cfg = dict(cfg["analysis"])
    analysis_cfg["bootstrap_key_template"] = "bootstrap|{item_set}|{model}|{format}|r5"
    item_set = "cf729_first20_smoke" if smoke else str(r5["analysis"]["item_set"])
    model_id = str(r5["model"]["hf_id"])
    for lens_name in ("raw", "tuned"):
        lens_rows = long.loc[long["lens"].astype(str).eq(lens_name)].drop(columns=["lens"]).copy()
        scores = content_token_scores(lens_rows)
        deltas = matched_distractor_deltas(scores)
        deltas = core._readout_rows(deltas)
        correct_scores = core._readout_rows(scores.loc[scores["role"].astype(str).eq("correct")])
        raw_by_lens[lens_name] = {}
        delta_by_lens[lens_name] = {}
        rise_by_lens[lens_name] = {}
        score_by_lens[lens_name] = {}
        for fmt in r5["analysis"]["formats"]:
            fmt_deltas = deltas.loc[
                deltas["format"].astype(str).eq(fmt)
                & deltas["concept_id"].astype(str).isin(cognate_ids)
            ].copy()
            fmt_scores = correct_scores.loc[
                correct_scores["format"].astype(str).eq(fmt)
                & correct_scores["concept_id"].astype(str).isin(cognate_ids)
            ].copy()
            delta_by_lens[lens_name][fmt] = fmt_deltas
            score_by_lens[lens_name][fmt] = fmt_scores
            rise_by_lens[lens_name][fmt] = {}
            for aggregation in AGGREGATIONS:
                rise = concept_rise_curves(
                    fmt_deltas,
                    early_depth_max=float(cfg["e1"]["early_depth_max"]),
                    value_column=f"delta_{aggregation}",
                )
                rise_by_lens[lens_name][fmt][aggregation] = rise

    la_path = root / "results/analysis/primary/family=llama/la_summary.parquet"
    if not la_path.is_file():
        raise FileNotFoundError("Frozen primary Llama LA summary is missing")
    frozen_la = pd.read_parquet(la_path)
    frozen_rules = pd.read_csv(root / "reports/E2-E5_rules.csv")
    all_rules: list[pd.DataFrame] = []
    all_landmarks: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    all_paired: list[dict[str, Any]] = []
    all_reading: list[dict[str, Any]] = []
    all_outcomes: list[dict[str, Any]] = []
    raw_long_rules: dict[tuple[str, str], pd.DataFrame] = {}
    for lens_name in ("raw", "tuned"):
        for fmt in r5["analysis"]["formats"]:
            for aggregation in AGGREGATIONS:
                rise = rise_by_lens[lens_name][fmt][aggregation]
                score_column = aggregation
                rule_rows, landmark_rows, _boot_p = core._bootstrap_core(
                    per_concept_rise=rise,
                    per_concept_scores=score_by_lens[lens_name][fmt],
                    source=f"r5_{lens_name}",
                    item_set=item_set,
                    seed=int(cfg["seed"]),
                    analysis_config=analysis_cfg,
                    score_column=score_column,
                    metric_variant=aggregation,
                    allow_missing=aggregation == "s_plus",
                )
                long_rule_rows = _rules_long_schema(
                    rule_rows, model_revision=str(r5["model"]["revision"])
                )
                long_rule_rows["lens"] = lens_name
                long_rule_rows["aggregation"] = aggregation
                if lens_name == "raw":
                    raw_long_rules[(fmt, aggregation)] = long_rule_rows.copy()
                landmark_rows["lens"] = lens_name
                landmark_rows["aggregation"] = aggregation
                all_rules.append(long_rule_rows)
                all_landmarks.append(landmark_rows)
                means = mean_rise_curves(rise)
                language_ids, layers, tensor = _paired_layer_tensor(rise, fmt, aggregation)
                draw = concept_indices(
                    language_ids,
                    resamples=int(r5["analysis"]["bootstrap_resamples"]),
                    seed=int(cfg["seed"]),
                    key=f"bootstrap|cf729|{model_id}|{fmt}|r5",
                )
                for lang_index, language in enumerate(LANGUAGES):
                    values = tensor[:, lang_index, :]
                    boot = bootstrap_means(values, draw)
                    for layer_index, layer in enumerate(layers):
                        low, high = percentile_interval(boot[:, layer_index])
                        selected = means.loc[
                            means["target_lang"].astype(str).eq(language)
                            & pd.to_numeric(means["layer"], errors="raise").eq(layer)
                        ]
                        all_curves.append(pd.DataFrame([{
                            "lens": lens_name, "format": fmt, "aggregation": aggregation,
                            "target_lang": language, "layer": layer,
                            "mean_rise": float(selected.iloc[0]["mean_rise"]),
                            "ci_low": low, "ci_high": high, "n_concepts": len(language_ids),
                            "bootstrap_resamples": len(draw),
                        }]))
                unchanged_outcome = core._outcome_for_format(
                    frozen_rules, frozen_la, model=model_id, fmt=fmt, metric_variant="s"
                )
                r5_outcome = core._outcome_for_format(
                    long_rule_rows, frozen_la, model=model_id, fmt=fmt, metric_variant=aggregation
                )
                lookup = rule_rows.loc[rule_rows["target_lang"].astype(str).eq("__H1_H2__")]
                h1q = float(lookup.iloc[0]["h1_q"])
                ratio = lookup.iloc[0]["h1_ratio"]
                band = lookup.iloc[0]["h2_band_ratio"]
                maxima = _maxima_from_wide_rules(rule_rows)
                h1_flag, h2_flag = posthoc_b.lens_rule_flags(maxima)
                all_outcomes.append({
                    "lens": lens_name, "format": fmt, "aggregation": aggregation,
                    "h1_q": h1q, "h1_ratio": ratio,
                    "control_mean": lookup.iloc[0]["control_mean"],
                    "h2_band_ratio": band,
                    "lens_H1_flag": h1_flag, "lens_H2_flag": h2_flag,
                    "combined_outcome_with_unchanged_LA": r5_outcome,
                    "frozen_primary_outcome": unchanged_outcome,
                })
            if lens_name == "raw":
                for aggregation in AGGREGATIONS:
                    paired = _paired_rows(
                        rise_by_lens["raw"][fmt][aggregation],
                        rise_by_lens["tuned"][fmt][aggregation],
                        fmt=fmt, aggregation=aggregation, seed=int(cfg["seed"]),
                        stream_suffix="|r5", resamples=int(r5["analysis"]["bootstrap_resamples"]),
                    )
                    all_paired.extend(paired)
                    q_row = next(row for row in paired if row["metric"] == "h1_q")
                    if aggregation in {"s", "s1", "sequence_sum"}:
                        if q_row["ci_high"] < 0:
                            reading = "English dominance shrinks"
                        elif q_row["ci_low"] > 0:
                            reading = "English dominance grows"
                        else:
                            reading = "English dominance persists"
                        all_reading.append({
                            "format": fmt, "aggregation": aggregation,
                            "reading": reading, "h1_q_difference": q_row["difference"],
                            "ci_low": q_row["ci_low"], "ci_high": q_row["ci_high"],
                            "bootstrap_resamples": q_row["bootstrap_resamples"],
                        })

    rules_frame = pd.concat(all_rules, ignore_index=True)
    landmark_frame = pd.concat(all_landmarks, ignore_index=True)
    curves_frame = pd.concat(all_curves, ignore_index=True)
    summary_frame = pd.DataFrame(all_outcomes)
    summary_columns = [
        "lens", "format", "aggregation", "lens_H1_flag", "lens_H2_flag",
        "combined_outcome_with_unchanged_LA", "frozen_primary_outcome",
    ]
    rules_frame = rules_frame.merge(
        summary_frame[summary_columns],
        on=["lens", "format", "aggregation"],
        how="left", validate="many_to_one",
    )
    if smoke:
        araw_gate = pd.DataFrame([{
            "check": "A-R5", "status": "SKIPPED_SMOKE",
            "reason": "A-R5 parity is checked on full cf729 data only",
        }])
    else:
        araw_gate = _araw_gate_rows(
            raw_long_rules, frozen_rules, frozen_la,
            model=model_id, formats=tuple(r5["analysis"]["formats"]),
            aggregations=AGGREGATIONS, model_revision=str(r5["model"]["revision"]), core=core,
        )
        failures = araw_gate.loc[araw_gate["available_in_frozen"].fillna(False) & ~araw_gate["point_pass"].fillna(False)]
        _write_csv(araw_gate, root / outputs["araw_gate"])
        if not failures.empty:
            raise RuntimeError(f"A-R5 raw parity gate failed for {len(failures)} quantities")
        araw_gate["status"] = "PASS"
    _write_csv(araw_gate, root / outputs["araw_gate"])
    _write_csv(rules_frame, root / outputs["rules"])
    _write_csv(landmark_frame, root / outputs["landmarks"])
    _write_csv(curves_frame, root / outputs["curves"])
    paired_frame = pd.DataFrame(all_paired)
    _write_csv(paired_frame, root / outputs["paired"])
    reading_frame = pd.DataFrame(all_reading)
    _write_csv(reading_frame, root / outputs["reading"])

    b_regression: list[pd.DataFrame] = []
    b_matched: list[pd.DataFrame] = []
    for fmt in r5["analysis"]["formats"]:
        tuned_scores = score_by_lens["tuned"][fmt]
        tuned_deltas = delta_by_lens["tuned"][fmt]
        for aggregation in AGGREGATIONS:
            items, _valid_splus = posthoc_b._middle_item_outcomes(
                tuned_deltas, tuned_scores, dict(cfg), model_id, fmt, aggregation
            )
            regression = posthoc_b._b_regressions(items, dict(cfg), model_id, fmt, aggregation)
            matched = posthoc_b._b_matched(items, dict(cfg), model_id, fmt, aggregation)
            regression["lens"] = "tuned"
            matched["lens"] = "tuned"
            b_regression.append(regression)
            b_matched.append(matched)
    regression_frame = pd.concat(b_regression, ignore_index=True)
    matched_frame = pd.concat(b_matched, ignore_index=True)
    _write_csv(regression_frame, root / outputs["token_count_regression"])
    _write_csv(matched_frame, root / outputs["token_count_matched"])

    # The narrative reads the just-written CSVs so it cannot introduce numbers absent from them.
    saved_rules = pd.read_csv(root / outputs["rules"])
    saved_reading = pd.read_csv(root / outputs["reading"])
    lines = [f"# {R5_TITLE}", "", "## Pre-registered reading (aggregation s)", ""]
    for row in saved_reading.loc[saved_reading["aggregation"].eq("s")].to_dict(orient="records"):
        lines.append(
            f"- {row['format']}: {row['reading']}; paired h1_q tuned−raw = "
            f"{row['h1_q_difference']:.8g}, 95% CI [{row['ci_low']:.8g}, {row['ci_high']:.8g}]."
        )
    lines.extend(["", "## Secondary readings (s1 and sequence_sum)", ""])
    for row in saved_reading.loc[saved_reading["aggregation"].isin(["s1", "sequence_sum"])].to_dict(orient="records"):
        lines.append(
            f"- {row['format']} {row['aggregation']}: {row['reading']}; paired h1_q tuned−raw = "
            f"{row['h1_q_difference']:.8g}, 95% CI [{row['ci_low']:.8g}, {row['ci_high']:.8g}]."
        )
    lines.extend(["", "## Output counts", ""])
    output_keys = (
        "rules", "landmarks", "curves", "paired", "reading",
        "token_count_regression", "token_count_matched",
    )
    for key in output_keys:
        output_path = root / outputs[key]
        lines.append(f"- {output_path.name}: {len(pd.read_csv(output_path))} rows.")
    (root / outputs["report"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rules": len(saved_rules), "landmarks": len(landmark_frame), "curves": len(curves_frame), "paired": len(paired_frame)}

