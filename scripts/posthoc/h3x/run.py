"""Run stored-output H3X diagnostics without model forwards."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import patsy
import pyarrow.parquet as pq

from scripts.posthoc.h3x.diagnostics import (
    FROZEN_E6_DZH,
    baseline_la_test_gate,
    corrected_dzh_by_construction,
    dzh_reproduction_gate,
)
from vilens.analysis import e6
from vilens.config import load_config, study_models
from vilens.provenance import build as build_provenance, capture_run_git


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a deterministic long CSV to a task-owned H3X output path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _analysis_results_root(cfg: Mapping[str, Any], repo: Path) -> Path:
    """Resolve the configured family-scoped analysis table root."""
    return repo / str(cfg["e7"]["analysis_results_dir"])


def _dzh_frames(
    cfg: Mapping[str, Any], repo: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, pd.DataFrame]]:
    """Recompute frozen pooled D_zh gates and raw format-specific H3X D_zh rows."""
    from scripts import analyze_e6

    models = study_models(dict(cfg))
    reproduction: list[dict[str, Any]] = []
    dzh_rows: list[dict[str, Any]] = []
    computed: dict[str, dict[str, float]] = {}
    la_by_model: dict[str, pd.DataFrame] = {}
    for model in ("gemma", "qwen", "llama"):
        la = analyze_e6._load_passing_la_zh(cfg, repo, model)
        la_by_model[model] = la
        ids = analyze_e6._strata_ids(la.drop_duplicates("concept_id"))
        key = str(cfg["e6"]["dzh_key_template"]).format(model=model)
        draws = e6.stratified_draws(
            ids,
            resamples=int(cfg["e6"]["bootstrap_resamples"]),
            seed=int(cfg["seed"]),
            key=key,
        )
        table, _arrays = e6.dzh_from_frame(
            la,
            n_layers=analyze_e6._family_n_layers(cfg, model),
            window=cfg["e6"]["window"],
            draws=draws,
            chunk_size=int(cfg["e6"]["bootstrap_chunk"]),
        )
        pooled = table.loc[table["format"].astype(str).eq("pooled")].iloc[0]
        computed[model] = {
            "estimate": float(pooled["estimate"]),
            "ci_low": float(pooled["ci_low"]),
            "ci_high": float(pooled["ci_high"]),
        }
    _passed, reproduction = dzh_reproduction_gate(computed, FROZEN_E6_DZH)
    if not _passed:
        return reproduction, dzh_rows, {}
    for model in ("gemma", "qwen", "llama"):
        la = la_by_model[model]
        ids = analyze_e6._strata_ids(la.drop_duplicates("concept_id"))
        for fmt in ("repetition", "translation"):
            key = f"bootstrap|h3x|{model}|{fmt}|all"
            draws = e6.stratified_draws(
                ids,
                resamples=int(cfg["e6"]["bootstrap_resamples"]),
                seed=int(cfg["seed"]),
                key=key,
            )
            table, _arrays = e6.dzh_from_frame(
                la,
                n_layers=analyze_e6._family_n_layers(cfg, model),
                window=cfg["e6"]["window"],
                draws=draws,
                chunk_size=int(cfg["e6"]["bootstrap_chunk"]),
            )
            row = table.loc[table["format"].astype(str).eq(fmt)].iloc[0]
            dzh_rows.append({
                "model": model,
                "model_id": str(models[model]["hf_id"]),
                "format": fmt,
                "subset": "all",
                "correction": "raw",
                "estimate": float(row["estimate"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "n_sino": int(row["n_sino"]),
                "n_nonsino": int(row["n_nonsino"]),
                "layers": str(row["layers"]),
                "bootstrap_key": key,
                "label": "POST-HOC",
                "status": "COMPUTED",
            })
    return reproduction, dzh_rows, la_by_model


def run_h2(config_path: str = "configs/experiments.yaml", *, repo: Path = REPO) -> int:
    """Run H2(a), persisting raw summaries before the isolated correction check."""
    _require_ops70_equivalence(repo)
    output_root = repo / "results/posthoc/H3X"
    if output_root.exists():
        raise FileExistsError(f"H3X result path already exists; refusing to overwrite: {output_root}")
    cfg = load_config(repo / config_path)
    reproduction, raw_rows, la_by_model = _dzh_frames(cfg, repo)
    if any(str(row["status"]) != "PASS" for row in reproduction):
        print("H3X H2 gate FAILED; later H2 contrasts stopped", flush=True)
        return 2
    _write_csv(output_root / "dzh_raw.csv", raw_rows)
    _write_csv(output_root / "dzh_reproduction_gate.csv", reproduction)

    baseline_reference = pd.read_csv(repo / "reports/posthoc/A_vibase_curves.csv")
    analysis_root = _analysis_results_root(cfg, repo)
    stored_la_by_model = {
        model: pq.read_table(
            analysis_root / f"family={model}" / "la.parquet",
            columns=["format", "layer", "target_lang", "metric", "value", "concept_id"],
        ).to_pandas()
        for model in ("gemma", "qwen", "llama")
    }
    baseline_error = ""
    try:
        baseline_status, baseline_gate = baseline_la_test_gate(stored_la_by_model, baseline_reference)
    except Exception as exc:
        baseline_status = "FAIL"
        baseline_error = f"{type(exc).__name__}: {exc}"
        baseline_gate = [{"status": "FAIL", "error": baseline_error}]
    _write_csv(output_root / "baseline_la_test_gate.csv", baseline_gate)
    corrected_rows: list[dict[str, Any]] = []
    if baseline_status == "PASS":
        corrected_rows = corrected_dzh_by_construction(raw_rows)
        _write_csv(output_root / "dzh_baseline_corrected.csv", corrected_rows)

    run_git = capture_run_git(repo, cfg)
    models = study_models(dict(cfg))
    provenance = build_provenance(
        cfg,
        repo_root=repo,
        unit_key={"stage": "H2a_D_zh", "label": "POST-HOC", "baseline_gate": baseline_status},
        entrypoint=Path(__file__),
        model_id=";".join(str(models[name]["hf_id"]) for name in ("gemma", "qwen", "llama")),
        model_revision=";".join(str(models[name]["revision"]) for name in ("gemma", "qwen", "llama")),
        dtype="analysis_float64",
        batch_size=None,
        expected_row_count=len(raw_rows) + len(corrected_rows),
        run_git=run_git,
        model_loads=[],
    )
    (output_root / "dzh.provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"H3X H2(a) pooled reproduction gate PASS; baseline_LA_test_gate={baseline_status}; "
        f"raw_rows={len(raw_rows)} corrected_rows={len(corrected_rows)}"
        + (f" baseline_error={baseline_error}" if baseline_error else ""),
        flush=True,
    )
    return 0


def _require_ops70_equivalence(repo: Path) -> None:
    """Block every H3X computation until the complete OPS-70 equivalence record passes."""
    import pandas as pd

    path = repo / "reports/scale/_equiv_ops67/equivalence.csv"
    if not path.is_file():
        raise RuntimeError(f"OPS-69 equivalence record is missing: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"table", "status", "expected_verdict", "reproduced_path"}.issubset(frame.columns):
        raise RuntimeError("OPS-69 equivalence record has an incomplete schema")
    accepted = frame["status"].isin({"PASS", "PASS_TOL"})
    not_applicable = frame["status"].eq("NOT_APPLICABLE_GENERATION_TIME")
    expected_na = frame["expected_verdict"].eq("NOT_APPLICABLE_GENERATION_TIME")
    fresh = frame["reproduced_path"].str.contains("_equiv_ops70", regex=False)
    if len(frame) != 131 or int((~expected_na).sum()) != 128 or int(expected_na.sum()) != 3:
        raise RuntimeError("OPS-70 equivalence record does not contain the required 96 + 32 + 3 rows")
    chain = frame["table"].str.startswith("legacy_chain/")
    if int(chain.sum()) != 32:
        raise RuntimeError("OPS-70 equivalence record does not contain all 32 derived chain rows")
    required = ~chain
    if int(required.sum()) != 99 or int((required & ~expected_na).sum()) != 96:
        raise RuntimeError("OPS-70 required inventory is incomplete")
    if not accepted[~expected_na].all() or not not_applicable[expected_na].all() or not fresh[~expected_na].all():
        raise RuntimeError("OPS-70 equivalence record is not a fresh complete all-pass _equiv_ops70 record")


def run_design_preflight(
    config_path: str = "configs/experiments.yaml", *, repo: Path = REPO
) -> list[dict[str, Any]]:
    """Build the two H3 subset design matrices without fitting a model."""
    from scripts import analyze_e6

    cfg = load_config(repo / config_path)
    formula = e6.mixedlm_formula(
        spline_df=int(cfg["e6"]["spline_df"]),
        frequency_covariate="zipf_en",
    )
    rows: list[dict[str, Any]] = []
    for model in ("gemma", "qwen", "llama"):
        frame, _stored, _covars, _tokens, _max_diff = analyze_e6._load_response_inputs(cfg, repo, model)
        # H1 found no Han spelling field in the frozen dataset or derived manifests.
        # With every concept therefore NO_HAN, each registered Sino subset contains only nonsino rows.
        for subset in ("sino-EXACT", "sino-NONE+OVERLAP"):
            selected = frame.loc[frame["stratum"].astype(str).eq("nonsino")].copy()
            y, design = patsy.dmatrices(formula, data=selected, return_type="dataframe")
            values = design.to_numpy(dtype=np.float64)
            rank = int(np.linalg.matrix_rank(values)) if len(values) else 0
            columns = list(map(str, design.columns))
            has_term = any(
                "stratum" in name and "sino" in name and "language" in name and "zh" in name and ":" in name
                for name in columns
            )
            rows.append({
                "model": model,
                "subset": subset,
                "n_sino": 0,
                "n_nonsino": int(selected["concept_id"].astype(str).nunique()),
                "n_rows": int(len(y)),
                "design_columns": int(design.shape[1]),
                "design_rank": rank,
                "stratum_sino_zh_term_present": has_term,
                "status": "NOT_ESTIMABLE_NO_SINO_ROWS" if not has_term else "DESIGN_BUILT",
            })
    output = repo / "reports/posthoc/H3X/design_preflight.csv"
    _write_csv(output, rows)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Run stored-output CPU H3X diagnostics after an explicit preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--design-only", action="store_true", help="build H3 design matrices without fitting")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight_only:
        cfg = load_config(REPO / args.config)
        required = [
            REPO / "reports/E6_dzh.csv",
            REPO / "reports/posthoc/A_vibase_curves.csv",
        ]
        analysis_root = _analysis_results_root(cfg, REPO)
        required.extend(analysis_root / f"family={model}" / "la.parquet" for model in ("gemma", "qwen", "llama"))
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            for path in missing:
                print(f"MISSING {path}", flush=True)
            return 2
        if not os.access(REPO / "results", os.W_OK):
            print("FAIL results output parent is not writable", flush=True)
            return 2
        print(f"H3X preflight PASS; inputs={len(required)}; GPU checks NOT_APPLICABLE", flush=True)
        return 0
    if args.design_only:
        rows = run_design_preflight(args.config)
        print(f"H3X design-only preflight rows={len(rows)}", flush=True)
        return 0
    return run_h2(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
