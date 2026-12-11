"""Compute descriptive Wilson intervals for primary E8 per-item classifications."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import hashlib
import logging
import math
import os
import re
import sys
from statistics import NormalDist
from typing import Any

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

from vilens import env_guard

env_guard.guard(offline=True)

import pandas as pd
import pyarrow.parquet as pq

from vilens.config import load_config
from vilens.scale_analysis import (
    AnalysisScope, apply_analysis_selection, current_scope, input_family_key,
    input_unit_paths, scoped_output_root,
)
from vilens.locks import ensure_adjudication_committed


FAMILIES = ("gemma", "qwen", "llama")
_ACTIVE_SCOPE: AnalysisScope | None = None
OUTCOMES = {
    "EN": "en_rate",
    "DAMAGE": "damage_rate",
    "OTHER-LANG": "other_lang_rate",
}
PEAK_EXPECTED = {"gemma": 18, "qwen": 24, "llama": 14}
OUTPUT_COLUMNS = [
    "family", "model_id", "revision", "arm", "setting", "k_scale", "layer",
    "layer_frac", "class", "count", "n", "rate", "ci_low", "ci_high",
    "selected_peak", "rate_in_E8_rates", "abs_diff",
]


def _logger() -> logging.Logger:
    """Configure simultaneous stdout and file logging."""
    logger = logging.getLogger("e8_rate_ci")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(REPO / "logs/e8_rate_ci.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def wilson_interval(k: int, n: int, level: float) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial proportion."""
    if n <= 0 or k < 0 or k > n or not 0 < level < 1:
        raise ValueError("require n > 0, 0 <= k <= n, and 0 < level < 1")
    p = k / n
    z = NormalDist().inv_cdf(0.5 + level / 2)
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, center - half)
    high = 1.0 if k == n else min(1.0, center + half)
    return low, high


def selected_peak_flag(family: str, setting: str, layer: int, peaks: dict[str, int]) -> bool:
    """Mark only the recorded k=1 peak layer for a family."""
    return setting == "k1" and layer == peaks[family]


def rate_gate(max_abs_diff: float, observed_rows: int, expected_rows: int) -> bool:
    """Apply the frozen row-count and point-rate equality gate."""
    return observed_rows == expected_rows and max_abs_diff <= 1e-12


def _sha256(path: Path) -> str:
    """Hash a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _peak_layers(report: Path, labels: list[str]) -> dict[str, int]:
    """Read the already recorded k1 peak from the E8 D2 table; never reselect it."""
    text = report.read_text(encoding="utf-8")
    section = text.split("## D2. Flip peak by setting", 1)[1].split("## ", 1)[0]
    peaks: dict[str, int] = {}
    for line in section.splitlines():
        match = re.match(r"\|\s*([^|]+?)\s*\|\s*k1\s*\|\s*(\d+)\s*\|", line)
        if match:
            label = match.group(1).strip().lower()
            label = {"gemma": "gemma", "qwen": "qwen", "llama": "llama"}.get(label, label)
            if label in labels:
                peaks[label] = int(match.group(2))
    if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale:
        if set(peaks) != set(labels):
            raise ValueError(f"E8 report peak rows do not match selected scale label: {peaks}")
    elif not (_ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.equiv) and peaks != PEAK_EXPECTED:
        raise ValueError(f"E8 report peak rows do not match OPS-27-5: {peaks}")
    return peaks


def _primary_files(results_dir: Path, labels: list[str]) -> list[tuple[str, Path]]:
    """Find only primary translation generation tables, excluding trial outputs."""
    files: list[tuple[str, Path]] = []
    pattern = "family=*__format=translation__kind=generation-*__layer=*__pass=ps__source=primary.parquet"
    for path in sorted(results_dir.glob(pattern)):
        match = re.match(r"family=([^_]+)__", path.name)
        if not match:
            raise ValueError(f"unexpected primary E8 filename: {path.name}")
        if match.group(1) in labels:
            files.append((match.group(1), path))
    return files


def _scale_primary_files(results_dir: Path, cfg: dict[str, Any], label: str) -> list[tuple[str, Path]]:
    pattern = "family={family}__format=translation__kind=generation-*__layer=*__pass=ps__source=primary.parquet"
    family = input_family_key(cfg, label)
    return [(family, path) for path in input_unit_paths(results_dir, cfg, label, pattern)]


def compute_table(config: dict[str, Any], repo: Path = REPO) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate per-item classes and gate them against the frozen E8 rates table."""
    steering = config["steering"]
    method = str(steering["rate_ci"]["method"])
    level = float(steering["rate_ci"]["level"])
    if method != "wilson":
        raise ValueError(f"unsupported interval method: {method}")
    ensure_adjudication_committed(repo)
    labels = (
        [input_family_key(config, _ACTIVE_SCOPE.label)]
        if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale
        else [str(value) for value in config["pd"]["families"]]
        if _ACTIVE_SCOPE is not None
        else list(FAMILIES)
    )
    results_dir = Path(str(steering["results_dir"]))
    if not results_dir.is_absolute():
        results_dir = repo / results_dir
    files = (
        _scale_primary_files(results_dir, config, _ACTIVE_SCOPE.label)
        if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale
        else _primary_files(results_dir, labels)
    )
    if not files:
        raise FileNotFoundError(f"no primary E8 generation files under {results_dir}")
    total_bytes = sum(path.stat().st_size for _, path in files)
    if total_bytes > 500 * 1024 * 1024:
        raise ValueError(f"primary E8 generation inputs exceed 500 MB: {total_bytes}")

    counts: dict[tuple[str, str, str, int, str], int] = {}
    cell_sizes: dict[tuple[str, str, str, int], int] = {}
    metadata: dict[tuple[str, str, str, int], tuple[str, str]] = {}
    file_hashes: dict[str, list[tuple[str, str]]] = {family: [] for family in labels}
    for family, path in files:
        table = pq.read_table(path)
        required = {"model", "model_revision", "source", "format", "concept_id", "layer", "setting", "competence_class"}
        if not required.issubset(table.column_names):
            raise ValueError(f"missing columns in {path}: {sorted(required - set(table.column_names))}")
        if table.num_rows != int(steering["max_items"]):
            raise ValueError(f"unexpected item count in {path}: {table.num_rows}")
        frame = table.select(sorted(required)).to_pydict()
        if set(frame["source"]) != {"primary"} or set(frame["format"]) != {"translation"}:
            raise ValueError(f"non-primary or non-translation rows in {path}")
        layer = int(frame["layer"][0])
        setting = str(frame["setting"][0])
        cell = (family, setting, layer)
        key = (family, setting, layer, "")
        model_ids = set(frame["model"])
        revisions = set(frame["model_revision"])
        if len(model_ids) != 1 or len(revisions) != 1:
            raise ValueError(f"mixed model identity in {path}")
        existing = metadata.get((family, setting, layer))
        model_revision = (str(next(iter(model_ids))), str(next(iter(revisions))))
        if existing is not None and existing != model_revision:
            raise ValueError(f"model identity changed within E8 cell {cell}")
        metadata[(family, setting, layer)] = model_revision
        classes = frame["competence_class"]
        unknown = set(classes) - {"VI", *OUTCOMES.keys()}
        if unknown:
            raise ValueError(f"unknown E8 competence classes in {path}: {sorted(unknown)}")
        cell_sizes[(family, setting, layer)] = len(classes)
        for outcome in OUTCOMES:
            counts[(family, setting, layer, 0, outcome)] = sum(value == outcome for value in classes)
        file_hashes[family].append((path.name, _sha256(path)))

    report_root = _ACTIVE_SCOPE.reports_root if _ACTIVE_SCOPE and _ACTIVE_SCOPE.reports_root else repo / "reports"
    summary_path = report_root / "E8_rates.csv"
    rates = pd.read_csv(summary_path)
    required_rates = {"family", "format", "setting", "layer", "n", "en_rate", "damage_rate", "other_lang_rate"}
    if not required_rates.issubset(rates.columns):
        raise ValueError(f"E8 rates table missing columns: {sorted(required_rates - set(rates.columns))}")
    rates = rates.loc[rates["format"].eq("translation")].copy()
    expected_cells = {
        (str(row.family), str(row.setting), int(row.layer))
        for row in rates.itertuples(index=False)
    }
    if expected_cells != set(cell_sizes):
        raise ValueError(f"cell set differs: summary={len(expected_cells)} classifications={len(cell_sizes)}")

    peak_report = report_root / "E8.md"
    peak_layers = _peak_layers(peak_report, labels)
    n_layers = {family: max(layer for f, _setting, layer in cell_sizes if f == family) for family in labels}
    summary_lookup = {
        (str(row.family), str(row.setting), int(row.layer)): row
        for row in rates.itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    max_diff = 0.0
    for family, setting, layer in sorted(cell_sizes):
        n = cell_sizes[(family, setting, layer)]
        summary_row = summary_lookup[(family, setting, layer)]
        if int(summary_row.n) != n:
            raise ValueError(f"denominator mismatch in {family}/{setting}/{layer}: {summary_row.n} != {n}")
        model_id, revision = metadata[(family, setting, layer)]
        if setting == "baseline":
            k_scale = 0.0
        elif setting == "random":
            k_scale = float(steering["random_control_k"])
        else:
            k_scale = float(setting.removeprefix("k"))
        for label, rate_column in OUTCOMES.items():
            k = counts[(family, setting, layer, 0, label)]
            rate = k / n
            rate_in_summary = float(getattr(summary_row, rate_column))
            diff = abs(rate - rate_in_summary)
            max_diff = max(max_diff, diff)
            low, high = wilson_interval(k, n, level)
            rows.append({
                "family": family, "model_id": model_id, "revision": revision,
                "arm": setting, "setting": setting, "k_scale": k_scale,
                "layer": layer, "layer_frac": layer / n_layers[family], "class": label,
                "count": k, "n": n, "rate": rate, "ci_low": low, "ci_high": high,
                "selected_peak": selected_peak_flag(family, setting, layer, peak_layers),
                "rate_in_E8_rates": rate_in_summary, "abs_diff": diff,
            })
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    expected_rows = len(rates) * len(OUTCOMES)
    if not rate_gate(max_diff, len(frame), expected_rows):
        raise ValueError(f"E8 rate gate failed: rows={len(frame)}/{expected_rows}; max abs_diff={max_diff:.17g}")
    input_info = {
        "labels": labels,
        "per_item_files": len(files), "per_item_rows": sum(cell_sizes.values()),
        "per_item_bytes": total_bytes, "per_family_sha256": {
            family: hashlib.sha256("\n".join(f"{name} {digest}" for name, digest in sorted(file_hashes[family])).encode()).hexdigest()
            for family in labels
        },
        "rates_sha256": _sha256(summary_path), "peak_source_sha256": _sha256(peak_report),
        "cells": len(cell_sizes), "output_rows": len(frame), "max_abs_diff": max_diff,
        "peak_layers": peak_layers, "n_layers": n_layers,
    }
    return frame, input_info


def render_report(frame: pd.DataFrame, info: dict[str, Any], repo: Path = REPO) -> str:
    """Render factual input, gate, and selected-peak cell details."""
    lines = [
        "# E8 rate confidence intervals", "",
        "Descriptive Wilson score intervals from primary E8 per-item translation classifications.", "",
        "## Inputs and gate", "",
        f"- Per-item input files: {info['per_item_files']} primary translation generation tables; {info['per_item_rows']} classifications; {info['per_item_bytes']} bytes.",
        f"- E8 rates SHA-256: `{info['rates_sha256']}`.",
        f"- Recorded peak source (`reports/E8.md`) SHA-256: `{info['peak_source_sha256']}`.",
    ]
    for family in info["labels"]:
        lines.append(f"- {family} per-item aggregate SHA-256: `{info['per_family_sha256'][family]}`.")
    lines.extend([
        f"- Cells: {info['cells']}; output rows: {info['output_rows']} (three classes per cell).",
        f"- Gate: PASS; maximum absolute difference from `reports/E8_rates.csv` = {info['max_abs_diff']:.17g} (threshold 1e-12).",
        "- The denominator `n` is the scored item count in each family × setting × layer cell; it is 300 for every cell.",
        "", "## Recorded k=1 peak and random-vector rows", "",
        "| Family | Setting | Layer | Class | Count / n | Rate [Wilson 95% CI] | Selected peak |",
        "|---|---|---:|---|---:|---|---|",
    ])
    selected_layers = info["peak_layers"]
    for family in info["labels"]:
        layer = selected_layers[family]
        selected = frame.loc[
            frame["family"].eq(family)
            & frame["layer"].eq(layer)
            & frame["setting"].isin(("k1", "random"))
        ].sort_values(["setting", "class"])
        for _, row in selected.iterrows():
            lines.append(
                f"| {family} | {row['setting']} | {int(row['layer'])} | {row['class']} | "
                f"{int(row['count'])}/{int(row['n'])} | {row['rate']:.6f} "
                f"[{row['ci_low']:.6f}, {row['ci_high']:.6f}] | "
                f"{'yes' if row['selected_peak'] else 'no'} |"
            )
    lines.extend([
        "", "The interval at the recorded k=1 flip-peak layer is selected and does not account for the selection of that layer.", "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the gated E8 Wilson interval summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--model", help="one original family or registered scale model label")
    parser.add_argument("--equiv", action="store_true", help="write an original-family equivalence run under the isolated _equiv root")
    args = parser.parse_args(argv)
    logger = _logger()
    cfg = load_config(REPO / args.config)
    global _ACTIVE_SCOPE
    try:
        scopes = apply_analysis_selection(cfg, args.model, repo=REPO, equiv=args.equiv)
    except ValueError as exc:
        parser.error(str(exc))
    _ACTIVE_SCOPE = scopes[0] if args.model is not None else None
    try:
        frame, info = compute_table(cfg)
    except Exception:
        logger.exception("E8 rate CI computation or gate failed; reports were not written")
        return 2
    report_root = _ACTIVE_SCOPE.reports_root if _ACTIVE_SCOPE and _ACTIVE_SCOPE.reports_root else REPO / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    csv_path = report_root / "E8_rate_ci.csv"
    md_path = report_root / "E8_rate_ci.md"
    frame.to_csv(csv_path, index=False, quoting=csv.QUOTE_MINIMAL, float_format="%.17g")
    md_path.write_text(render_report(frame, info), encoding="utf-8")
    logger.info("gate=PASS cells=%d rows=%d max_abs_diff=%.17g", info["cells"], info["output_rows"], info["max_abs_diff"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
