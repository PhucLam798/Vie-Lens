#!/datastore/luannt/.cache/sb/bin/python
"""Rebuild E8 summary CSVs from stored primary steering outputs only."""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vilens.analysis.bootstrap import bootstrap_means, concept_indices, percentile_interval
from vilens.config import load_config
from vilens.scale_analysis import apply_analysis_selection, current_scope, input_unit_paths


def _files(results_dir: Path, label: str, kind: str) -> list[Path]:
    pattern = f"family={label}__format=*__kind={kind}-*__layer=*__pass=ps__source=primary.parquet"
    return sorted(results_dir.glob(pattern))


def summarize(cfg: dict[str, Any], label: str, repo: Path = REPO) -> tuple[pd.DataFrame, pd.DataFrame]:
    scope = current_scope(cfg)
    input_root = repo / "results" if scope is None or scope.equiv else scope.results_root
    results_dir = input_root / "ps"
    family = scope.family if scope is not None else label
    def files(kind: str) -> list[Path]:
        if scope is not None and scope.scale:
            pattern = f"family={{family}}__format=*__kind={kind}-*__layer=*__pass=ps__source=primary.parquet"
            return input_unit_paths(results_dir, cfg, label, pattern)
        return _files(results_dir, label, kind)

    rates: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []
    for path in files("generation"):
        frame = pq.read_table(path).to_pandas()
        if frame.empty:
            raise ValueError(f"empty E8 generation table: {path}")
        fmt = str(frame["format"].iloc[0])
        setting = str(frame["setting"].iloc[0])
        layer = frame["layer"].iloc[0]
        layer_value = 0 if str(layer) == "baseline" else int(layer)
        classes = frame["competence_class"].astype(str)
        n = len(frame)
        counts = {name: int(classes.eq(name).sum()) for name in ("VI", "EN", "OTHER-LANG", "DAMAGE")}
        rates.append({
            "family": family, "format": fmt, "setting": setting, "layer": layer_value, "n": n,
            "vi_count": counts["VI"], "vi_rate": counts["VI"] / n,
            "en_count": counts["EN"], "en_rate": counts["EN"] / n,
            "other_lang_count": counts["OTHER-LANG"], "other_lang_rate": counts["OTHER-LANG"] / n,
            "damage_count": counts["DAMAGE"], "damage_rate": counts["DAMAGE"] / n,
            "shared_ru_source_count": int(frame["shared_ru_source"].fillna(False).astype(bool).sum()),
        })
    if not rates:
        raise FileNotFoundError(f"no stored E8 generation outputs for {label} in {results_dir}")

    grouped: dict[tuple[str, str, str], pd.DataFrame] = {}
    for path in files("delta"):
        frame = pq.read_table(path).to_pandas()
        if frame.empty:
            raise ValueError(f"empty E8 delta table: {path}")
        fmt = str(frame["format"].iloc[0])
        setting = str(frame["setting"].iloc[0])
        layer = frame["layer"].iloc[0]
        layer_value = 0 if str(layer) == "baseline" else int(layer)
        grouped[(fmt, setting, layer_value)] = frame
    steering = cfg["steering"]
    for (fmt, setting, layer_value), frame in sorted(grouped.items()):
        ordered = frame.assign(concept_id=frame["concept_id"].astype(str)).sort_values("concept_id", kind="stable")
        values = ordered["value"].to_numpy(dtype=np.float64)
        ids = ordered["concept_id"].tolist()
        key = str(steering["bootstrap_key_template"]).format(family=family, format=fmt)
        indices = concept_indices(
            ids, resamples=int(steering["bootstrap_resamples"]), seed=int(cfg["seed"]), key=key
        )
        samples = bootstrap_means(values, indices)
        low, high = percentile_interval(samples)
        deltas.append({
            "family": family, "format": fmt, "setting": setting,
            "layer": layer_value,
            "n": len(values), "mean_delta": float(values.mean()), "ci_low": low,
            "ci_high": high, "valid_draws": int(np.isfinite(samples).sum()), "bootstrap_key": key,
        })
    if not deltas:
        raise FileNotFoundError(f"no stored E8 delta outputs for {label} in {results_dir}")
    return pd.DataFrame.from_records(rates), pd.DataFrame.from_records(deltas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--equiv", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(REPO / args.config)
    scopes = apply_analysis_selection(cfg, args.model, repo=REPO, equiv=args.equiv)
    scope = scopes[0]
    rates, deltas = summarize(cfg, args.model)
    output = scope.reports_root if scope.reports_root is not None else REPO / "reports"
    output.mkdir(parents=True, exist_ok=True)
    rates.sort_values(["family", "format", "setting", "layer"], kind="stable").to_csv(output / "E8_rates.csv", index=False)
    deltas.sort_values(["family", "format", "setting", "layer"], kind="stable").to_csv(output / "E8_delta.csv", index=False)

    peak_rows = []
    for name, group in rates.loc[
        rates["format"].eq("translation") & rates["setting"].eq("k1")
    ].groupby("family", sort=True):
        max_rate = float(group["en_rate"].max())
        peak = min(int(value) for value in group.loc[group["en_rate"].eq(max_rate), "layer"])
        peak_rows.append((name, peak))
    lines = ["# E8 stored-output summary", "", "## D2. Flip peak by setting", "", "| Family | Setting | Peak layer |", "|---|---|---:|"]
    lines.extend(f"| {name} | k1 | {layer} |" for name, layer in peak_rows)
    (output / "E8.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"E8 summary: label={args.model} rates={len(rates)} delta={len(deltas)} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
