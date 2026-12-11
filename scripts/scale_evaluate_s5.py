#!/datastore/luannt/.cache/sb/bin/python
"""Evaluate registered S5 from the already committed post-hoc C tables."""

from __future__ import annotations

from pathlib import Path
import argparse
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)

import pandas as pd

from vilens.config import load_config
from vilens.scale_analysis import input_family_key, scale_paths, tier_labels

ORIGINALS = ("gemma", "qwen", "llama")
CONTRAST = "TARGET_L minus EN-arm EN"
RATE_FILE_LINE = "job_posthoc_c.py:497-500"
CONTRAST_FILE_LINE = "job_posthoc_c.py:949-952"
ORIGINAL_FACTS = {
    "gemma": ("0.803333", "0.750000", "0.846667", "-0.083333", "-0.140083", "-0.033333", "HOLDS"),
    "qwen": ("0.746667", "0.696667", "0.793333", "-0.086667", "-0.143417", "-0.026667", "HOLDS"),
    "llama": ("0.733333", "0.680000", "0.783333", "-0.100000", "-0.153333", "-0.050000", "HOLDS"),
}


def _paths(label: str, tier: str, cfg: dict[str, Any], repo: Path) -> tuple[Path, Path]:
    if tier == "original":
        root = repo / "reports/posthoc"
    else:
        root = repo / scale_paths(cfg, label)["reports"] / "posthoc"
    return root / "C_rates.csv", root / "C_contrasts.csv"


def _one_row(frame: pd.DataFrame, mask: pd.Series, description: str, path: Path) -> pd.Series | None:
    rows = frame.loc[mask]
    if len(rows) > 1:
        raise ValueError(f"expected one {description} row in {path}, found {len(rows)}")
    return rows.iloc[0] if len(rows) == 1 else None


def evaluate_label(label: str, tier: str, cfg: dict[str, Any], repo: Path = REPO) -> dict[str, Any]:
    family = input_family_key(cfg, label)
    rates_path, contrasts_path = _paths(label, tier, cfg, repo)
    rates = pd.read_csv(rates_path) if rates_path.is_file() else pd.DataFrame()
    contrasts = pd.read_csv(contrasts_path) if contrasts_path.is_file() else pd.DataFrame()
    required_rates = {"family", "arm", "subset", "class", "n", "rate", "ci_low"}
    required_contrasts = {"family", "arm", "comparison", "n", "contrast", "ci_low"}
    if not rates.empty and not required_rates.issubset(rates.columns):
        raise ValueError(f"C_rates S5 source columns missing for {label}")
    if not contrasts.empty and not required_contrasts.issubset(contrasts.columns):
        raise ValueError(f"C_contrasts S5 source columns missing for {label}")
    rate_row = None if rates.empty else _one_row(
        rates,
        rates["family"].astype(str).eq(family)
        & rates["arm"].astype(str).eq("norm_matched_fr")
        & rates["subset"].astype(str).eq("all")
        & rates["class"].astype(str).eq("TARGET_L"),
        f"{family}/norm_matched_fr/all/TARGET_L rate", rates_path,
    )
    contrast_row = None if contrasts.empty else _one_row(
        contrasts,
        contrasts["family"].astype(str).eq(family)
        & contrasts["arm"].astype(str).eq("norm_matched_fr")
        & contrasts["comparison"].astype(str).eq(CONTRAST),
        f"{family}/norm_matched_fr/{CONTRAST} contrast", contrasts_path,
    )
    n_rate = int(rate_row["n"]) if rate_row is not None else None
    n_contrast = int(contrast_row["n"]) if contrast_row is not None else None
    rate = float(rate_row["rate"]) if rate_row is not None else None
    rate_low = float(rate_row["ci_low"]) if rate_row is not None else None
    rate_high = float(rate_row["ci_high"]) if rate_row is not None else None
    contrast = float(contrast_row["contrast"]) if contrast_row is not None else None
    contrast_low = float(contrast_row["ci_low"]) if contrast_row is not None else None
    contrast_high = float(contrast_row["ci_high"]) if contrast_row is not None else None
    estimable = (
        rate_row is not None and contrast_row is not None
        and n_rate is not None and n_contrast is not None and n_rate >= 100 and n_contrast >= 100
        and all(pd.notna(value) for value in (rate, rate_low, rate_high, contrast, contrast_low, contrast_high))
    )
    status = (
        "NOT EVALUABLE" if not estimable
        else "HOLDS" if rate_low >= 0.50 and contrast_low >= -0.20
        else "FAILS"
    )
    result = {
        "label": label, "family": family, "n_rate": n_rate, "rate": rate,
        "rate_ci_low": rate_low, "rate_ci_high": rate_high,
        "rate_source": f"{rates_path.relative_to(repo)}: arm=norm_matched_fr, subset=all, class=TARGET_L, columns rate/ci_low/ci_high ({RATE_FILE_LINE}); {'present' if rate_row is not None else 'missing'}",
        "n_contrast": n_contrast, "contrast": contrast,
        "contrast_ci_low": contrast_low, "contrast_ci_high": contrast_high,
        "contrast_source": f"{contrasts_path.relative_to(repo)}: arm=norm_matched_fr, comparison={CONTRAST}, columns contrast/ci_low/ci_high ({CONTRAST_FILE_LINE}); {'present' if contrast_row is not None else 'missing'}",
        "status": status,
    }
    if tier == "original":
        observed = None if not estimable else (
            f"{rate:.6f}", f"{rate_low:.6f}", f"{rate_high:.6f}",
            f"{contrast:.6f}", f"{contrast_low:.6f}", f"{contrast_high:.6f}", status,
        )
        result["calibration_match"] = observed == ORIGINAL_FACTS[label]
        result["calibration_fact"] = "; ".join(ORIGINAL_FACTS[label])
    return result


def evaluate(tier: str, cfg: dict[str, Any], repo: Path = REPO) -> pd.DataFrame:
    labels = list(ORIGINALS) if tier == "original" else tier_labels(cfg, tier)
    return pd.DataFrame.from_records([evaluate_label(label, tier, cfg, repo) for label in labels])


def render(frame: pd.DataFrame, tier: str) -> str:
    lines = [
        f"# S5 evaluation — {tier}", "",
        "Inputs are the stored C_rates and C_contrasts tables. This evaluator reads their reported point estimates and 95% CI bounds; it computes no new statistic.", "",
        "| Label | Family | Rate n | FR TARGET rate [95% CI] | Contrast n | FR TARGET − EN-arm EN [95% CI] | Status |", "|---|---|---:|---|---:|---|---|",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"| {row.label} | {row.family} | {row.n_rate} | {row.rate if pd.isna(row.rate) else f'{row.rate:.6f}'} [{row.rate_ci_low if pd.isna(row.rate_ci_low) else f'{row.rate_ci_low:.6f}'}, {row.rate_ci_high if pd.isna(row.rate_ci_high) else f'{row.rate_ci_high:.6f}'}] | "
            f"{row.n_contrast} | {row.contrast if pd.isna(row.contrast) else f'{row.contrast:.6f}'} [{row.contrast_ci_low if pd.isna(row.contrast_ci_low) else f'{row.contrast_ci_low:.6f}'}, {row.contrast_ci_high if pd.isna(row.contrast_ci_high) else f'{row.contrast_ci_high:.6f}'}] | {row.status} |"
        )
        lines.append(f"  - Rate source: `{row.rate_source}`")
        lines.append(f"  - Contrast source: `{row.contrast_source}`")
    if tier == "original":
        lines.extend(["", "## Original calibration against docs/scale_s2_facts.md", "", "| Family | Evaluator value: rate; rate CI; paired contrast; contrast CI; status | Registered fact | Verdict |", "|---|---|---|---|"])
        for row in frame.itertuples(index=False):
            observed = "missing" if pd.isna(row.rate) or pd.isna(row.contrast) else "; ".join((f"{row.rate:.6f}", f"{row.rate_ci_low:.6f}", f"{row.rate_ci_high:.6f}", f"{row.contrast:.6f}", f"{row.contrast_ci_low:.6f}", f"{row.contrast_ci_high:.6f}", row.status))
            lines.append(f"| {row.family} | {observed} | {row.calibration_fact} | {'MATCH' if row.calibration_match else 'MISMATCH'} |")
    lines.extend([
        "", "Rule: HOLDS iff the norm-matched FR TARGET rate lower 95% bound is ≥ 0.50 and the paired contrast lower 95% bound is ≥ −0.20. A missing input or n < 100 is NOT EVALUABLE.", "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("large", "small", "original"), required=True)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(REPO / args.config)
    labels = list(ORIGINALS) if args.tier == "original" else tier_labels(cfg, args.tier)
    missing = []
    for label in labels:
        rates, contrasts = _paths(label, args.tier, cfg, REPO)
        missing.extend(path for path in (rates, contrasts) if not path.is_file())
    if missing and args.preflight_only:
        raise FileNotFoundError("missing S5 inputs: " + ", ".join(map(str, missing)))
    if args.preflight_only:
        print(f"S5 preflight PASS tier={args.tier} labels={len(labels)}; no outputs written")
        return 0
    frame = evaluate(args.tier, cfg)
    if args.tier == "original" and not frame["calibration_match"].all():
        raise ValueError("original S5 calibration differs from docs/scale_s2_facts.md")
    if args.tier == "original":
        csv_name, md_name = "S_eval_calibration_S5.csv", "S_eval_calibration_S5.md"
    else:
        csv_name, md_name = f"S_eval_{args.tier}_S5.csv", f"S_eval_{args.tier}_S5.md"
    output = REPO / "reports/scale"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / csv_name, index=False)
    (output / md_name).write_text(render(frame, args.tier), encoding="utf-8")
    print(f"S5 {args.tier}: {frame['status'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
