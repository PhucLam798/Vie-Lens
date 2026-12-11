#!/usr/bin/env python3
"""Evaluate registered scale-extension criteria S0--S4 from frozen summaries.

This evaluator reads reports only. It never computes model outputs, S5, or the
large-tier interpretation rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
import sys

sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from vilens.config import load_config, study_models


FORMATS = ("repetition", "translation")
READOUTS = ("fr", "id", "zh")
S1_MAIN_TEST_N = 1535


@dataclass(frozen=True)
class ModelInput:
    """One model label and the report directory containing its summaries."""

    label: str
    family: str
    model_id: str
    report_root: Path


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read one CSV as string-valued rows, preserving blank cells."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row: Mapping[str, str], key: str) -> float | None:
    """Parse a finite numeric field, returning None for blank/invalid values."""
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _row_matches(row: Mapping[str, str], model: ModelInput) -> bool:
    """Match the registered label, family, or exact checkpoint ID."""
    return any(
        row.get(key, "") in {model.label, model.family, model.model_id}
        for key in ("model", "model_id", "family", "label")
    )


def interval_overlap_status(
    left_low: float | None,
    left_high: float | None,
    right_low: float | None,
    right_high: float | None,
) -> str:
    """Apply S2's strict non-overlap rule; touching bounds overlap."""
    values = (left_low, left_high, right_low, right_high)
    if any(value is None for value in values):
        return "NOT ESTIMABLE"
    assert left_low is not None and left_high is not None
    assert right_low is not None and right_high is not None
    return "HOLDS" if left_high < right_low or right_high < left_low else "FAILS"


def s4_status(upper: float | None, threshold: float = 0.20) -> str:
    """Apply S4's registered strict upper-bound criterion."""
    if upper is None:
        return "NOT ESTIMABLE"
    return "HOLDS" if upper < threshold else "FAILS"


def s3_status(unadjusted: Sequence[float | None], adjusted: Sequence[float | None]) -> str:
    """S3 supporting cell: all three absolute adjusted coefficients must shrink."""
    if len(unadjusted) != len(READOUTS) or len(adjusted) != len(READOUTS):
        raise ValueError("S3 requires exactly the fr/id/zh coefficients")
    if any(value is None for value in (*unadjusted, *adjusted)):
        return "NOT ESTIMABLE"
    return "HOLDS" if all(abs(b) < abs(a) for a, b in zip(unadjusted, adjusted)) else "FAILS"


def model_status(cell_statuses: Sequence[str]) -> str:
    """Apply registered model-level aggregation for S2/S4."""
    if len(cell_statuses) != 2 or any(value == "NOT ESTIMABLE" for value in cell_statuses):
        return "NOT EVALUABLE"
    if all(value == "HOLDS" for value in cell_statuses):
        return "HOLDS"
    return "FAILS"


def _one(rows: Iterable[dict[str, str]], what: str, **equals: str) -> dict[str, str] | None:
    found = [row for row in rows if all(row.get(key, "") == value for key, value in equals.items())]
    if len(found) > 1:
        raise ValueError(f"expected at most one {what} row for {equals}, found {len(found)}")
    return found[0] if found else None


def _criterion_row(
    model: ModelInput,
    criterion: str,
    fmt: str,
    *,
    estimate: object = "",
    ci_low: object = "",
    ci_high: object = "",
    threshold: object = "",
    status: str,
    evidence: str = "",
    readout: str = "",
    role: str = "gated",
) -> dict[str, object]:
    return {
        "model": model.label,
        "family": model.family,
        "criterion": criterion,
        "format": fmt,
        "readout": readout,
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "threshold": threshold,
        "status": status,
        "role": role,
        "evidence": evidence,
    }


def evaluate_model(model: ModelInput, *, s1_counts: Mapping[str, int]) -> list[dict[str, object]]:
    """Evaluate S0--S4 for one model from committed report CSVs."""
    root = model.report_root
    verdict_rows = read_rows(root / "checkpoint_h_verdicts.csv")
    s2_rows = read_rows(root / "posthoc/B_rules.csv")
    s3_rows = read_rows(root / "posthoc/B_regression.csv")
    s4_rows = read_rows(root / "posthoc/A_summary.csv")
    e5_rows = read_rows(root / "E5_gate.csv")

    out: list[dict[str, object]] = []
    verdict = next((row for row in verdict_rows if _row_matches(row, model)), None)
    for fmt in FORMATS:
        s0 = "NOT RECORDED" if verdict is None else verdict.get(fmt, "NOT RECORDED")
        out.append(_criterion_row(
            model, "S0", fmt, status=s0,
            evidence="reports/checkpoint_h_verdicts.csv; frozen OPS-14-9 verdict",
            role="reported verdict",
        ))

    count = s1_counts[model.family]
    out.append(_criterion_row(
        model, "S1", "main-test", estimate=count / S1_MAIN_TEST_N,
        threshold="descriptive fraction; tokenizer identical to family original",
        status="DESCRIPTIVE",
        evidence=f"single-token Vietnamese count {count}/{S1_MAIN_TEST_N}; data/concepts.jsonl main-test records",
        role="descriptive",
    ))

    s2_cells: list[str] = []
    s4_cells: list[str] = []
    for fmt in FORMATS:
        s2s = [row for row in s2_rows if _row_matches(row, model) and row.get("format") == fmt]
        ratio_s = _one(s2s, "S2 aggregation=s", aggregation="s")
        ratio_sum = _one(s2s, "S2 aggregation=sequence_sum", aggregation="sequence_sum")
        status = interval_overlap_status(
            None if ratio_s is None else number(ratio_s, "h1_ratio_ci_low"),
            None if ratio_s is None else number(ratio_s, "h1_ratio_ci_high"),
            None if ratio_sum is None else number(ratio_sum, "h1_ratio_ci_low"),
            None if ratio_sum is None else number(ratio_sum, "h1_ratio_ci_high"),
        )
        s2_cells.append(status)
        out.append(_criterion_row(
            model, "S2", fmt,
            estimate=("s=" + str(number(ratio_s, "h1_ratio_point")) +
                      "; sequence_sum=" + str(number(ratio_sum, "h1_ratio_point")))
            if ratio_s is not None and ratio_sum is not None else "",
            ci_low=(f"s={number(ratio_s, 'h1_ratio_ci_low')}; sequence_sum={number(ratio_sum, 'h1_ratio_ci_low')}" if ratio_s and ratio_sum else ""),
            ci_high=(f"s={number(ratio_s, 'h1_ratio_ci_high')}; sequence_sum={number(ratio_sum, 'h1_ratio_ci_high')}" if ratio_s and ratio_sum else ""),
            threshold="95% CIs do not overlap (strict; touching counts as overlap)",
            status=status,
            evidence="reports/posthoc/B_rules.csv; cf729, aggregation s vs sequence_sum",
        ))

        s3_by_type: dict[str, dict[str, dict[str, str]]] = {"pooled_1": {}, "pooled_2": {}}
        s3_changes: dict[str, dict[str, str]] = {}
        for row in s3_rows:
            if not _row_matches(row, model) or row.get("format") != fmt or row.get("aggregation") != "s":
                continue
            model_type = row.get("model_type", "")
            term = row.get("term", "")
            language = row.get("language", "")
            if model_type in s3_by_type and term.startswith("lang["):
                code = term[5:-1]
                if code in READOUTS:
                    s3_by_type[model_type][code] = row
            elif model_type == "pooled_change" and language in READOUTS:
                s3_changes[language] = row
        unadjusted = [number(s3_by_type["pooled_1"].get(lang, {}), "estimate") for lang in READOUTS]
        adjusted = [number(s3_by_type["pooled_2"].get(lang, {}), "estimate") for lang in READOUTS]
        status_s3 = s3_status(unadjusted, adjusted)
        for lang, before, after in zip(READOUTS, unadjusted, adjusted):
            change = s3_changes.get(lang)
            out.append(_criterion_row(
                model, "S3", fmt, readout=lang,
                estimate=f"pooled_1={before}; pooled_2={after}",
                ci_low="" if change is None else number(change, "ci_low"),
                ci_high="" if change is None else number(change, "ci_high"),
                threshold="abs(pooled_2 coefficient) < abs(pooled_1 coefficient)",
                status=("NOT ESTIMABLE" if before is None or after is None else
                        "HOLDS" if abs(after) < abs(before) else "FAILS"),
                evidence="reports/posthoc/B_regression.csv; pooled_1 vs pooled_2; English reference",
                role="supporting only; does not enter §5",
            ))
        # The cell-level S3 result is included as a separate row to show the all-readout rule.
        out.append(_criterion_row(
            model, "S3", fmt, estimate="; ".join(
                f"{lang}: {before} -> {after}" for lang, before, after in zip(READOUTS, unadjusted, adjusted)
            ), threshold="all fr/id/zh absolute coefficients shrink",
            status=status_s3, evidence="all three pooled language coefficients; see readout rows",
            role="supporting only; does not enter §5",
        ))

        s4 = _one(
            (row for row in s4_rows if _row_matches(row, model) and row.get("format") == fmt),
            "S4 A3-refit row",
        )
        upper = None if s4 is None else number(s4, "A3_corrected_ci_high")
        status4 = s4_status(upper)
        s4_cells.append(status4)
        e5 = [row for row in e5_rows if _row_matches(row, model) and row.get("fit_format") == fmt]
        last_n = sum(row.get("label_dominated_last", "").lower() == "true" for row in e5)
        mean_n = sum(row.get("label_dominated_mean", "").lower() == "true" for row in e5)
        dominated = (f"last={last_n}/{len(e5)}; mean={mean_n}/{len(e5)}; " + "; ".join(
            f"layer {row.get('layer')}: last={row.get('label_dominated_last')}, mean={row.get('label_dominated_mean')}"
            for row in e5
        )) if e5 else ""
        out.append(_criterion_row(
            model, "S4", fmt,
            estimate="" if s4 is None else number(s4, "max_LA_en_corrected"),
            ci_low="" if s4 is None else number(s4, "A3_corrected_ci_low"),
            ci_high="" if s4 is None else upper,
            threshold="upper 95% A3-refit CI < 0.20",
            status=status4,
            evidence="reports/posthoc/A_summary.csv; A3 baseline correction; E5 label-dominated fractions: " + (dominated or "NOT RECORDED"),
        ))

    for criterion, cells in (("S2", s2_cells), ("S4", s4_cells)):
        out.append(_criterion_row(
            model, criterion, "model", status=model_status(cells),
            threshold="both formats HOLDS; FAILS if evaluable and any cell fails",
            evidence=f"repetition={cells[0]}; translation={cells[1]}; §4 model-level rule",
        ))
    return out


def count_s1(path: Path) -> dict[str, int]:
    """Count registered single-token Vietnamese flags among the 1,535 main-test rows."""
    expected = None
    manifest_path = REPO / "data/MANIFEST.sha256"
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].strip() == path.as_posix():
            expected = parts[0]
            break
    if expected is None:
        raise ValueError(f"S1 input is not listed in data/MANIFEST.sha256: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"S1 input hash mismatch: expected {expected}, got {digest}")
    counts = {family: 0 for family in ("gemma", "qwen", "llama")}
    n = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "test" or row.get("m1_extension") != "false":
                continue
            n += 1
            for family in counts:
                if row.get(f"single_token_vi_{family}") == "true":
                    counts[family] += 1
    if n != S1_MAIN_TEST_N:
        raise ValueError(f"S1 expected {S1_MAIN_TEST_N} main-test rows, found {n}")
    return counts


def build_models(tier: str, config_path: Path, *, original_root: Path) -> list[ModelInput]:
    """Resolve original or registered scale labels without loading model weights."""
    cfg = load_config(config_path)
    models: list[ModelInput] = []
    if tier == "original":
        for label, entry in study_models(cfg).items():
            models.append(ModelInput(label, label, str(entry["hf_id"]), original_root))
        return models
    labels = {
        "small": ("gemma1b", "qwen1p7b", "llama1b"),
        "large": ("gemma12b", "qwen8b", "llama8b"),
    }[tier]
    for label in labels:
        entry = cfg["scale"]["models"][label]
        models.append(ModelInput(label, str(entry["family"]), str(entry["hf_id"]), REPO / "reports/scale" / label))
    return models


CSV_FIELDS = (
    "model", "family", "criterion", "format", "readout", "estimate", "ci_low",
    "ci_high", "threshold", "status", "role", "evidence",
)


def write_outputs(rows: Sequence[Mapping[str, object]], csv_path: Path, md_path: Path, *, title: str) -> None:
    """Write a long-format evaluation CSV and its factual Markdown table."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"# {title}", "", "Facts only. S5 and the §5 interpretation rule are not evaluated.", "",
             "| Model | Criterion | Format | Readout | Estimate | 95% CI | Threshold | Status | Role |",
             "|---|---|---|---|---:|---|---|---|---|"]
    for row in rows:
        ci = "" if row["ci_low"] == "" and row["ci_high"] == "" else f"[{row['ci_low']}, {row['ci_high']}]"
        lines.append("| " + " | ".join(str(row[key]).replace("|", "\\|") for key in (
            "model", "criterion", "format", "readout", "estimate"
        )) + f" | {ci} | {row['threshold']} | {row['status']} | {row['role']} |")
    lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Evaluate one tier from previously generated report CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("original", "small", "large"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--concepts", type=Path, default=Path("data/external/viLens-concepts/concepts.jsonl"))
    parser.add_argument("--original-root", type=Path, default=Path("reports"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/scale"))
    args = parser.parse_args(argv)
    models = build_models(args.tier, args.config, original_root=args.original_root)
    counts = count_s1(args.concepts)
    rows = [row for model in models for row in evaluate_model(model, s1_counts=counts)]
    stem = "S_eval_calibration" if args.tier == "original" else f"S_eval_{args.tier}"
    write_outputs(rows, args.output_dir / f"{stem}.csv", args.output_dir / f"{stem}.md", title=stem)
    if args.tier != "original":
        for model in models:
            model_rows = [row for row in rows if row["model"] == model.label]
            write_outputs(model_rows, model.report_root / "S_eval.csv", model.report_root / "S_eval.md", title=f"S evaluation — {model.label}")
    print(f"S0-S4 rows={len(rows)} tier={args.tier} csv={args.output_dir / (stem + '.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
