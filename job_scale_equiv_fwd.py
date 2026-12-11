#!/datastore/luannt/.cache/sb/bin/python
"""Directions-split forward replication for the original llama and Gemma models."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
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
import csv
import json
import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd

STEPS = (
    ("e1", "job_e1_audit.py", ()),
    ("pd", "job_pd_directions.py", ()),
    ("pl_trial", "job_pl_lens.py", ("--items", "trial")),
    ("e8_trial", "job_ps_steer.py", ("--source", "trial")),
)
FAMILIES = ("llama", "gemma")
CSV_COLUMNS = ("family", "step", "quantity", "n", "max_abs", "max_rel", "criterion", "status")


def _call(command: list[str], logger: logging.Logger) -> int:
    """Run one serial child forward entrypoint and persist its complete log."""
    started = time.monotonic()
    selected_label = command[command.index("--model") + 1]
    mode = "preflight" if "--preflight-only" in command else "forward"
    log_path = REPO / "logs" / f"scale_equiv_fwd_{selected_label}_{Path(command[1]).stem}_{mode}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=False)
    logger.info("command=%s exit=%d wall_seconds=%.3f log=%s", command, result.returncode, time.monotonic() - started, log_path)
    if result.returncode:
        raise RuntimeError(f"forward entrypoint failed (exit {result.returncode}); see {log_path}")
    return result.returncode


def _family_files(root: Path, family: str, suffixes: tuple[str, ...]) -> list[Path]:
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix in suffixes
        and (f"family={family}" in path.name or path.parent.name == family)
        and ".provenance." not in path.name
    )


def _rows_for_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported tabular file {path}")


def _compare_tabular(family: str, step: str, original: Path, reproduced: Path) -> dict[str, Any]:
    left, right = _rows_for_file(original), _rows_for_file(reproduced)
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return {"family": family, "step": step, "quantity": original.name, "n": max(len(left), len(right)), "max_abs": None, "max_rel": None, "criterion": "identical rows/columns", "status": "FAIL"}
    keys = [column for column in ("family", "format", "concept_id", "split", "lang", "row", "layer", "setting", "k", "metric", "target_lang", "tok_idx") if column in left.columns]
    if keys:
        left = left.sort_values(keys, kind="stable").reset_index(drop=True)
        right = right.sort_values(keys, kind="stable").reset_index(drop=True)
    max_abs = 0.0
    max_rel = 0.0
    equal = True
    tolerance = 1e-4 if step in {"pl_trial", "e8_trial"} else 0.0
    for column in left.columns:
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            finite = np.isfinite(av) & np.isfinite(bv)
            delta = np.abs(av - bv)
            if finite.any():
                max_abs = max(max_abs, float(np.max(delta[finite])))
                max_rel = max(max_rel, float(np.max(delta[finite] / np.maximum(np.abs(av[finite]), 1e-30))))
            if not np.allclose(av, bv, rtol=0.0, atol=tolerance, equal_nan=True):
                equal = False
        elif not a.fillna("<NA>").astype(str).equals(b.fillna("<NA>").astype(str)):
            equal = False
    criterion = "|Δ| ≤ 1e-4" if tolerance else "exact"
    return {"family": family, "step": step, "quantity": original.name, "n": len(left), "max_abs": max_abs, "max_rel": max_rel, "criterion": criterion, "status": "PASS" if equal else "FAIL"}


def _compare_arrays(family: str, step: str, original: Path, reproduced: Path) -> dict[str, Any]:
    left = np.load(original, mmap_mode="r", allow_pickle=False)
    right = np.load(reproduced, mmap_mode="r", allow_pickle=False)
    if left.shape != right.shape:
        return {"family": family, "step": step, "quantity": original.name, "n": min(left.size, right.size), "max_abs": None, "max_rel": None, "criterion": "same shape; relative error ≤ 1e-6", "status": "FAIL"}
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    delta = np.abs(a - b)
    max_abs = float(np.nanmax(delta)) if delta.size else 0.0
    max_rel = float(np.nanmax(delta / np.maximum(np.abs(a), 1e-30))) if delta.size else 0.0
    status = "PASS" if max_rel <= 1e-6 else "FAIL"
    return {"family": family, "step": step, "quantity": original.name, "n": int(a.size), "max_abs": max_abs, "max_rel": max_rel, "criterion": "relative error ≤ 1e-6", "status": status}


def compare_outputs() -> list[dict[str, Any]]:
    """Compare generated stored units against original same-step trial outputs."""
    base = REPO / "results/scale/_equiv_fwd"
    roots = {
        "e1": (REPO / "results/e1_r2", "e1"),
        "pd": (REPO / "results/pd", "pd"),
        "pl_trial": (REPO / "results/pl_trial2", "pl_trial"),
        "e8_trial": (REPO / "results/ps_trial", "ps_trial"),
    }
    results: list[dict[str, Any]] = []
    for family in FAMILIES:
        for step, (original_root, equiv_child) in roots.items():
            reproduced_root = base / family / equiv_child
            originals = _family_files(original_root, family, (".parquet", ".jsonl", ".npy"))
            for original in originals:
                relative = original.relative_to(original_root)
                reproduced = reproduced_root / relative
                if not reproduced.is_file():
                    results.append({"family": family, "step": step, "quantity": relative.as_posix(), "n": 0, "max_abs": None, "max_rel": None, "criterion": "matching stored unit exists", "status": "FAIL"})
                    continue
                if original.suffix == ".npy":
                    row = _compare_arrays(family, step, original, reproduced)
                else:
                    row = _compare_tabular(family, step, original, reproduced)
                    if step == "e1" and row["status"] == "FAIL":
                        row["criterion"] = "identical E1 gate/classes"
                    elif original.suffix == ".jsonl":
                        row["criterion"] = "identical generated strings/classes"
                results.append(row)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    from vilens.cli import setup_logging

    logger = setup_logging("scale_equiv_fwd", REPO / "logs")
    try:
        for family in FAMILIES:
            for _step, entrypoint, extra in STEPS:
                command = [sys.executable, entrypoint, "--config", args.config, *extra, "--model", family, "--equiv-fwd"]
                if args.preflight_only:
                    command.append("--preflight-only")
                _call(command, logger)
        if args.preflight_only:
            logger.info("forward replication preflight PASS; GPU checks skipped; no weights loaded")
            return 0
        rows = compare_outputs()
        output = REPO / "reports/scale/_equiv_fwd/forward_replication.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        failures = [row for row in rows if row["status"] != "PASS"]
        logger.info("replication rows=%d failures=%d csv=%s", len(rows), len(failures), output)
        return 2 if failures else 0
    except Exception:
        logger.exception("scale forward replication failed")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
