#!/datastore/luannt/.cache/sb/bin/python
"""Rerun original-model summaries in isolated roots and compare their CSVs exactly."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from vilens.config import load_config, study_models
from vilens.scale_analysis import apply_analysis_selection, input_family_key, resolve_analysis_scope, tier_labels
import pandas as pd


CSV_PATTERNS = (
    "checkpoint_h_*.csv", "E2-E5_*.csv", "E5_gate.csv",
    "R2_*.csv", "posthoc/A_*.csv", "posthoc/B_*.csv", "posthoc/C_*.csv",
    "E8_rates.csv", "E8_delta.csv", "E8_rate_ci.csv",
)
GROUPED_PATTERNS = ("checkpoint_h_*.csv", "E2-E5_*.csv", "E5_gate.csv", "R2_*.csv")
NOT_REGENERATED = {
    "posthoc/C_trial_gate.csv": "the C summary stage reclassifies saved arm generations and does not rerun the generation-time trial gate",
}
ORIGINAL_FAMILIES = ("gemma", "qwen", "llama")
EXISTING_EQUIV_NAMES = {
    "_equiv", "_equiv_ops67", "_equiv_ops67_retry", "_equiv_ops67_r3",
    "_equiv_ops69",
}
GENERATION_TIME_TABLE = "posthoc/C_trial_gate.csv"
SEEDED_REFERENCE: dict[str, str] = {}
SEEDED_FILES: dict[str, dict[str, Any]] = {}
_MANIFEST_WRITTEN_THIS_RUN = False
_GATE_MODE_ACTIVE = False
EXCLUDED_RUN_COLUMNS = {
    "code_tree_sha256", "git_commit", "git_dirty", "dirty", "dirty_flag",
    "timestamp", "created_at", "updated_at", "started_at", "ended_at",
    "created_utc", "updated_utc", "started_utc", "ended_utc", "run_id",
    "run_timestamp", "job_id", "slurm_job_id", "host", "hostname",
}
OPS68_JSON_EXCLUDED_KEYS = frozenset({
    "executed_commit", "wall_time_seconds", "peak_rss_bytes",
})
TOLERANCE_FILES = {
    "posthoc/A_summary.csv", "posthoc/A_vibase_curves.csv", "E5_gate.csv", "E8_delta.csv",
}
COMPARISON_TOLERANCE = 1e-6
PRIMARY_M1_INPUT_FORMATS = ("repetition", "translation", "cloze")
POSTHOC_C_SAVED_ARMS = (
    "raw_en", "raw_fr", "raw_zh", "raw_id",
    "norm_matched_fr", "norm_matched_zh", "norm_matched_id",
)
ANALYSIS_RESULT_TABLES = (
    ("scores.parquet", "core"), ("deltas.parquet", "core"),
    ("rise.parquet", "core"), ("rule_quantities.parquet", "core"),
    ("landmarks.parquet", "core"), ("holm_w_raw.parquet", "grouped Holm"),
    ("la.parquet", "core"), ("la_summary.parquet", "core"),
    ("core_summary.json", "core"), ("competence.parquet", "competence"),
    ("c1.parquet", "C1"),
)
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "ARROW_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)


def _utc_stamp() -> str:
    """Return a filesystem-safe UTC timestamp for preserved scratch files."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _equiv_name() -> str:
    """Require a caller-selected, safe equivalence scope name without a default."""
    name = os.environ.get("VIELENS_EQUIV_NAME")
    if name is None or not name.strip():
        raise ValueError("VIELENS_EQUIV_NAME or --scratch-name is mandatory")
    if not name.startswith("_equiv") or "/" in name or "\\" in name:
        raise ValueError(f"refusing existing equivalence tree or invalid name: {name!r}")
    if name in EXISTING_EQUIV_NAMES and not _GATE_MODE_ACTIVE:
        raise ValueError(f"refusing existing equivalence tree: {name!r}")
    return name


def _equiv_root() -> Path:
    """Resolve the report tree selected by the mandatory scratch name."""
    return (REPO / "reports/scale" / _equiv_name()).resolve()


def _equiv_results_root() -> Path:
    """Resolve the matching isolated result tree."""
    return REPO / "results/scale" / _equiv_name()


def _equiv_reports_root() -> Path:
    """Resolve the matching isolated report tree."""
    return _equiv_root()


def _assert_equiv_path(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(_equiv_root()):
        raise ValueError(f"seed target is outside reports/scale/_equiv* root ({_equiv_root()}): {path}")
    return resolved


def _assert_equiv_result_path(path: Path) -> Path:
    """Constrain copied result inputs to this run's isolated results tree."""
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(_equiv_results_root().resolve()):
        raise ValueError(
            f"seed target is outside results/scale/{_equiv_name()}: {path}"
        )
    return resolved


def _archive_path(path: Path) -> Path:
    """Move one existing equivalence scratch file into its timestamped sibling archive."""
    _assert_equiv_path(path)
    stamp = _utc_stamp()
    archive = path.parent / f"_prev_{stamp}"
    suffix = 1
    while archive.exists():
        archive = path.parent / f"_prev_{stamp}_{suffix}"
        suffix += 1
    archive.mkdir(parents=True)
    destination = archive / path.name
    shutil.move(str(path), str(destination))
    return destination


def _write_seed_manifest() -> None:
    """Persist hashes and file signatures for every seed written in this process."""
    global _MANIFEST_WRITTEN_THIS_RUN
    target = _equiv_root() / "seed_manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not _MANIFEST_WRITTEN_THIS_RUN:
        _archive_path(target)
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeded_files": [SEEDED_FILES[key] for key in sorted(SEEDED_FILES)],
    }
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _MANIFEST_WRITTEN_THIS_RUN = True


def _record_seed(target: Path, payload: bytes, *, source: Path | None = None) -> None:
    """Record a seed hash/signature at the time this run placed the target."""
    try:
        resolved = _assert_equiv_path(target)
    except ValueError:
        resolved = _assert_equiv_result_path(target)
    stat = resolved.stat()
    relative = resolved.relative_to(REPO.resolve()).as_posix()
    entry: dict[str, Any] = {
        "path": relative,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size": len(payload),
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
        "seeded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if source is not None:
        source_resolved = source.resolve(strict=True)
        entry.update({
            "source_path": source_resolved.relative_to(REPO.resolve()).as_posix(),
            "source_sha256": hashlib.sha256(source_resolved.read_bytes()).hexdigest(),
            "destination_path": relative,
            "destination_sha256": hashlib.sha256(payload).hexdigest(),
        })
    SEEDED_FILES[relative] = entry
    _write_seed_manifest()


def _seed_target(target: Path, payload: bytes, *, source: Path | None = None) -> Path:
    """Place a seed under _equiv, preserving any conflicting prior scratch output."""
    target = _assert_equiv_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if target.read_bytes() != payload:
            _archive_path(target)
            target.write_bytes(payload)
    elif target.exists():
        raise IsADirectoryError(f"seed target is not a regular file: {target}")
    else:
        target.write_bytes(payload)
    _record_seed(target, payload, source=source)
    return target


def _seed_result_copy(source: Path, target: Path) -> Path:
    """Copy one immutable source file into the isolated equivalence results tree."""
    source_root = (REPO / "results/analysis/m1/primary").resolve()
    source = source.resolve(strict=True)
    if not source.is_relative_to(source_root) or not source.is_file():
        raise ValueError(f"E2 source is outside the original primary M1 results: {source}")
    target = _assert_equiv_result_path(target)
    payload = source.read_bytes()
    source_hash = hashlib.sha256(payload).hexdigest()
    if target.is_file():
        existing = target.read_bytes()
        if hashlib.sha256(existing).hexdigest() != source_hash:
            raise FileExistsError(f"refusing to overwrite differing equivalence result seed: {target}")
    elif target.exists():
        raise IsADirectoryError(f"E2 seed target is not a regular file: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    destination_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    if destination_hash != source_hash:
        raise IOError(f"E2 seed hash mismatch for {source} -> {target}")
    _record_seed(target, payload, source=source)
    return target


def _seed_pd_inputs(labels: Sequence[str]) -> list[Path]:
    """Copy translation-matched P-D parquet/residual inputs read by C resummarize."""
    if not labels or any(label not in ORIGINAL_FAMILIES for label in labels):
        raise ValueError(f"P-D equivalence seeding accepts original family labels only: {labels!r}")
    source_root = (REPO / "results/pd").resolve()
    specs: list[tuple[Path, Path]] = []
    for label in labels:
        name = f"family={label}__format=translation__pass=pd__source=matched.parquet"
        source = source_root / name
        target = _equiv_results_root() / label / "pd" / name
        specs.extend(((source, target), (source.with_suffix(".resid.npy"), target.with_suffix(".resid.npy"))))
    missing = [str(source) for source, _target in specs if not source.is_file()]
    if missing:
        raise FileNotFoundError("missing required translation P-D inputs: " + ", ".join(missing))
    copied: list[Path] = []
    for source, target in specs:
        source = source.resolve(strict=True)
        if not source.is_relative_to(source_root) or not source.is_file():
            raise ValueError(f"P-D seed source is outside original results/pd: {source}")
        target = _assert_equiv_result_path(target)
        payload = source.read_bytes()
        source_hash = hashlib.sha256(payload).hexdigest()
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != source_hash:
                raise FileExistsError(f"refusing to overwrite differing P-D seed: {target}")
        elif target.exists():
            raise IsADirectoryError(f"P-D seed target is not a regular file: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        destination_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if destination_hash != source_hash:
            raise IOError(f"P-D seed hash mismatch for {source} -> {target}")
        _record_seed(target, payload, source=source)
        copied.append(target)
    return copied


def _seed_primary_m1_inputs(labels: Sequence[str]) -> list[Path]:
    """Seed every stored primary E2 M1 parquet read by C1 during CPU equivalence."""
    allowed = {"gemma", "qwen", "llama"}
    if not labels or any(label not in allowed for label in labels):
        raise ValueError(f"primary M1 seeding accepts original family labels only: {labels!r}")
    files: list[tuple[Path, Path]] = []
    for label in labels:
        for fmt in PRIMARY_M1_INPUT_FORMATS:
            name = f"family={label}__format={fmt}__pass=m1__source=primary.parquet"
            source = REPO / "results/analysis/m1/primary" / name
            target = _equiv_results_root() / label / "analysis/m1/primary" / name
            files.append((source, target))
    missing = [str(source) for source, _target in files if not source.is_file()]
    if missing:
        raise FileNotFoundError("missing required original E2 primary M1 inputs: " + ", ".join(missing))
    return [_seed_result_copy(source, target) for source, target in files]


def _seed_all_equiv_inputs(labels: Sequence[str], model_ids: Mapping[str, str]) -> list[Path]:
    """Seed every scoped CPU-stage input not produced earlier in the same run."""
    copied = _seed_primary_m1_inputs(labels)
    copied.extend(_seed_pd_inputs(labels))
    copied.extend(_seed_c_arm_inputs(labels))
    for label in labels:
        copied.extend(_seed_c_summary_inputs(label, model_ids[label]))
    return copied


def _seed_c_arm_inputs(labels: Sequence[str]) -> list[Path]:
    """Copy the saved post-hoc C generations needed by the CPU resummarizer."""
    allowed = {"gemma", "qwen", "llama"}
    if not labels or any(label not in allowed for label in labels):
        raise ValueError(f"post-hoc C arm seeding accepts original family labels only: {labels!r}")
    source_root = (REPO / "results/posthoc_c").resolve()
    files = [
        (
            source_root / f"family={label}__arm={arm}.jsonl",
            _equiv_results_root() / label / "posthoc_c" / f"family={label}__arm={arm}.jsonl",
        )
        for label in labels
        for arm in POSTHOC_C_SAVED_ARMS
    ]
    missing = [str(source) for source, _target in files if not source.is_file()]
    if missing:
        raise FileNotFoundError("missing required original post-hoc C arm inputs: " + ", ".join(missing))
    copied: list[Path] = []
    for source, target in files:
        source = source.resolve(strict=True)
        if not source.is_relative_to(source_root) or not source.is_file():
            raise ValueError(f"C arm source is outside the original post-hoc C results: {source}")
        target = _assert_equiv_result_path(target)
        payload = source.read_bytes()
        source_hash = hashlib.sha256(payload).hexdigest()
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != source_hash:
                raise FileExistsError(f"refusing to overwrite differing equivalence C-arm seed: {target}")
        elif target.exists():
            raise IsADirectoryError(f"C arm seed target is not a regular file: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        destination_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if destination_hash != source_hash:
            raise IOError(f"C arm seed hash mismatch for {source} -> {target}")
        _record_seed(target, payload, source=source)
        copied.append(target)
    return copied


def _seeded_only(path: Path) -> bool:
    """True only when a seeded target still has its seed-time bytes and file signature."""
    manifest_path = _equiv_root() / "seed_manifest.json"
    if not manifest_path.is_file():
        return False
    relpath = path.resolve().relative_to(REPO.resolve()).as_posix()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((item for item in manifest.get("seeded_files", []) if item.get("path") == relpath), None)
    if entry is None or not path.is_file():
        return False
    stat = path.stat()
    return (
        hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        and stat.st_size == entry["size"]
        and stat.st_mtime_ns == entry["mtime_ns"]
        and stat.st_ino == entry["inode"]
    )


def _mark_seed_status(row: dict[str, Any], reproduced: Path) -> None:
    """Mark a comparison as seeded-only when no stage rewrote its seeded output."""
    if _seeded_only(reproduced):
        row["status"] = "SEEDED_ONLY"


def _regenerated_after_seed(path: Path, entry: dict[str, Any]) -> bool:
    """Apply S6e's strict mtime-ns test to a seeded regenerated target."""
    return path.is_file() and path.stat().st_mtime_ns > int(entry["mtime_ns"])


def _nonvacuity_status(status: str, path: Path, entry: dict[str, Any]) -> str:
    """Fail closed when a seeded comparison target was not rewritten after seeding."""
    return status if _regenerated_after_seed(path, entry) else "NOT_REGENERATED"


def _reset_seed_state() -> None:
    """Start a fresh seed manifest for one runner invocation."""
    global _MANIFEST_WRITTEN_THIS_RUN
    SEEDED_FILES.clear()
    _MANIFEST_WRITTEN_THIS_RUN = False


def _read_dict_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        rows = list(reader)
    return header, rows


def _identity_for_rows(
    rows: Sequence[dict[str, str]], label: str, model_id: str
) -> tuple[str, str]:
    """Resolve a per-file model identifier from values present in the committed source."""
    candidates = ("family", "model_id", "model", "model_name", "hf_id")
    wanted = (label, model_id)
    for column in candidates:
        values = {str(row.get(column, "")) for row in rows}
        for value in wanted:
            if value in values:
                return column, value
    return "", ""


def _selected_rows(
    path: Path, label: str, model_id: str, identity: tuple[str, str] | None = None
) -> list[dict[str, str]]:
    _, rows = _read_dict_rows(path)
    column, value = identity if identity is not None else _identity_for_rows(rows, label, model_id)
    if not column:
        return []
    return [row for row in rows if row.get(column) == value]


def _cell_equal(left: str, right: str) -> bool:
    if left == right:
        return True
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return False
    if a != a and b != b:
        return True
    return a == b


def _is_semantic_flag_column(column: str) -> bool:
    """Keep flags and categorical outcomes exact, including numeric encodings."""
    lowered = column.lower()
    tokens = re.split(r"[^a-z0-9]+", lowered)
    exact_tokens = {
        "flag", "pass", "fail", "match", "class", "outcome", "status",
        "selected", "gate", "boolean", "valid", "eligible", "dominated", "verdict",
    }
    return any(token in exact_tokens for token in tokens) or lowered.startswith("is_")


def _numeric_pair(left: str, right: str) -> tuple[bool, float, float]:
    """Return whether both cells parse as numbers, treating paired NaNs as equal."""
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return False, 0.0, 0.0
    return True, a, b


def compare_csv(
    original: Path, reproduced: Path, label: str | None, model_id: str | None
) -> dict[str, Any]:
    original_header, original_all = _read_dict_rows(original)
    reproduced_header, reproduced_all = _read_dict_rows(reproduced)
    try:
        relative = original.relative_to(REPO / "reports").as_posix()
    except ValueError:
        parts = original.parts
        relative = Path(*parts[parts.index("reports") + 1:]).as_posix() if "reports" in parts else original.name
    original_comparable = [column for column in original_header if column not in EXCLUDED_RUN_COLUMNS]
    reproduced_comparable = [column for column in reproduced_header if column not in EXCLUDED_RUN_COLUMNS]
    excluded_columns = sorted((set(original_header) | set(reproduced_header)) & EXCLUDED_RUN_COLUMNS)
    identity_column, identity_value = ("", "")
    if label is None:
        left, right = original_all, reproduced_all
    else:
        identity_column, identity_value = _identity_for_rows(original_all, label, str(model_id))
        left = _selected_rows(original, label, str(model_id), (identity_column, identity_value))
        right = _selected_rows(reproduced, label, str(model_id), (identity_column, identity_value))
    keys = [key for key in ("family", "model_id", "model", "format", "condition", "fewshot_set", "pass", "source", "metric", "target_lang", "layer", "setting", "arm", "subset", "class", "language", "pooling", "term", "threshold") if key in original_comparable]
    sort_keys = keys or original_comparable
    left.sort(key=lambda row: tuple(row.get(key, "") for key in sort_keys))
    right.sort(key=lambda row: tuple(row.get(key, "") for key in sort_keys))
    n_exact_mismatch = abs(len(left) - len(right))
    n_within_tol = 0
    flag_mismatches = 0
    max_abs = 0.0
    if original_comparable != reproduced_comparable:
        n_exact_mismatch += len(set(original_comparable) ^ set(reproduced_comparable))
        if not n_exact_mismatch:
            n_exact_mismatch += 1
    for row_i in range(min(len(left), len(right))):
        for column in original_comparable:
            if column not in reproduced_comparable:
                continue
            a, b = left[row_i].get(column, ""), right[row_i].get(column, "")
            if _cell_equal(a, b):
                continue
            numeric, value_a, value_b = _numeric_pair(a, b)
            difference = abs(value_a - value_b) if numeric else 0.0
            if numeric and math.isfinite(difference):
                max_abs = max(max_abs, difference)
            may_tolerate = (
                relative in TOLERANCE_FILES
                and numeric
                and not _is_semantic_flag_column(column)
                and math.isfinite(difference)
                and difference <= COMPARISON_TOLERANCE
            )
            if may_tolerate:
                n_within_tol += 1
            else:
                n_exact_mismatch += 1
                if _is_semantic_flag_column(column):
                    flag_mismatches += 1
    empty = label is not None and (not identity_column or not left or not right)
    status = (
        "EMPTY" if empty else "FAIL" if n_exact_mismatch else
        "PASS_TOL" if n_within_tol else "PASS"
    )
    return {
        "file": relative, "label": label or "_group", "id_column": identity_column,
        "id_value": identity_value,
        "rows_original": len(left), "rows_reproduced": len(right),
        "cells": len(original_comparable) * max(len(left), len(right)),
        "n_exact_mismatch": n_exact_mismatch, "n_within_tol": n_within_tol,
        "max_abs_diff": max_abs, "excluded_columns": ";".join(excluded_columns),
        "compared_columns": ";".join(original_comparable), "flag_mismatches": flag_mismatches,
        "status": status,
    }


def _generation_time_verdict(table: str, family: str) -> str:
    """Allow the documented generation-time exception for exactly three rows."""
    if table != GENERATION_TIME_TABLE or family not in ORIGINAL_FAMILIES:
        raise ValueError(f"table is not eligible for generation-time non-applicability: {table}/{family}")
    return "NOT_APPLICABLE_GENERATION_TIME"


def _verify_nonregenerated_seed(original: Path, reproduced: Path, entry: dict[str, Any]) -> bool:
    """Verify an optional C trial-gate copy stayed byte-identical to its source."""
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    reproduced_hash = hashlib.sha256(reproduced.read_bytes()).hexdigest()
    if entry.get("source_sha256") != original_hash or entry.get("sha256") != reproduced_hash:
        raise ValueError(f"seeded C_trial_gate changed from original: {reproduced}")
    if reproduced_hash != original_hash:
        raise ValueError(f"seeded C_trial_gate changed from original: {reproduced}")
    return True


def _attach_comparison_results(
    required: Sequence[dict[str, str]], comparisons: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach a result to each required row; missing comparators fail closed."""
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in comparisons:
        table = str(row.get("table", row.get("file", "")))
        label = str(row.get("label", ""))
        indexed[(table, label)] = row
    attached: list[dict[str, Any]] = []
    for required_row in required:
        table = str(required_row.get("table", ""))
        label = str(required_row.get("label", ""))
        result = indexed.get((table, label))
        if result is None:
            result = {"file": table, "label": label, "status": "NOT COMPARED"}
        attached.append({**required_row, **result})
    return attached


def _manifest_entries() -> dict[str, dict[str, Any]]:
    manifest_path = _equiv_root() / "seed_manifest.json"
    if not manifest_path.is_file():
        return {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {str(row.get("path")): row for row in payload.get("seeded_files", [])}


def verify_hash_lock(lock_path: Path) -> list[str]:
    """Verify exactly the listed files in an explicit immutable-input lock."""
    lock = lock_path if lock_path.is_absolute() else REPO / lock_path
    payload = json.loads(lock.read_text(encoding="utf-8"))
    files = payload.get("files", [])
    paths = [str(row.get("path", "")) for row in files]
    if payload.get("file_count") != len(files) or not files:
        raise ValueError(f"hash lock file_count does not match its non-empty files list: {lock}")
    if len(set(paths)) != len(files) or any(not path for path in paths):
        raise ValueError(f"hash lock contains duplicate or empty paths: {lock}")
    if any(Path(path).is_absolute() or ".." in Path(path).parts for path in paths):
        raise ValueError(f"hash lock contains an unsafe repository-relative path: {lock}")
    selected = _equiv_name()
    allowed_roots = (f"results/scale/{selected}/", f"reports/scale/{selected}/")
    if any(not path.startswith(allowed_roots) for path in paths):
        raise ValueError(f"hash lock lists a file outside the selected scratch roots: {lock}")
    failures: list[str] = []
    for row in files:
        path = REPO / str(row["path"])
        if not path.is_file():
            failures.append(f"MISSING {row['path']}")
            continue
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != row.get("sha256"):
            failures.append(f"HASH_MISMATCH {row['path']}")
    if failures:
        raise RuntimeError("hash lock verification failed: " + "; ".join(failures))
    return paths


def derive_chain_table_rows(scratch_name: str | None = None) -> list[dict[str, str]]:
    """Derive the 32 legacy-to-scratch rows through the analysis scope resolvers."""
    import job_posthoc_ab as posthoc_ab
    from scripts import analyze_core

    selected_name = scratch_name or _equiv_name()
    prior_name = os.environ.get("VIELENS_EQUIV_NAME")
    prior_ab_scope = posthoc_ab._ACTIVE_SCOPE
    prior_core_scope = analyze_core._ACTIVE_SCOPE
    rows: list[dict[str, str]] = []
    try:
        os.environ["VIELENS_EQUIV_NAME"] = selected_name
        cfg = load_config(REPO / "configs/experiments.yaml")
        group_scope = apply_analysis_selection(
            cfg, None, repo=REPO, equiv_group=True,
        )[0]
        posthoc_ab._ACTIVE_SCOPE = group_scope
        analyze_core._ACTIVE_SCOPE = group_scope

        # These two frozen summaries are read through the post-hoc A/B resolver.
        frozen_group = posthoc_ab._frozen_summary_root()
        selected_group = group_scope.reports_root
        if selected_group is None:
            raise ValueError("equivalence group resolver returned no selected report root")
        for filename in ("E2-E5_rules.csv", "E2-E5_la_curves.csv"):
            rows.append({
                "table": f"legacy_chain/{(frozen_group / filename).relative_to(REPO).as_posix()}",
                "label": "_group",
                "original_path": (frozen_group / filename).relative_to(REPO).as_posix(),
                "expected_path": (selected_group / filename).relative_to(REPO).as_posix(),
                "format": "csv",
                "expected_verdict": "PASS|PASS_TOL",
                "reason": "OPS-59 comparison of grouped post-hoc A/B input through the installed equivalence scope",
            })

        # Grouped Checkpoint H reads each legacy family output through _family_root;
        # each model-local equivalence scope names the selected regenerated table.
        table_names = [name for name, _stage in ANALYSIS_RESULT_TABLES if name != "core_summary.json"]
        for family in ORIGINAL_FAMILIES:
            legacy_root = analyze_core._family_root(REPO, "primary", family)
            cfg_model = load_config(REPO / "configs/experiments.yaml")
            model_scope = apply_analysis_selection(
                cfg_model, family, repo=REPO, equiv=True,
            )[0]
            posthoc_ab._ACTIVE_SCOPE = model_scope
            selected_root = posthoc_ab._analysis_results_root(cfg_model) / f"family={family}"
            for filename in table_names:
                original = legacy_root / filename
                expected = selected_root / filename
                relative_original = original.relative_to(REPO).as_posix()
                rows.append({
                    "table": f"legacy_chain/{relative_original}",
                    "label": family,
                    "original_path": relative_original,
                    "expected_path": expected.relative_to(REPO).as_posix(),
                    "format": "json" if filename.endswith(".json") else "parquet",
                    "expected_verdict": "PASS|PASS_TOL",
                    "reason": "OPS-59 comparison of grouped Checkpoint H family input through the installed equivalence scope",
                })
        return rows
    finally:
        posthoc_ab._ACTIVE_SCOPE = prior_ab_scope
        analyze_core._ACTIVE_SCOPE = prior_core_scope
        if prior_name is None:
            os.environ.pop("VIELENS_EQUIV_NAME", None)
        else:
            os.environ["VIELENS_EQUIV_NAME"] = prior_name


def _chain_table_rows() -> list[dict[str, str]]:
    """Derive the current scratch's chain inventory from both analysis resolvers."""
    return derive_chain_table_rows()


def gate_input_missing() -> list[str]:
    """List missing required comparison inputs without running a comparator."""
    required_path = _equiv_root() / "required_tables.csv"
    if not required_path.is_file():
        return [required_path.relative_to(REPO).as_posix()]
    with required_path.open("r", encoding="utf-8", newline="") as stream:
        required = list(csv.DictReader(stream))
    missing: list[str] = []
    for row in required:
        original = REPO / row["original_path"]
        reproduced = REPO / row["expected_path"]
        if not original.is_file():
            missing.append(row["original_path"])
        # Amendment 1's three generation-time rows have no regenerated counterpart.
        if row["expected_verdict"] != "NOT_APPLICABLE_GENERATION_TIME" and not reproduced.is_file():
            missing.append(row["expected_path"])
    for row in _chain_table_rows():
        for key in ("original_path", "expected_path"):
            path = REPO / row[key]
            if not path.is_file():
                missing.append(row[key])
    return sorted(set(missing))


def run_gate_only(
    config: str,
    labels: Sequence[str],
    *,
    lock_path: Path,
    dry_run: bool = False,
    gate_commit: str = "unknown",
) -> int:
    """Verify an explicit immutable-input lock, then run only the comparison gate."""
    global _GATE_MODE_ACTIVE
    was_active = _GATE_MODE_ACTIVE
    _GATE_MODE_ACTIVE = True
    try:
        locked = verify_hash_lock(lock_path)
        missing = gate_input_missing()
        with (_equiv_root() / "required_tables.csv").open("r", encoding="utf-8", newline="") as stream:
            required = list(csv.DictReader(stream))
        chain = _chain_table_rows()
        required_count = len(required)
        chain_count = len(chain)
        amendment_count = sum(
            row.get("expected_verdict") == "NOT_APPLICABLE_GENERATION_TIME" for row in required
        )
        print(f"explicit hash lock: PASS ({len(locked)} files)", flush=True)
        print(
            f"gate dry-run inventory: required={required_count} amendment1={amendment_count} "
            f"chain={chain_count} missing={len(missing)}", flush=True,
        )
        incomplete = required_count != 99 or amendment_count != 3 or chain_count != 32
        if missing:
            for path in missing:
                print(f"MISSING {path}", flush=True)
            if dry_run:
                return 2
            raise FileNotFoundError(f"gate-only comparison inputs are missing: {len(missing)}")
        if dry_run:
            return 2 if incomplete else 0
        try:
            return run_gate(
                config,
                labels,
                gate_commit=gate_commit,
                gate_job=os.environ.get("SLURM_JOB_ID", "login"),
            )
        finally:
            verify_hash_lock(lock_path)
    finally:
        _GATE_MODE_ACTIVE = was_active


def _check_input_specs(specs: Sequence[tuple[str, str, str]]) -> list[str]:
    """Stat every resolved input and return missing paths in deterministic order."""
    missing = sorted({path for _stage, _family, path in specs if not (REPO / path).exists()})
    return missing


def run_family_logic_check(
    config: str,
    tier: str,
    *,
    repo: Path = REPO,
    tokenizer_loader: Any | None = None,
) -> tuple[Path, list[dict[str, str]]]:
    """Exercise family-keyed scale logic without loading weights or writing analysis outputs."""
    from vilens.analysis import m1
    from vilens.forward_scope import configure_forward_scope
    from vilens.models import load_tokenizer, model_entry
    from scripts import analyze_core, analyze_r2
    import job_posthoc_ab
    import job_posthoc_c

    cfg = load_config(repo / config)
    labels = tier_labels(cfg, tier)
    rows: list[dict[str, str]] = []

    def record(label: str, site: str, passed: bool, detail: str) -> None:
        rows.append({
            "tier": tier, "label": label, "site": site,
            "status": "PASS" if passed else "FAIL", "detail": detail,
        })

    for label in labels:
        family = input_family_key(cfg, label)
        try:
            forward_cfg, forward_family = configure_forward_scope(
                cfg, label, equiv_fwd=False, repo=repo
            )
            scope = resolve_analysis_scope(cfg, label, repo=repo)
            spec = model_entry(cfg, label)
            record(
                label, "forward/model scope",
                forward_family == family
                and forward_cfg["pd"]["families"] == [family]
                and spec.family == family
                and scope.family == scope.rng_key == family
                and scope.results_root == repo / "results/scale" / label,
                f"family={family}; output_root={scope.results_root}",
            )

            loader = tokenizer_loader or load_tokenizer
            tokenizer = loader(spec, spec.cache_dir)
            index = m1.vocabulary_prefix_index(tokenizer, family=family)
            prefix_ids = m1.prefix_token_ids(
                tokenizer, " test", family=family, language="en", prefix_index=index
            )
            unicode_id = m1.unicode_prefix_token_id(tokenizer, " 测试", family=family)
            lookup = m1._prefix_lookup_text("测试", family=family)
            reference_lookup = (
                "".join(m1._byte_to_unicode()[value] for value in "测试".encode("utf-8"))
                if family in {"llama", "qwen"}
                else "测试"
            )
            record(
                label, "M1 tokenizer family dispatch",
                bool(index) and bool(prefix_ids) and lookup == reference_lookup
                and (unicode_id is None or isinstance(unicode_id, int)),
                f"mapped_family={family}; prefix_ids={len(prefix_ids)}; unicode_id={unicode_id}",
            )
            batch_cfg = cfg["inference"]["batch_size"]
            pl_batch_cfg = cfg["pl"]["batch_size"]
            steer_batch_cfg = cfg["steering"]["batch_size"]
            record(
                label, "family-keyed configuration",
                family in batch_cfg and family in pl_batch_cfg and family in steer_batch_cfg,
                f"inference={batch_cfg.get(family)}; pl={pl_batch_cfg.get(family)}; steering={steer_batch_cfg.get(family)}",
            )
            eligibility = f"m1_eligible_{family}"
            record(
                label, "M1 eligibility manifest key",
                eligibility == f"m1_eligible_{spec.family}",
                eligibility,
            )
            la_key = str(cfg["analysis"]["la_random_key_template"]).format(
                family=family, format="repetition", layer=1
            )
            bootstrap_key = str(cfg["analysis"]["bootstrap_key_template"]).format(
                item_set="main", model=family, format="repetition"
            )
            r2_key = f"bootstrap|r2|{family}|repetition|last"
            steer_key = str(cfg["steering"]["random_key_template"]).format(
                family=family, layer=1
            )
            record(
                label, "keyed streams",
                la_key == f"la_random|{family}|repetition|1"
                and bootstrap_key == f"bootstrap|main|{family}|repetition"
                and r2_key == f"bootstrap|r2|{family}|repetition|last"
                and steer_key == f"steer_random|{family}|1",
                f"{bootstrap_key}; {la_key}; {r2_key}; {steer_key}",
            )
            previous_core = analyze_core._ACTIVE_SCOPE
            previous_r2 = analyze_r2._ACTIVE_SCOPE
            previous_ab = job_posthoc_ab._ACTIVE_SCOPE
            previous_c = job_posthoc_c._ACTIVE_SCOPE
            try:
                analyze_core._ACTIVE_SCOPE = scope
                analyze_r2._ACTIVE_SCOPE = scope
                job_posthoc_ab._ACTIVE_SCOPE = scope
                job_posthoc_c._ACTIVE_SCOPE = scope
                core_ok = (
                    analyze_core._family_key(cfg, label) == family
                    and analyze_core._m1_eligibility_column(cfg, label) == eligibility
                    and analyze_core._rng_model_value(spec.hf_id) == family
                )
                record(label, "core manifest and RNG resolvers", core_ok, f"eligibility={eligibility}; rng_family={family}")
                a6_key = str(cfg["analysis"]["la_random_key_template"]).format(
                    family=family, format="repetition", layer=1
                )
                record(label, "E5 A6 stream resolver", a6_key == la_key, a6_key)
                r2_ok = analyze_r2._rng_model(spec.hf_id) == family
                record(label, "R2 stream resolver", r2_ok, f"bootstrap|r2|{analyze_r2._rng_model(spec.hf_id)}|repetition|last")
                ab_ok = (
                    job_posthoc_ab._rng_model(label) == family
                    and job_posthoc_ab._rng_key(f"bootstrap|posthoc|{label}|repetition")
                    == f"bootstrap|posthoc|{family}|repetition"
                )
                record(label, "post-hoc A/B stream resolver", ab_ok, f"bootstrap|posthoc|{family}|repetition")
                c_ok = job_posthoc_c._rng_label(label) == family
                record(label, "post-hoc C stream resolver", c_ok, f"scale scope rng_key={family}")
                e8_path = repo / "derived/e8_order.jsonl"
                e8_families = {
                    str(json.loads(line).get("family", ""))
                    for line in e8_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
                record(label, "E8 order manifest lookup", family in e8_families, f"family={family}; manifest={e8_path.relative_to(repo)}")
            finally:
                analyze_core._ACTIVE_SCOPE = previous_core
                analyze_r2._ACTIVE_SCOPE = previous_r2
                job_posthoc_ab._ACTIVE_SCOPE = previous_ab
                job_posthoc_c._ACTIVE_SCOPE = previous_c
        except Exception as exc:
            record(label, "family logic call", False, f"{type(exc).__name__}: {exc}")

    output = repo / "reports/scale/family_logic_check.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    retained: list[dict[str, str]] = []
    if output.is_file():
        with output.open("r", encoding="utf-8", newline="") as stream:
            retained = [dict(row) for row in csv.DictReader(stream) if row.get("tier") != tier]
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("tier", "label", "site", "status", "detail"))
        writer.writeheader()
        writer.writerows([*retained, *rows])
    return output, rows


def _json_result_root_mapping(original: Path) -> tuple[str, str] | None:
    """Return the registered original-to-equivalence result-root mapping for JSON paths."""
    parts = original.parts
    try:
        index = parts.index("results")
    except ValueError:
        return None
    if tuple(parts[index:index + 3]) != ("results", "analysis", "primary"):
        return None
    family_part = parts[index + 3] if len(parts) > index + 3 else ""
    if not family_part.startswith("family="):
        return None
    family = family_part.split("=", 1)[1]
    if family not in ORIGINAL_FAMILIES:
        return None
    source_root = f"results/analysis/primary/family={family}/"
    target_root = (
        f"results/scale/{_equiv_name()}/{family}/analysis/primary/family={family}/"
    )
    return source_root, target_root


def _compare_json_table(original: Path, reproduced: Path) -> dict[str, Any]:
    """Compare JSON leaves exactly after applying only the OPS-68 metadata/root rules."""
    left = json.loads(original.read_text(encoding="utf-8"))
    right = json.loads(reproduced.read_text(encoding="utf-8"))
    root_mapping = _json_result_root_mapping(original)
    excluded_leaves: list[str] = []
    root_mapped_leaves: list[str] = []
    compared_leaves: list[str] = []
    mismatches: list[str] = []

    def compare(left_value: Any, right_value: Any, path: str) -> None:
        if isinstance(left_value, dict) and isinstance(right_value, dict):
            for key in sorted(set(left_value) | set(right_value), key=str):
                key_path = f"{path}.{key}" if path else str(key)
                if str(key) in OPS68_JSON_EXCLUDED_KEYS:
                    excluded_leaves.append(key_path)
                    continue
                if key not in left_value or key not in right_value:
                    mismatches.append(f"missing:{key_path}")
                    continue
                compare(left_value[key], right_value[key], key_path)
            return
        if isinstance(left_value, list) and isinstance(right_value, list):
            if len(left_value) != len(right_value):
                mismatches.append(f"list_length:{path}")
                return
            for index, (left_item, right_item) in enumerate(zip(left_value, right_value)):
                compare(left_item, right_item, f"{path}[{index}]")
            return
        compared_leaves.append(path)
        if isinstance(left_value, str) and isinstance(right_value, str) and root_mapping:
            source_root, target_root = root_mapping
            if left_value.startswith(source_root):
                root_mapped_leaves.append(path)
                left_value = target_root + left_value[len(source_root):]
        if type(left_value) is not type(right_value) or left_value != right_value:
            mismatches.append(path)

    compare(left, right, "")
    status = "PASS" if not mismatches else "FAIL"
    return {
        "rows_original": 1,
        "rows_reproduced": 1,
        "compared_columns": ";".join(compared_leaves),
        "excluded_leaves": ";".join(excluded_leaves),
        "root_mapped_leaves": ";".join(root_mapped_leaves),
        "max_abs_diff": "",
        "flag_mismatches": ";".join(mismatches),
        "status": status,
    }


def _compare_data_table(original: Path, reproduced: Path, file_type: str) -> dict[str, Any]:
    """Compare an intermediate parquet or JSON table exactly under OPS-59."""
    if file_type == "parquet":
        left = pd.read_parquet(original)
        right = pd.read_parquet(reproduced)
        excluded = sorted((set(left.columns) | set(right.columns)) & EXCLUDED_RUN_COLUMNS)
        left = left.drop(columns=excluded, errors="ignore")
        right = right.drop(columns=excluded, errors="ignore")
        if list(left.columns) != list(right.columns):
            return {"rows_original": len(left), "rows_reproduced": len(right), "compared_columns": ";".join(map(str, left.columns)), "max_abs_diff": 0.0, "flag_mismatches": "schema", "status": "FAIL"}
        try:
            pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True, check_like=False)
            status = "PASS"
            mismatch = ""
        except AssertionError as exc:
            status = "FAIL"
            mismatch = str(exc).splitlines()[0][:240]
        return {
            "rows_original": len(left), "rows_reproduced": len(right),
            "compared_columns": ";".join(map(str, left.columns)),
            "max_abs_diff": "", "flag_mismatches": mismatch, "status": status,
        }
    if file_type == "json":
        return _compare_json_table(original, reproduced)
    raise ValueError(f"unsupported required table format: {file_type}")


def _required_table_rows(labels: Sequence[str]) -> list[dict[str, str]]:
    """Build the complete report/result-table union required by registration §7."""
    if len(labels) != len(ORIGINAL_FAMILIES) or set(labels) != set(ORIGINAL_FAMILIES):
        raise ValueError(f"required-table inventory needs the original family set: {labels!r}")
    # Keep report row ordering canonical even when the configured family order differs.
    labels = ORIGINAL_FAMILIES
    reports_root = REPO / "reports"
    group_root = _equiv_reports_root() / "_group"
    grouped: set[str] = set()
    rows: list[dict[str, str]] = []

    def add(table: str, label: str, original: Path, reproduced: Path, kind: str,
            expected: str = "PASS|PASS_TOL", reason: str = "") -> None:
        rows.append({
            "table": table, "label": label,
            "original_path": original.relative_to(REPO).as_posix(),
            "expected_path": reproduced.relative_to(REPO).as_posix(),
            "format": kind, "expected_verdict": expected, "reason": reason,
        })

    for pattern in GROUPED_PATTERNS:
        for original in sorted(reports_root.glob(pattern)):
            relative = original.relative_to(reports_root).as_posix()
            if relative == GENERATION_TIME_TABLE:
                continue
            grouped.add(relative)
            add(relative, "_group", original, group_root / relative, "csv")

    for pattern in CSV_PATTERNS:
        for original in sorted(reports_root.glob(pattern)):
            relative = original.relative_to(reports_root).as_posix()
            if relative in grouped:
                continue
            if relative == GENERATION_TIME_TABLE:
                citation = (
                    "job_posthoc_c.py:998 (sole writer; generation-time branch); "
                    "reports/SCALE-S3b.md:42,292 (C resummarize exception; 7037 row NOT_REGENERATED)"
                )
                for family in labels:
                    add(
                        relative, family, original,
                        _equiv_reports_root() / family / relative,
                        "csv", "NOT_APPLICABLE_GENERATION_TIME", citation,
                    )
                continue
            for family in labels:
                add(relative, family, original, _equiv_reports_root() / family / relative, "csv")

    for family in labels:
        family_root = REPO / "results/analysis/primary" / f"family={family}"
        for name, stage in ANALYSIS_RESULT_TABLES:
            original = family_root / name
            target = _equiv_results_root() / family / "analysis/primary" / f"family={family}" / name
            add(f"analysis/primary/{family}/{name}", family, original, target,
                "json" if name.endswith(".json") else "parquet")

    return rows


def _required_table_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("table", "label", "original_path", "expected_path", "format", "expected_verdict", "reason")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _input_specs(config: str, labels: Sequence[str]) -> list[tuple[str, str, str]]:
    """Resolve pre-existing CPU-stage inputs with their stage-specific path roots."""
    cfg = load_config(REPO / config)
    from vilens.data import prompt_file_paths
    from scripts.analyze_core import _planned_primary_units, _primary_prompt_records, _primary_scope_ids

    specs: list[tuple[str, str, str]] = []

    def add(stage: str, family: str, path: Path) -> None:
        try:
            rel = path.resolve(strict=False).relative_to(REPO.resolve()).as_posix()
        except ValueError:
            rel = str(path)
        specs.append((stage, family, rel))

    add("config", "all", REPO / config)
    add("core/A/B", "all", REPO / "data/MANIFEST.sha256")
    add("core/A/B/C", "all", REPO / str(cfg["paths"]["concepts_jsonl"]))
    add("posthoc A/B", "all", REPO / "data/external/viLens-concepts/concepts.jsonl")
    add("posthoc A/B", "all", REPO / "derived/cognate_flags.jsonl")
    add("posthoc C", "all", REPO / "derived/target_forms.jsonl")
    prompt_paths = prompt_file_paths(cfg)
    for stem in cfg["pl"]["primary"]["files"]:
        prompt = Path(prompt_paths[str(stem)])
        add("posthoc A/B P-L unit plan", "all", prompt if prompt.is_absolute() else REPO / prompt)
    # Two frozen analysis helpers intentionally retain their OPS-67 legacy input roots.
    # They are read-only inputs to this run; all new writes remain in the selected r4 tree.
    add("posthoc A/B frozen summary (job_posthoc_ab.py:79)", "_group", REPO / "reports/scale/_equiv/_group/E2-E5_rules.csv")
    add("posthoc A/B frozen summary (job_posthoc_ab.py:79)", "_group", REPO / "reports/scale/_equiv/_group/E2-E5_la_curves.csv")
    for family in labels:
        legacy_root = REPO / "results/scale/_equiv" / family / "analysis/primary" / f"family={family}"
        for name, _stage in ANALYSIS_RESULT_TABLES:
            add("grouped Checkpoint H frozen input (scripts/analyze_core.py:1760)", family, legacy_root / name)

    primary_records = _primary_prompt_records(cfg, REPO)
    main_ids, _cognate_free_ids = _primary_scope_ids(REPO, cfg)
    selected_records = [row for row in primary_records if str(row.get("concept_id")) in main_ids]
    for family in labels:
        scope = apply_analysis_selection(cfg, family, repo=REPO, equiv=True)[0]
        # The CPU core/C1 stages consume the pre-existing E2 primary M1 parquets in this scope.
        for fmt in PRIMARY_M1_INPUT_FORMATS:
            name = f"family={family}__format={fmt}__pass=m1__source=primary.parquet"
            add("core/C1 M1 seed source", family, REPO / "results/analysis/m1/primary" / name)
            add("core/C1 M1 input", family, scope.results_root / "analysis/m1/primary" / name)
        # Post-hoc A/B reads the original P-L primary unit outputs through cfg.pl.results_dir.
        planned = _planned_primary_units(
            [row for row in selected_records if str(row.get("concept_id")) in main_ids],
            family, REPO / str(cfg["pl"]["results_dir"]),
        )
        for fmt, parquet in planned:
            if fmt not in {"repetition", "translation"}:
                continue
            for path in (
                parquet, parquet.with_name(parquet.stem + ".provenance.json"),
                parquet.with_suffix(".resid.npy"), parquet.with_suffix(".resid_index.jsonl"),
                parquet.with_suffix(".generations.jsonl"),
            ):
                add("posthoc A/B P-L primary", family, path)
        # E5/R2/A-B use original P-D matched and FLORES arrays; C uses the scoped translation copy.
        pd_root = REPO / str(cfg["pd"]["results_dir"])
        for fmt in ("repetition", "translation"):
            matched = pd_root / f"family={family}__format={fmt}__pass=pd__source=matched.parquet"
            add("E5/R2/posthoc A/B P-D", family, matched)
            add("E5/R2/posthoc A/B P-D", family, matched.with_suffix(".resid.npy"))
        flores = pd_root / f"family={family}__pass=pd__source=flores.parquet"
        add("R2 P-D FLORES", family, flores)
        for pooling in ("last", "mean"):
            add("R2 P-D FLORES", family, pd_root / f"family={family}__pass=pd__source=flores.{pooling}.npy")
        scoped_pd = scope.results_root / "pd"
        c_matched = scoped_pd / f"family={family}__format=translation__pass=pd__source=matched.parquet"
        add("C resummarize P-D", family, c_matched)
        add("C resummarize P-D", family, c_matched.with_suffix(".resid.npy"))
        for arm in POSTHOC_C_SAVED_ARMS:
            c_arm = REPO / "results/posthoc_c" / f"family={family}__arm={arm}.jsonl"
            add("C resummarize saved arm", family, scope.results_root / "posthoc_c" / c_arm.name)
            add("C resummarize seed source", family, c_arm)
        for name in ("C_rates.csv", "C_delta.csv", "C_contrasts.csv", "C_norms.csv"):
            source = REPO / "reports/posthoc" / name
            add("C resummarize reference", family, scope.reports_root / "posthoc" / name)
            add("C resummarize seed source", family, source)

    # Every original comparator is an input to the final gate and must exist before the run.
    for row in _required_table_rows(labels):
        add("original comparator", row["label"], REPO / row["original_path"])
    return list(dict.fromkeys(specs))


def _write_input_check(config: str, labels: Sequence[str]) -> tuple[Path, list[str]]:
    specs = _input_specs(config, labels)
    missing = set(_check_input_specs(specs))
    output = _equiv_root() / "input_check.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("stage", "family", "path", "exists"))
        writer.writeheader()
        for stage, family, path in specs:
            writer.writerow({"stage": stage, "family": family, "path": path, "exists": "yes" if path not in missing else "no"})
    required = _required_table_rows(labels)
    _required_table_csv(_equiv_root() / "required_tables.csv", required)
    return output, sorted(missing)


def _scale_input_specs(config: str, *, pre_b: bool = False) -> list[dict[str, str]]:
    """Inventory scale P-L/P-D inputs and planned producer-consumer path edges."""
    cfg = load_config(REPO / config)
    from scripts.analyze_core import _planned_primary_units, _primary_prompt_records
    from vilens.config import scale_paths
    from vilens.scale_analysis import input_family_key

    records = _primary_prompt_records(cfg, REPO)
    rows: list[dict[str, str]] = []
    path_cfg = dict(cfg)
    if pre_b:
        path_cfg["scale"] = {"models": {}}

    def add(
        stage: str, label: str, kind: str, producer: str, producer_path: Path,
        consumer: str, consumer_path: Path, *, check_disk: bool,
    ) -> None:
        relative = consumer_path.relative_to(REPO).as_posix()
        actual_path = consumer_path
        if kind == "pre-existing" and family_key != input_family_key(cfg, label):
            actual_path = consumer_path.with_name(consumer_path.name.replace(f"family={family_key}", f"family={input_family_key(cfg, label)}"))
        rows.append({
            "stage": stage,
            "label": label,
            "tier": str(cfg["scale"]["models"][label]["role"]),
            "kind": kind,
            "producer": producer,
            "producer_path": producer_path.relative_to(REPO).as_posix(),
            "consumer": consumer,
            "consumer_path": relative,
            "actual_path": actual_path.relative_to(REPO).as_posix(),
            "disk_status": ("PRESENT" if consumer_path.is_file() else "MISSING") if check_disk else "NOT_CHECKED",
            "actual_status": ("PRESENT" if actual_path.is_file() else "MISSING") if check_disk else "NOT_CHECKED",
            "agreement": "MATCH" if producer_path == consumer_path else "MISMATCH",
        })

    for label, entry in cfg["scale"]["models"].items():
        label = str(label)
        family_key = label if pre_b else input_family_key(cfg, label)
        results_root = REPO / scale_paths(dict(cfg), label)["results"]
        pl_root = results_root / "pl"
        pd_root = results_root / "pd"
        planned = _planned_primary_units(records, label, pl_root, path_cfg)
        for _fmt, parquet in planned:
            for suffix in (
                "", ".provenance.json", ".resid.npy", ".resid_index.jsonl",
                ".answer_topk.jsonl", ".generations.jsonl",
            ):
                path = parquet if not suffix else parquet.with_suffix(suffix)
                add("E2 M1", label, "pre-existing", "P-L", path, "E2 M1", path, check_disk=True)

        for fmt in ("repetition", "translation"):
            parquet = pd_root / f"family={family_key}__format={fmt}__pass=pd__source=matched.parquet"
            for path in (parquet, parquet.with_suffix(".resid.npy")):
                add("core/A-B/R2/E5", label, "pre-existing", "P-D", path, "core/A-B/R2/E5", path, check_disk=True)
        flores = pd_root / f"family={family_key}__pass=pd__source=flores.parquet"
        for path in (flores, pd_root / f"family={family_key}__pass=pd__source=flores.mean.npy", pd_root / f"family={family_key}__pass=pd__source=flores.last.npy"):
            add("R2", label, "pre-existing", "P-D", path, "R2", path, check_disk=True)

        analysis_root = results_root / "analysis/primary" / f"family={label}"
        for fmt in ("repetition", "translation", "cloze"):
            m1 = results_root / "analysis/m1/primary" / f"family={label}__format={fmt}__pass=m1__source=primary.parquet"
            add("core/C1", label, "intermediate", "E2 M1", m1, "core/C1", m1, check_disk=False)
        for name, _stage in ANALYSIS_RESULT_TABLES:
            path = analysis_root / name
            add("grouped Checkpoint H/Holm", label, "intermediate", "core", path, "grouped Checkpoint H/Holm", path, check_disk=False)
        for name in ("rise.parquet", "la.parquet", "la_summary.parquet", "competence.parquet"):
            path = analysis_root / name
            add("post-hoc A/B", label, "intermediate", "core/competence", path, "post-hoc A/B", path, check_disk=False)
        for report in ("E2-E5_rules.csv", "E2-E5_la_curves.csv", "E2-E5_e5.csv", "E5_gate.csv"):
            path = REPO / "reports/scale" / label / report
            add("grouped Checkpoint H/Holm/R2/E5", label, "intermediate", "core", path, "grouped Checkpoint H/Holm/R2/E5", path, check_disk=False)

    return rows


def _write_scale_input_check(config: str, *, pre_b: bool) -> tuple[Path, list[dict[str, str]]]:
    """Write the scale-label input and producer-consumer audit table."""
    rows = _scale_input_specs(config, pre_b=pre_b)
    output = REPO / "reports/scale" / ("scale_input_check_preB.csv" if pre_b else "scale_input_check.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("stage", "label", "tier", "kind", "producer", "producer_path", "consumer", "consumer_path", "actual_path", "disk_status", "actual_status", "agreement")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output, rows


def _call(args: list[str], timeout_s: int = 36_000) -> None:
    print("RUN " + json.dumps(args), flush=True)
    logging.info("starting stage: %s", json.dumps(args))
    completed = subprocess.run(
        [sys.executable, *args], cwd=REPO, env=os.environ.copy(), timeout=timeout_s, check=False
    )
    if completed.returncode:
        raise RuntimeError(f"stage exited {completed.returncode}: {args[0]}")
    logging.info("finished stage: %s", args[0])


def _seed_e5_gate_input(label: str) -> Path:
    """Copy the regenerated grouped E5 gate rows into one isolated label root."""
    source = _equiv_reports_root() / "_group/E5_gate.csv"
    target = _equiv_reports_root() / label / "E5_gate.csv"
    if not source.is_file():
        raise FileNotFoundError(f"missing regenerated grouped E5 gate source: {source}")
    return _seed_label_csv(source, target, label, label)


def _archive_generated_target(path: Path) -> None:
    """Preserve an earlier generated scratch result before writing its replacement."""
    _assert_equiv_path(path)
    if path.is_file():
        _archive_path(path)
    elif path.exists():
        raise IsADirectoryError(f"generated target is not a regular file: {path}")


def _run_e5_gate(
    config: str,
    *,
    labels: Sequence[str] | None = None,
    output_label: str = "_group",
) -> Path:
    """Run frozen A6 on stored P-D arrays and write only into the equivalence scratch tree."""
    from scripts.a6_directions import collect_a6, write_report

    cfg = load_config(REPO / config)
    if labels is not None:
        cfg = dict(cfg)
        cfg["pd"] = dict(cfg["pd"])
        cfg["pd"]["families"] = list(labels)
    output_root = _equiv_reports_root() / output_label
    csv_path = _assert_equiv_path(output_root / "E5_gate.csv")
    md_path = _assert_equiv_path(output_root / "E5_gate.md")
    output_root.mkdir(parents=True, exist_ok=True)
    _archive_generated_target(csv_path)
    _archive_generated_target(md_path)
    frame = collect_a6(cfg, repo=REPO)
    write_report(frame, report_md=md_path, report_csv=csv_path)
    return csv_path


def _seed_label_csv(source: Path, target: Path, label: str, model_id: str) -> Path:
    """Copy a frozen summary input into one isolated label root, filtered to that label."""
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    key = "family" if "family" in fields else "model" if "model" in fields else None
    selected = rows if key is None else [row for row in rows if row.get(key) == (label if key == "family" else model_id)]
    if not selected:
        raise ValueError(f"no {label} rows in frozen summary input {source}")
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(selected)
    payload = buffer.getvalue().encode("utf-8")
    return _seed_target(target, payload, source=source)


def _seed_group_checkpoint_inputs(label: str, model_id: str) -> None:
    group_root = _equiv_reports_root() / "_group"
    label_root = _equiv_reports_root() / label
    for name in ("E2-E5_rules.csv", "E2-E5_la_curves.csv", "E2-E5_e5.csv"):
        _seed_label_csv(group_root / name, label_root / name, label, model_id)


def _seed_c_summary_inputs(label: str, model_id: str) -> list[Path]:
    source_root = REPO / "reports/posthoc"
    target_root = _equiv_reports_root() / label / "posthoc"
    copied: list[Path] = []
    for name in ("C_rates.csv", "C_delta.csv", "C_contrasts.csv", "C_norms.csv"):
        copied.append(_seed_label_csv(source_root / name, target_root / name, label, model_id))
    return copied


def _run_original_label_core(label: str, config: str) -> None:
    common = ["--config", config, "--model", label, "--equiv"]
    _seed_e5_gate_input(label)
    _call(["job_analyze_core.py", *common, "--confirm-checkpoint-h", "--stages", "core", "competence", "c1"])


def _run_original_label_posthoc(label: str, config: str, model_id: str) -> None:
    common = ["--config", config, "--model", label, "--equiv"]
    _call(["job_posthoc_ab.py", *common])


def _run_e8_summary(config: str, label: str) -> None:
    """Run the stored-output E8 summary for one original model in its equiv root."""
    _call(["scripts/e8_summary.py", "--config", config, "--model", label, "--equiv"])


def _set_stage_threads(stage: str, values: dict[str, str] | None = None) -> None:
    """Set and log the documented thread environment for one rerun stage."""
    selected = values or {
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }
    os.environ.update(selected)
    detail = ",".join(f"{key}={os.environ.get(key, '')}" for key in THREAD_ENV_KEYS)
    logging.info("stage thread environment stage=%s %s torch_threads=not explicitly set", stage, detail)
    print(f"THREAD_ENV stage={stage} {detail} torch_threads=not explicitly set", flush=True)


def run_rerun_failed(config: str, labels: Sequence[str]) -> int:
    """Rerun only the stages with recorded equivalence differences, then compare."""
    cfg = load_config(REPO / config)
    originals = study_models(cfg)
    _set_stage_threads("E5_gate_grouped", {
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    })
    _run_e5_gate(config)
    for label in labels:
        _set_stage_threads(f"posthoc_AB:{label}", {
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
        })
        _run_original_label_posthoc(label, config, str(originals[label]["hf_id"]))
    for label in labels:
        _set_stage_threads(f"E8_summary:{label}", {
            "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
        })
        _run_e8_summary(config, label)
    return run_gate(config, labels)


def _run_r2_group(config: str) -> None:
    """Run the original cross-family R2 computation once into the grouped scratch root."""
    output_root = _equiv_reports_root() / "_group"
    for name in ("R2.md", "R2_directions.csv", "R2_classification.csv", "R2_alignment.csv"):
        _archive_generated_target(output_root / name)
    _call(["job_r2_directions.py", "--config", config, "--equiv-group"])


def _run_original_label_post_r2(label: str, config: str, model_id: str) -> None:
    common = ["--config", config, "--model", label, "--equiv"]
    _run_e8_summary(config, label)
    _call(["scripts/e8_rate_ci.py", *common])
    _seed_c_arm_inputs((label,))
    _seed_c_summary_inputs(label, model_id)
    _call(["job_posthoc_c.py", *common, "--resummarize"])


def _run_post_smoke(cfg: dict[str, Any], config: str, label: str) -> None:
    """Run one original model's stored-output stages after grouped R2 has been smoked."""
    originals = study_models(cfg)
    if label not in {"gemma", "qwen", "llama"}:
        raise ValueError(f"post-stage smoke accepts original labels only: {label}")
    model_id = str(originals[label]["hf_id"])
    _seed_group_checkpoint_inputs(label, model_id)
    print(f"R2 skipped for {label}: R2 is a grouped cross-family stage; run --stages smoke-r2-group once.", flush=True)
    common = ["--config", config, "--model", label, "--equiv"]
    report_root = _equiv_reports_root() / label
    for name in ("E8_rates.csv", "E8_delta.csv", "E8.md", "E8_rate_ci.csv", "E8_rate_ci.md"):
        _archive_generated_target(report_root / name)
    _run_e8_summary(config, label)
    _call(["scripts/e8_rate_ci.py", *common])
    _seed_c_summary_inputs(label, model_id)
    _call(["job_posthoc_c.py", *common, "--resummarize"])


def _run_c_smoke(cfg: dict[str, Any], config: str, label: str) -> None:
    """Prepare only C's per-label references and run its stored-generation summary."""
    originals = study_models(cfg)
    if label not in {"gemma", "qwen", "llama"}:
        raise ValueError(f"C smoke accepts original labels only: {label}")
    model_id = str(originals[label]["hf_id"])
    _seed_c_summary_inputs(label, model_id)
    common = ["--config", config, "--model", label, "--equiv"]
    e8_rates = _equiv_reports_root() / label / "E8_rates.csv"
    if not e8_rates.is_file():
        _run_e8_summary(config, label)
    _call(["job_posthoc_c.py", *common, "--resummarize"])


def run_gate(
    config: str,
    labels: Sequence[str],
    *,
    gate_commit: str = "unknown",
    gate_job: str = "login",
) -> int:
    cfg = load_config(REPO / config)
    originals = study_models(cfg)
    required_path = _equiv_root() / "required_tables.csv"
    if not required_path.is_file():
        raise FileNotFoundError(f"required-table inventory is missing: {required_path}")
    with required_path.open("r", encoding="utf-8", newline="") as stream:
        required = list(csv.DictReader(stream))
    chain = _chain_table_rows()
    required_all = required + chain
    comparisons: list[dict[str, Any]] = []
    seeded = _manifest_entries()
    for item in required_all:
        table, label = item["table"], item["label"]
        original = REPO / item["original_path"]
        reproduced = REPO / item["expected_path"]
        if item["expected_verdict"] == "NOT_APPLICABLE_GENERATION_TIME":
            status = _generation_time_verdict(table, label)
            if reproduced.exists():
                entry = seeded.get(reproduced.relative_to(REPO).as_posix())
                if entry is None:
                    raise ValueError(f"unexpected C_trial_gate target without seed provenance: {reproduced}")
                _verify_nonregenerated_seed(original, reproduced, entry)
            row: dict[str, Any] = {
                "file": table, "label": label, "original_path": item["original_path"],
                "reproduced_path": item["expected_path"], "rows_original": "", "rows_reproduced": "",
                "compared_columns": "", "max_abs_diff": "", "flag_mismatches": "",
                "regenerated_after_seed": "not applicable", "status": status,
            }
            comparisons.append(row)
            continue

        if not original.is_file() or not reproduced.is_file():
            comparisons.append({
                "file": table, "label": label, "original_path": item["original_path"],
                "reproduced_path": item["expected_path"], "rows_original": "" if not original.exists() else "present",
                "rows_reproduced": "" if not reproduced.exists() else "present",
                "compared_columns": "", "max_abs_diff": "", "flag_mismatches": "missing original or regeneration",
                "regenerated_after_seed": "no", "status": "MISSING",
            })
            continue
        if item["format"] == "csv":
            model_id = None if label == "_group" else str(originals[label]["hf_id"])
            result = compare_csv(original, reproduced, None if label == "_group" else label, model_id)
        else:
            result = _compare_data_table(original, reproduced, item["format"])
        seed_entry = seeded.get(reproduced.relative_to(REPO).as_posix())
        regenerated = "not seeded"
        if seed_entry is not None:
            regenerated = "yes" if _regenerated_after_seed(reproduced, seed_entry) else "no"
            result["status"] = _nonvacuity_status(str(result["status"]), reproduced, seed_entry)
        comparisons.append({
            **result, "file": table, "label": label,
            "original_path": item["original_path"], "reproduced_path": item["expected_path"],
            "compared_columns": result.get("compared_columns", ""),
            "max_abs_diff": result.get("max_abs_diff", ""),
            "flag_mismatches": result.get("flag_mismatches", ""),
            "regenerated_after_seed": regenerated,
        })

    rows = _attach_comparison_results(required_all, comparisons)
    inventory_issues: list[str] = []
    if len(required) != 99:
        inventory_issues.append(f"required rows={len(required)} expected=99")
    if sum(row.get("expected_verdict") == "PASS|PASS_TOL" for row in required) != 96:
        inventory_issues.append("required PASS|PASS_TOL rows must equal 96")
    if sum(row.get("expected_verdict") == "NOT_APPLICABLE_GENERATION_TIME" for row in required) != 3:
        inventory_issues.append("Amendment 1 rows must equal 3")
    if any(row.get("expected_verdict") not in {"PASS|PASS_TOL", "NOT_APPLICABLE_GENERATION_TIME"} for row in required):
        inventory_issues.append("required inventory contains an unsupported expected verdict")
    if len(chain) != 32:
        inventory_issues.append(f"chain rows={len(chain)} expected=32")
    row_keys = [(str(row.get("table", "")), str(row.get("label", ""))) for row in required_all]
    if len(set(row_keys)) != len(row_keys):
        inventory_issues.append("duplicate expected (table, label) keys")
    if len(rows) != 131:
        inventory_issues.append(f"emitted comparison rows={len(rows)} expected=131")
    if any(row.get("status") == "NOT COMPARED" for row in rows):
        inventory_issues.append("one or more expected rows have no comparison result")
    if inventory_issues:
        rows.append({
            "table": "COMPARATOR_INVENTORY", "label": "_comparator",
            "expected_verdict": "COMPLETE", "status": "INCOMPLETE_INVENTORY",
            "reason": "; ".join(inventory_issues),
        })
    output = REPO / "reports/scale/_equiv_ops67/equivalence.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "table", "label", "original_path", "reproduced_path", "rows_original", "rows_reproduced",
        "compared_columns", "excluded_leaves", "root_mapped_leaves", "max_abs_diff", "flag_mismatches", "regenerated_after_seed",
        "expected_verdict", "reason", "status",
    )
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    accepted = {"PASS", "PASS_TOL", "NOT_APPLICABLE_GENERATION_TIME"}
    failures = [row for row in rows if row["status"] not in accepted or row.get("status") != row.get("expected_verdict") and row.get("status") not in {"PASS", "PASS_TOL"}]
    md = [
        "# OPS-67 original-model equivalence — SCALE-S6l", "",
        f"Comparator job `{gate_job}` used gate commit `{gate_commit}` on producer outputs in `{_equiv_name()}`. "
        "Part R restored `reports/scale/_equiv/seed_manifest.json` from commit `75f2ed3`; the overwritten "
        "November 1 bytes are preserved at `reports/scale/_equiv_ops67_r3/legacy_equiv_seed_manifest_s6d_overwrite.json`. "
        "The generation-time C trial-gate exception follows S6e Amendment 1: "
        "`job_posthoc_c.py:998` is its sole writer, `--resummarize` does not reach that writer, and S3b "
        "records `NOT_REGENERATED` at `reports/SCALE-S3b.md:292` with the reason at line 42. No CPU stage reads it. "
        f"The three C trial-gate rows alone are `NOT_APPLICABLE_GENERATION_TIME`. The {len(chain)} derived chain rows "
        "compare legacy `_equiv` inputs consumed by grouped Checkpoint H and post-hoc A/B with this scratch's counterparts.",
        "", f"Required rows: {len(required)}; chain rows: {len(chain)}; failures: {len(failures)}.",
        f"Inventory: {'INCOMPLETE_INVENTORY' if inventory_issues else 'COMPLETE'}.", "",
        "| Table | Family/group | Expected | Verdict | Regenerated after seed | Rows original/new | Excluded JSON leaves | Root-mapped JSON leaves | Max numeric difference |",
        "|---|---|---|---|---:|---:|---|---|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row.get('table')} | {row.get('label')} | {row.get('expected_verdict')} | {row.get('status')} | "
            f"{row.get('regenerated_after_seed', '')} | {row.get('rows_original', '')}/{row.get('rows_reproduced', '')} | "
            f"{row.get('excluded_leaves', '')} | {row.get('root_mapped_leaves', '')} | "
            f"{row.get('max_abs_diff', '')} |"
        )
    (output.parent / "equivalence.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"equivalence gate: required={len(required)} chain={len(chain)} failures={len(failures)} output={output}", flush=True)
    return 1 if failures else 0


def run_cpu_stages(config: str, labels: Sequence[str]) -> int:
    """Regenerate grouped gates, model-local summaries, and cross-family R2 once."""
    cfg = load_config(REPO / config)
    originals = study_models(cfg)
    _seed_all_equiv_inputs(labels, {label: str(originals[label]["hf_id"]) for label in labels})
    _run_e5_gate(config)
    for label in labels:
        _run_original_label_core(label, config)
    _call([
        "scripts/analyze_core.py", "--config", config, "--source", "primary",
        "--confirm-checkpoint-h", "--stages", "checkpoint_h", "--equiv-group",
    ])
    for label in labels:
        model_id = str(originals[label]["hf_id"])
        _seed_group_checkpoint_inputs(label, model_id)
        _run_original_label_posthoc(label, config, model_id)
    _run_r2_group(config)
    for label in labels:
        model_id = str(originals[label]["hf_id"])
        _run_original_label_post_r2(label, config, model_id)
    return run_gate(config, labels)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--scratch-name", help="mandatory fresh isolated _equiv* output directory name")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--check-family-logic", action="store_true", help="exercise scale family-keyed logic without weights")
    parser.add_argument("--tier", choices=("large", "small"), help="registered scale tier for the family-logic check")
    parser.add_argument("--check-inputs", action="store_true", help="stat all frozen CPU-stage inputs and comparator sources")
    parser.add_argument("--scale-inputs", action="store_true", help="audit registered scale-label input routing")
    parser.add_argument("--pre-b", action="store_true", help="write the pre-fix scale input audit filename")
    parser.add_argument("--stages", choices=("all", "gpu", "cpu", "compare", "gate", "c-smoke", "smoke-post", "smoke-r2-group", "rerun-failed"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="stat-only validation for gate-only mode")
    parser.add_argument("--lock-file", type=Path, help="explicit SHA-256 lock for gate-only inputs")
    parser.add_argument("--model", help="original family label for a smoke stage")
    args = parser.parse_args(argv)
    if args.scratch_name is not None:
        os.environ["VIELENS_EQUIV_NAME"] = args.scratch_name
    global _GATE_MODE_ACTIVE
    _GATE_MODE_ACTIVE = args.stages == "gate"
    if not args.check_family_logic:
        try:
            _equiv_name()
        except ValueError as exc:
            parser.error(str(exc))
    if args.check_family_logic:
        if args.tier is None:
            parser.error("--check-family-logic requires --tier large|small")
        if args.check_inputs or args.scale_inputs or args.preflight_only or args.lock_file is not None:
            parser.error("--check-family-logic cannot be combined with input, preflight or lock flags")
        try:
            output, rows = run_family_logic_check(args.config, args.tier)
        except Exception:
            logging.exception("family-logic check failed")
            return 1
        failed = [row for row in rows if row["status"] != "PASS"]
        print(
            f"family-logic check: {'PASS' if not failed else 'FAIL'}; tier={args.tier}; "
            f"labels={len({row['label'] for row in rows})}; rows={len(rows)}; output={output}",
            flush=True,
        )
        for row in failed:
            print(f"FAIL {row['label']} {row['site']}: {row['detail']}", flush=True)
        return 0 if not failed else 2
    if args.tier is not None:
        parser.error("--tier is supported only with --check-family-logic")
    if args.check_inputs and args.preflight_only:
        parser.error("--check-inputs cannot be combined with --preflight-only")
    if args.scale_inputs and not args.check_inputs:
        parser.error("--scale-inputs requires --check-inputs")
    if args.pre_b and not args.scale_inputs:
        parser.error("--pre-b requires --scale-inputs")
    if args.dry_run and args.stages != "gate":
        parser.error("--dry-run is supported only with --stages gate")
    if args.stages == "gate" and args.preflight_only:
        parser.error("--preflight-only cannot be combined with --stages gate")
    if args.stages == "gate" and args.lock_file is None:
        parser.error("--stages gate requires an explicit --lock-file")
    if args.stages != "gate" and args.lock_file is not None:
        parser.error("--lock-file is supported only with --stages gate")
    selected_name = args.scratch_name or os.environ.get("VIELENS_EQUIV_NAME")
    if args.stages != "gate" and selected_name in EXISTING_EQUIV_NAMES:
        parser.error("analysis stages require a fresh equivalence scratch name")
    log_dir = REPO / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"scale_equiv_{os.environ.get('SLURM_JOB_ID', 'login')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=(logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")),
    )
    cfg = load_config(REPO / args.config)
    labels = [str(value) for value in cfg["pd"]["families"]]
    if args.scale_inputs:
        output, rows = _write_scale_input_check(args.config, pre_b=args.pre_b)
        missing = sum(row["kind"] == "pre-existing" and row["disk_status"] != "PRESENT" for row in rows)
        disagreement = sum(row["agreement"] != "MATCH" for row in rows)
        print(
            f"scale input check: rows={len(rows)} missing_preexisting={missing} "
            f"producer_consumer_disagreements={disagreement} output={output}", flush=True,
        )
        return 0 if args.pre_b or (not missing and not disagreement) else 2
    if set(labels) != {"gemma", "qwen", "llama"}:
        parser.error("equivalence gate requires the three original family labels")
    _reset_seed_state()
    if args.check_inputs:
        output, missing = _write_input_check(args.config, labels)
        print(f"input check: {'ALL PRESENT' if not missing else 'MISSING'}; rows={len(_input_specs(args.config, labels))}; output={output}", flush=True)
        for path in missing:
            print(f"MISSING {path}", flush=True)
        return 0 if not missing else 2
    if args.stages == "gate":
        try:
            commit = "dry-run"
            if not args.dry_run:
                commit = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=REPO, check=True,
                    capture_output=True, text=True,
                ).stdout.strip()
            return run_gate_only(
                args.config, labels, lock_path=args.lock_file,
                dry_run=args.dry_run, gate_commit=commit,
            )
        except Exception:
            logging.exception("gate-only comparison failed")
            return 1
    if args.stages in {"c-smoke", "smoke-post"}:
        if args.preflight_only:
            parser.error(f"--preflight-only cannot be combined with --stages {args.stages}")
        if args.model not in labels:
            parser.error(f"--stages {args.stages} requires --model gemma|qwen|llama")
        try:
            if args.stages == "c-smoke":
                _run_c_smoke(cfg, args.config, args.model)
            else:
                _run_post_smoke(cfg, args.config, args.model)
        except Exception:
            logging.exception("%s failed for %s", args.stages, args.model)
            return 1
        return 0
    if args.stages == "smoke-r2-group":
        if args.preflight_only or args.model is not None:
            parser.error("--stages smoke-r2-group takes no --model and cannot use --preflight-only")
        try:
            _run_r2_group(args.config)
        except Exception:
            logging.exception("grouped R2 smoke failed")
            return 1
        return 0
    if args.model is not None:
        parser.error("--model is supported only with a smoke stage")
    if args.preflight_only:
        rows = []
        from vilens.locks import ensure_adjudication_committed
        from vilens.analysis.freeze import FROZEN_ANALYSIS_COMMIT

        try:
            ensure_adjudication_committed(REPO)
            adjudication_ok = True
        except (OSError, RuntimeError, PermissionError):
            adjudication_ok = False
        frozen_ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", FROZEN_ANALYSIS_COMMIT, "HEAD"],
            cwd=REPO, check=False,
        ).returncode == 0
        for label in labels:
            scope = apply_analysis_selection(cfg, label, repo=REPO, equiv=True)[0]
            rows.append((label, (REPO / "results/pl").is_dir(), (REPO / "results/ps").is_dir(), scope.results_root == _equiv_results_root() / label, adjudication_ok, frozen_ancestor))
        group_cfg = load_config(REPO / args.config)
        group_scope = apply_analysis_selection(group_cfg, None, repo=REPO, equiv_group=True)[0]
        group_parent = group_scope.reports_root.parent
        rows.append(("_group", True, True, group_scope.reports_root == _equiv_reports_root() / "_group", group_parent.is_dir() and os.access(group_parent, os.W_OK), frozen_ancestor))
        okay = all(all(row[1:]) for row in rows)
        print("preflight-only (GPU checks SKIPPED): label, P-L stored inputs, E8 stored inputs, isolated roots, Checkpoint-H lock/output-parent writable, frozen analysis ancestor")
        for row in rows:
            print(", ".join(map(str, row)))
        logging.info("preflight-only finished status=%s; GPU checks SKIPPED", "PASS" if okay else "FAIL")
        return 0 if okay else 2
    os.environ.update({
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    })
    if args.stages == "compare":
        return run_gate(args.config, labels)
    if args.stages == "rerun-failed":
        return run_rerun_failed(args.config, labels)
    if args.stages in {"all", "gpu"}:
        for label in labels:
            _call(["job_e2_m1.py", "--config", args.config, "--model", label, "--equiv", "--source", "primary", "--with-trial-check"])
    if args.stages in {"all", "cpu"}:
        return run_cpu_stages(args.config, labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
