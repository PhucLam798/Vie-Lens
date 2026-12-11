#!/datastore/luannt/.cache/sb/bin/python
"""Run the registered scale CPU stages in dependency order (orchestration only)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Sequence

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

THREAD_CAPS = {
    "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2", "ARROW_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
}
os.environ.update(THREAD_CAPS)
os.environ.update({
    "HF_HOME": "/datastore/luannt/.cache/huggingface",
    "HF_HUB_CACHE": "/datastore/shared/models",
    "TORCH_HOME": "/datastore/luannt/.cache/torch",
    "PIP_CACHE_DIR": "/datastore/luannt/.cache/pip",
    "UV_CACHE_DIR": "/datastore/luannt/.cache/uv",
    "XDG_CACHE_HOME": "/datastore/luannt/.cache",
    "TRITON_CACHE_DIR": "/datastore/luannt/.cache/triton",
    "MPLCONFIGDIR": "/datastore/luannt/.cache/matplotlib",
    "CUDA_CACHE_PATH": "/datastore/luannt/.cache/nv",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
})

from vilens import env_guard

env_guard.guard(offline=True)

STAGE_NAMES = ("E5_gate", "core_competence_c1", "checkpoint_h", "posthoc_ab", "R2")
FORMATS = ("repetition", "translation", "cloze")
TIMEOUT_SECONDS = 6 * 60 * 60
CSV_FIELDS = ("stage", "label", "command", "preflight", "exit", "wall", "peak RSS", "write_guard", "out_of_root_paths")


def stage_commands(tier: str, labels: Sequence[str]) -> list[tuple[str, list[list[str]]]]:
    """Return the S6m Part D analysis commands, verbatim and in dependency order."""
    result: list[tuple[str, list[list[str]]]] = [
        (STAGE_NAMES[0], [["scripts/a6_directions.py", "--config", "configs/experiments.yaml", "--tier", tier]]),
        (STAGE_NAMES[1], [
            ["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--model", label, "--stages", "core", "competence", "c1"]
            for label in labels
        ]),
        (STAGE_NAMES[2], [["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--tier", tier, "--stages", "checkpoint_h"]]),
        (STAGE_NAMES[3], [
            ["job_posthoc_ab.py", "--config", "configs/experiments.yaml", "--model", label]
            for label in labels
        ]),
        (STAGE_NAMES[4], [["job_r2_directions.py", "--config", "configs/experiments.yaml", "--tier", tier]]),
    ]
    if tier not in {"large", "small"} or not labels:
        raise ValueError(f"invalid tier or empty labels: {tier!r}, {labels!r}")
    return result


def _m1_dir(label: str, repo: Path) -> Path:
    return repo / "results/scale" / label / "analysis/m1/primary"


def m1_outputs_complete(tier: str, labels: Sequence[str], *, repo: Path = REPO) -> bool:
    """Check successful trial/primary summaries and all three complete M1 units per label."""
    try:
        import pyarrow.parquet as pq

        for label in labels:
            root = _m1_dir(label, repo)
            summary_path = root / "e2_job_summary.json"
            trial_summary_path = root.parent / "trial/e2_job_summary.json"
            if not summary_path.is_file() or not trial_summary_path.is_file():
                return False
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            trial_summary = json.loads(trial_summary_path.read_text(encoding="utf-8"))
            primary = summary.get("result", {}).get("primary", {})
            trial = trial_summary.get("result", {})
            if summary.get("source") != "primary" or not summary.get("with_trial_check"):
                return False
            if not primary.get("families") or primary["families"][0].get("gate_status") not in {"REPORTED_NOT_GATED", "PASS"}:
                return False
            if not trial.get("families") or trial["families"][0].get("gate_status") != "PASS":
                return False
            units = {str(item.get("format")): item for item in primary.get("units", [])}
            if set(units) != set(FORMATS):
                return False
            for fmt in FORMATS:
                unit = units[fmt]
                data_path = root / f"family={label}__format={fmt}__pass=m1__source=primary.parquet"
                sidecar = data_path.with_name(f"{data_path.stem}.provenance.json")
                if not data_path.is_file() or not sidecar.is_file():
                    return False
                provenance = json.loads(sidecar.read_text(encoding="utf-8"))
                expected = int(unit["expected_rows"])
                rows = int(unit["rows"])
                if rows != expected or int(provenance.get("row_count", -1)) != expected:
                    return False
                if int(pq.ParquetFile(data_path).metadata.num_rows) != expected:
                    return False
                if provenance.get("unit_key") != {"family": label, "format": fmt, "pass": "m1", "source": "primary"}:
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        return False


def _marker_paths(tier: str, stage_index: int, labels: Sequence[str], repo: Path) -> list[Path]:
    if stage_index == 1:
        return [repo / "reports/scale" / f"_tier_{tier}" / "E5_gate.csv", *[
            repo / "reports/scale" / label / "E5_gate.csv" for label in labels
        ]]
    if stage_index == 2:
        names = ("scores.parquet", "deltas.parquet", "rise.parquet", "rule_quantities.parquet", "landmarks.parquet", "la.parquet", "la_summary.parquet", "competence.parquet", "c1.parquet")
        return [repo / "results/scale" / label / "analysis/primary" / f"family={label}" / name
                for label in labels for name in names]
    if stage_index == 3:
        return [repo / "reports/scale" / f"_tier_{tier}" / name for name in ("E2-E5_holm.csv", "checkpoint_h_rules.csv", "checkpoint_h_verdicts.csv")]
    if stage_index == 4:
        names = ("A_summary.csv", "A_vibase_curves.csv", "B_rules.csv", "B_regression.csv", "B_matched.csv")
        return [repo / "reports/scale" / label / "posthoc" / name for label in labels for name in names]
    names = ("R2_directions.csv", "R2_classification.csv", "R2_alignment.csv")
    return [repo / "reports/scale" / f"_tier_{tier}" / name for name in names]


def stage_outputs_complete(tier: str, stage_number: int, labels: Sequence[str], *, repo: Path = REPO) -> bool:
    """Require non-empty output markers for a completed earlier stage."""
    try:
        return bool(_marker_paths(tier, stage_number, labels, repo)) and all(
            path.is_file() and path.stat().st_size > 0 for path in _marker_paths(tier, stage_number, labels, repo)
        )
    except OSError:
        return False


def _preflight_commands(tier: str, stage_number: int, labels: Sequence[str]) -> list[tuple[str, list[str]]]:
    if stage_number == 1:
        return [("group", ["scripts/a6_directions.py", "--config", "configs/experiments.yaml", "--tier", tier, "--preflight-only"])]
    if stage_number == 2:
        return [(label, ["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--model", label, "--preflight-only"])
                for label in labels]
    if stage_number == 3:
        return [("group", ["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--tier", tier, "--preflight-only"])]
    if stage_number == 4:
        return [(label, ["job_posthoc_ab.py", "--config", "configs/experiments.yaml", "--model", label, "--preflight-only"])
                for label in labels]
    return [("group", ["job_r2_directions.py", "--config", "configs/experiments.yaml", "--tier", tier, "--preflight-only"])]


def _run(command: Sequence[str], *, log_stream, repo: Path) -> tuple[int, float, int]:
    """Run one child with the required timeout and return exit, wall seconds, and peak RSS bytes."""
    executable = ["/usr/bin/timeout", str(TIMEOUT_SECONDS), sys.executable, *command]
    start = time.monotonic()
    log_stream.write("$ " + shlex.join(executable) + "\n")
    log_stream.flush()
    with tempfile.NamedTemporaryFile(prefix="vielens-tier-time-", suffix=".txt", dir="/tmp", delete=False) as metric_file:
        metric_path = Path(metric_file.name)
    try:
        child_environment = os.environ.copy()
        child_environment["PYTHONDONTWRITEBYTECODE"] = "1"
        timed = subprocess.run(
            ["/usr/bin/time", "-o", str(metric_path), "-f", "%M", *executable],
            cwd=repo,
            env=child_environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            timeout=TIMEOUT_SECONDS + 30,
            check=False,
        )
        try:
            peak = int(metric_path.read_text(encoding="ascii").strip()) * 1024
        except (OSError, ValueError):
            peak = 0
    finally:
        metric_path.unlink(missing_ok=True)
    wall = time.monotonic() - start
    log_stream.flush()
    return timed.returncode, wall, peak


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _out_of_root_snapshot(repo: Path) -> dict[str, tuple[int, int, int, int]]:
    """Snapshot file metadata outside the registered stage roots."""
    allowed = {("results", "scale"), ("reports", "scale"), ("logs",)}
    snapshot: dict[str, tuple[int, int, int, int]] = {}
    for directory, _subdirs, filenames in os.walk(repo):
        base = Path(directory)
        for filename in filenames:
            path = base / filename
            relative = path.relative_to(repo)
            if any(relative.parts[:len(prefix)] == prefix for prefix in allowed):
                continue
            try:
                stat = path.stat()
                snapshot[relative.as_posix()] = (
                    stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino,
                )
            except OSError:
                snapshot[relative.as_posix()] = (-1, -1, -1, -1)
    return snapshot


def _out_of_root_writes(
    repo: Path, stage_snapshot: dict[str, tuple[int, int, int, int]]
) -> tuple[list[str], list[str]]:
    """Return changed out-of-root files, separating approved bookkeeping paths."""
    after = _out_of_root_snapshot(repo)
    changed = sorted(
        path for path, metadata in after.items()
        if stage_snapshot.get(path) != metadata
    )
    ignored = [path for path in changed if _is_bookkeeping_path(path)]
    offenders = [path for path in changed if not _is_bookkeeping_path(path)]
    return offenders, ignored


def _is_bookkeeping_path(path: str) -> bool:
    """Match only the three bookkeeping exceptions to the stage write guard."""
    if path == "update_progress.md":
        return True
    if path.startswith("reports/"):
        parts = path.split("/")
        if len(parts) == 2 and parts[0] == "reports":
            filename = parts[1]
            return filename.startswith("SCALE-") and filename.endswith(".md")
    return path.startswith("codex_logs/")


def _finish_stage_guard(
    *,
    log,
    rows: list[dict[str, str]],
    row_start: int,
    csv_path: Path,
    repo: Path,
    stage_snapshot: dict[str, tuple[int, int, int, int]],
) -> list[str]:
    offenders, ignored = _out_of_root_writes(repo, stage_snapshot)
    guard_status = "FAIL" if offenders else "PASS"
    paths = ";".join(offenders)
    ignored_paths = ";".join(ignored)
    log.write(f"INFO write_guard_ignored_bookkeeping_paths={ignored_paths or 'none'}\n")
    log.write(f"POST_STAGE_WRITE_GUARD={guard_status} out_of_root_paths={paths or 'none'}\n")
    log.flush()
    for row in rows[row_start:]:
        row["write_guard"] = guard_status
        row["out_of_root_paths"] = paths
    _write_csv(csv_path, rows)
    return offenders


def run_tier(tier: str, *, config: str, repo: Path = REPO, from_stage: int = 1) -> int:
    """Preflight and run stages serially, stopping on the first failure."""
    from vilens.config import load_config
    from vilens.scale_analysis import tier_labels

    cfg = load_config(config)
    labels = tier_labels(cfg, tier)
    if not m1_outputs_complete(tier, labels, repo=repo):
        print(f"refusing: incomplete E2 M1 primary outputs for {tier} tier: {', '.join(labels)}", file=sys.stderr)
        return 2
    if not 1 <= from_stage <= len(STAGE_NAMES):
        print("--from-stage must be between 1 and 5", file=sys.stderr)
        return 2
    for number in range(1, from_stage):
        if not stage_outputs_complete(tier, number, labels, repo=repo):
            print(f"refusing --from-stage {from_stage}: prior stage {number} outputs are incomplete", file=sys.stderr)
            return 2

    rows: list[dict[str, str]] = []
    csv_path = repo / "reports/scale" / f"tier_{tier}_stages.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            rows.extend(dict(row) for row in csv.DictReader(stream))
    for stage_number, (stage, commands) in enumerate(stage_commands(tier, labels), start=1):
        if stage_number < from_stage:
            continue
        if any(path.exists() for path in _marker_paths(tier, stage_number, labels, repo)):
            print(f"refusing stage {stage_number}: outputs already exist; use --from-stage after verifying completion", file=sys.stderr)
            _write_csv(csv_path, rows)
            return 2
        log_path = repo / "reports/scale" / f"tier_{tier}_stage_{stage_number}_{stage}.log"
        stage_snapshot = _out_of_root_snapshot(repo)
        row_start = len(rows)
        with log_path.open("a", encoding="utf-8") as log:
            preflights = _preflight_commands(tier, stage_number, labels)
            preflight_status = "PASS"
            for label, preflight in preflights:
                status, _wall, _peak = _run(preflight, log_stream=log, repo=repo)
                if status != 0:
                    preflight_status = f"FAIL:{label}:{status}"
                    rows.append({"stage": stage, "label": label, "command": shlex.join(preflight), "preflight": preflight_status, "exit": str(status), "wall": "", "peak RSS": ""})
                    _write_csv(csv_path, rows)
                    offenders = _finish_stage_guard(
                        log=log, rows=rows, row_start=row_start, csv_path=csv_path,
                        repo=repo, stage_snapshot=stage_snapshot,
                    )
                    if offenders:
                        return 1
                    return status
            logic = ["job_scale_equiv.py", "--config", config, "--check-family-logic", "--tier", tier]
            logic_status, _, _ = _run(logic, log_stream=log, repo=repo)
            if logic_status != 0:
                rows.append({"stage": stage, "label": "all", "command": shlex.join(logic), "preflight": f"FAIL:OPS-70-logic:{logic_status}", "exit": str(logic_status), "wall": "", "peak RSS": ""})
                _write_csv(csv_path, rows)
                offenders = _finish_stage_guard(
                    log=log, rows=rows, row_start=row_start, csv_path=csv_path,
                    repo=repo, stage_snapshot=stage_snapshot,
                )
                if offenders:
                    return 1
                return logic_status
            stage_status = 0
            for command in commands:
                label = command[command.index("--model") + 1] if "--model" in command else "group"
                status, wall, peak = _run(command, log_stream=log, repo=repo)
                rows.append({"stage": stage, "label": label, "command": shlex.join(command), "preflight": preflight_status, "exit": str(status), "wall": f"{wall:.3f}", "peak RSS": str(peak)})
                _write_csv(csv_path, rows)
                if status != 0:
                    stage_status = status
                    break
            offenders = _finish_stage_guard(
                log=log, rows=rows, row_start=row_start, csv_path=csv_path,
                repo=repo, stage_snapshot=stage_snapshot,
            )
            if offenders:
                return 1
            if stage_status != 0:
                return stage_status
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("large", "small"), required=True)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--from-stage", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        return run_tier(args.tier, config=args.config, repo=REPO, from_stage=args.from_stage)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"tier runner precondition failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
