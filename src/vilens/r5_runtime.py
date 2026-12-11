"""Runtime checks shared by the R5 pipeline and its synthetic tests."""

from __future__ import annotations

import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable


def _human_bytes(value: str) -> int:
    """Convert a `du -h` size field to bytes."""
    units = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}
    suffix = value[-1].upper() if value[-1].isalpha() else ""
    amount = float(value[:-1] if suffix else value)
    if suffix not in units:
        raise ValueError(f"unsupported human-readable size unit: {suffix}")
    return int(amount * units[suffix])


def disk_check(stage: str, *, cwd: str | Path) -> None:
    """Check datastore free space and home quota; timeouts/errors are warnings."""
    logger = logging.getLogger("r5.pipeline")
    df_command = ["timeout", "20", "df", "-P", "-B1", "/datastore/luannt"]
    try:
        df_result = subprocess.run(
            df_command, cwd=cwd, capture_output=True, text=True, timeout=22
        )
    except subprocess.TimeoutExpired:
        logger.warning("R5 %s datastore df timed out; continuing", stage)
        df_result = None
    if df_result is not None:
        if df_result.returncode != 0:
            logger.warning(
                "R5 %s datastore df failed (%s); continuing: %s",
                stage,
                df_result.returncode,
                df_result.stderr.strip(),
            )
        else:
            logger.info(
                "R5 disk check %s datastore: %s",
                stage,
                df_result.stdout.strip().replace("\n", " | "),
            )
            try:
                rows = [line.split() for line in df_result.stdout.splitlines()[1:] if line.strip()]
                if not rows:
                    raise ValueError("df output has no filesystem row")
                free_bytes = int(rows[-1][3])
            except (IndexError, ValueError) as exc:
                logger.warning("R5 %s could not parse datastore df output (%s); continuing", stage, exc)
            else:
                if free_bytes < 40_000_000_000:
                    raise RuntimeError(
                        f"R5 {stage} stopped: datastore free space is below 40 GB"
                    )

    du_command = ["timeout", "60", "du", "-sh", "/home/luannt"]
    try:
        du_result = subprocess.run(
            du_command, cwd=cwd, capture_output=True, text=True, timeout=62
        )
    except subprocess.TimeoutExpired:
        logger.warning("R5 %s home du timed out; continuing", stage)
        du_result = None
    if du_result is not None:
        if du_result.returncode != 0:
            logger.warning(
                "R5 %s home du failed (%s); continuing: %s",
                stage,
                du_result.returncode,
                du_result.stderr.strip(),
            )
        else:
            logger.info("R5 disk check %s home: %s", stage, du_result.stdout.strip())
            try:
                fields = du_result.stdout.split()
                if len(fields) < 2 or fields[-1] != "/home/luannt":
                    raise ValueError("du output does not identify /home/luannt")
                home_bytes = _human_bytes(fields[0])
            except (IndexError, ValueError) as exc:
                logger.warning("R5 %s could not parse home du output (%s); continuing", stage, exc)
            else:
                if home_bytes >= 10 * 1024**3:
                    raise RuntimeError("R5 stopped: /home/luannt reached the 10 GB quota")


class WalltimeGuard(Exception):
    """Raised when the next R5 stage cannot fit before the allocated end time."""

    def __init__(self, stage: str, remaining_seconds: float, required_seconds: float) -> None:
        self.stage = stage
        self.remaining_seconds = remaining_seconds
        self.required_seconds = required_seconds
        super().__init__(
            f"WALLTIME_GUARD stage={stage} remaining_seconds={remaining_seconds:.1f} "
            f"required_seconds={required_seconds:.1f}"
        )


def parse_requested_time(value: str) -> int:
    """Parse Slurm TIME forms HH:MM:SS, D-HH:MM:SS or MM:SS."""
    day_part, separator, clock_part = value.partition("-")
    days = int(day_part) if separator else 0
    clock = clock_part if separator else day_part
    fields = [int(field) for field in clock.split(":")]
    if len(fields) == 3:
        hours, minutes, seconds = fields
    elif len(fields) == 2:
        hours, minutes, seconds = 0, fields[0], fields[1]
    else:
        raise ValueError(f"invalid Slurm TIME value: {value!r}")
    if min(days, hours, minutes, seconds) < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid Slurm TIME value: {value!r}")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _parse_slurm_end_time(value: str) -> float:
    """Parse the local end-time value emitted by `squeue -o %e`."""
    parsed = datetime.fromisoformat(value.strip())
    return parsed.timestamp()


def job_deadline(
    *,
    job_id: str | None,
    requested_time: str,
    start_epoch: float | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[float, str]:
    """Read the Slurm end time once, falling back to start plus the requested TIME."""
    started = time.time() if start_epoch is None else float(start_epoch)
    if job_id:
        try:
            result = runner(
                ["squeue", "-h", "-j", job_id, "-o", "%e"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            value = result.stdout.strip()
            if result.returncode == 0 and value and value not in {"Unknown", "N/A"}:
                return _parse_slurm_end_time(value), "squeue"
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return started + parse_requested_time(requested_time), "requested_TIME_fallback"


def ensure_stage_fits(
    *,
    deadline_epoch: float,
    stage: str,
    projected_seconds: float,
    safety_seconds: float = 1200.0,
    now: Callable[[], float] = time.time,
) -> float:
    """Return remaining time or raise if a stage plus safety margin cannot fit."""
    remaining = float(deadline_epoch) - float(now())
    required = float(projected_seconds) + float(safety_seconds)
    if remaining < required:
        raise WalltimeGuard(stage, remaining, required)
    return remaining
