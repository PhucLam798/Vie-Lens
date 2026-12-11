"""Single R5 GPU job: C0 packing, T1 tuned-lens training, then R0 scoring."""

from __future__ import annotations

from pathlib import Path
import csv
import logging
import os
import sys
import time

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["RAYON_NUM_THREADS"] = "4"

from vilens import env_guard

env_guard.guard(offline=True)

import argparse
import copy
import json
from typing import Any

from vilens.config import load_config
from vilens.preflight import format_checks, preflight_ok
from vilens.r5_data import R5_TITLE, run_pack_stage
from vilens.r5_runtime import (
    WalltimeGuard,
    disk_check as _disk_check,
    ensure_stage_fits,
    job_deadline,
)
from vilens.r5_training import _write_gate_csv, run_reuse_training_stage, run_training_stage
from vilens.r5_scoring import verify_scoring_prerequisites
from job_r5_pack import preflight
from job_r5_score import run_score_stage


def _gate_failure(path: Path, reason: str) -> None:
    """Write a machine-readable failed gate before the pipeline exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["table_title", "gate", "reason"])
        writer.writeheader()
        writer.writerow({"table_title": R5_TITLE, "gate": "FAIL", "reason": reason})


def main(argv: list[str] | None = None) -> int:
    """Run the ordered R5 GPU stages with fail-fast gate handling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reuse-attempt1-sgd", action="store_true")
    parser.add_argument("--start-stage", choices=("pipeline", "scoring"), default="pipeline")
    args = parser.parse_args(argv)
    log_dir = REPO / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / f"{os.environ.get('SLURM_JOB_ID', 'login')}_r5_pipeline.log")],
    )
    logger = logging.getLogger("r5.pipeline")
    logger.info("offline env: OK")
    cfg = load_config(args.config)
    if args.reuse_attempt1_sgd:
        cfg = copy.deepcopy(cfg)
        reuse = cfg["r5"]["attempt2"]["reuse"]
        reports = reuse["reports_dir"]
        cfg["r5"]["gates"]["c0"]["report"] = f"{reports}/R5_pack.csv"
        cfg["r5"]["gates"]["t1"]["report"] = f"{reports}/R5_T1_kl.csv"
        cfg["r5"]["gates"]["r0"]["report"] = f"{reports}/R5_R0_gate.csv"
        cfg["r5"]["training"]["log"] = f"{reports}/R5_train_log.csv"
        cfg["r5"]["scoring"]["output_dir"] = reuse["scoring_output_dir"]
    started_epoch = time.time()
    deadline_epoch, deadline_source = job_deadline(
        job_id=os.environ.get("SLURM_JOB_ID"),
        requested_time=os.environ.get("TIME", str(cfg["r5"]["attempt2"].get("requested_time", "72:00:00"))),
        start_epoch=started_epoch,
    )
    logger.info("R5 walltime deadline source=%s epoch=%.3f", deadline_source, deadline_epoch)
    started = time.monotonic()
    checks = preflight(cfg, gpu=not args.preflight_only, preflight_only=args.preflight_only)
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0
    trained: dict[str, Any] | None = None
    if args.start_stage == "scoring":
        try:
            verified = verify_scoring_prerequisites(cfg, repo_root=REPO, optimizer_name="sgd")
            logger.info(
                "R5 scoring-only prerequisites PASS c0=%s t1=%s translators=%s",
                verified["c0"], verified["t1"], verified["translators"],
            )
        except Exception as exc:
            logger.exception("R5 scoring-only prerequisites FAIL: %s", exc)
            return 4
        trained = {"optimizer_name": "sgd"}
    else:
        try:
            _disk_check("before_pack", cwd=REPO)
            logger.info("R5 C0 pack stage started")
            packed = run_pack_stage(cfg, REPO)
            _disk_check("after_pack", cwd=REPO)
            logger.info("R5 C0 PASS languages=%d", len(packed["languages"]))
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            gate_path = REPO / cfg["r5"]["gates"]["c0"]["report"]
            if gate_path.is_file():
                frame = __import__("pandas").read_csv(gate_path)
                frame["reason"] = reason
                frame.to_csv(gate_path, index=False)
            else:
                _gate_failure(gate_path, reason)
            logger.exception("R5 C0 FAIL: %s", reason)
            return 2
        try:
            logger.info("R5 trial/training/T1 stage started")
            trainer = run_reuse_training_stage if args.reuse_attempt1_sgd else run_training_stage
            trained = trainer(cfg, repo_root=REPO, resume=args.resume, deadline_epoch=deadline_epoch)
            if not trained["passed"]:
                raise RuntimeError("T1 returned FAIL")
            logger.info("R5 T1 PASS")
        except WalltimeGuard as exc:
            logger.warning("%s", exc)
            return 5
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            gate_path = REPO / cfg["r5"]["gates"]["t1"]["report"]
            if not gate_path.is_file():
                _gate_failure(gate_path, reason)
            logger.exception("R5 T1/training FAIL: %s", reason)
            return 3
    try:
        try:
            ensure_stage_fits(
                deadline_epoch=deadline_epoch,
                stage="scoring",
                projected_seconds=float(cfg["r5"]["attempt2"]["projections"]["scoring_seconds"]),
                safety_seconds=float(cfg["r5"]["attempt2"]["walltime_safety_seconds"]),
            )
        except WalltimeGuard as exc:
            logger.warning("%s", exc)
            return 5
        logger.info("R5 paired scoring/R0 stage started")
        assert trained is not None
        scored = run_score_stage(
            cfg, repo_root=REPO, optimizer_name=str(trained["optimizer_name"])
        )
        if not scored["passed"]:
            raise RuntimeError("R0 returned FAIL")
        logger.info("R5 R0 PASS: %s", json.dumps(scored["gate"], sort_keys=True))
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        gate_path = REPO / cfg["r5"]["gates"]["r0"]["report"]
        if gate_path.is_file():
            frame = __import__("pandas").read_csv(gate_path)
            if frame.empty:
                _gate_failure(gate_path, reason)
            else:
                frame["gate"] = "FAIL"
                frame["reason"] = reason
                frame.to_csv(gate_path, index=False)
        else:
            _gate_failure(gate_path, reason)
        logger.exception("R5 R0/scoring FAIL: %s", reason)
        return 4
    logger.info(
        "R5 pipeline PASS runtime_seconds=%.3f gpu=%s peak_memory_bytes=%d",
        time.monotonic() - started,
        __import__("torch").cuda.get_device_name(0),
        __import__("torch").cuda.max_memory_allocated(),
    )
    _disk_check("after_pipeline", cwd=REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

