"""CPU analysis job for the completed R5 tuned-lens robustness check."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

from vilens import env_guard

env_guard.guard(offline=True)

import argparse
import json
import logging
from typing import Any

import pandas as pd

from vilens.config import load_config
from vilens.preflight import Check, format_checks, preflight_ok, run_preflight
from vilens.r5_analysis import reuse_analysis_config, run_analysis_stage, smoke_analysis_config


def preflight(cfg: dict[str, Any], *, preflight_only: bool) -> list[Check]:
    """Check the CPU analysis inputs and offline Llama tokenizer snapshot."""
    r5 = cfg["r5"]
    checks = run_preflight(
        cfg,
        repo_root=REPO,
        step="R5-analysis",
        gpu=False,
        inputs=[],
        families=["llama"],
        records=None,
        output_dirs=[REPO / "reports/r5", REPO / "results/r5/llama"],
        entrypoint=Path(__file__),
    )
    try:
        for gate_name, allowed in (
            ("c0", {"PASS", "PASS (reused)"}),
            ("t1", {"PASS"}),
            ("r0", {"PASS", "PASS_OPS19_TOLERANCE"}),
        ):
            report_path = REPO / r5["gates"][gate_name]["report"]
            frame = pd.read_csv(report_path)
            if "gate" not in frame or not frame["gate"].astype(str).isin(allowed).all():
                raise ValueError(f"R5 gate is not complete: {report_path}")
        with (REPO / r5["packing"]["report_manifest"]).open("r", encoding="utf-8") as stream:
            packed = json.load(stream)
        if not packed.get("languages"):
            raise ValueError("R5 packed manifest is empty")
        checks.append(Check("r5_gates_and_packed_manifest", "PASS", "C0, T1, R0 and packed manifest present"))
    except Exception as exc:
        checks.append(Check("r5_gates_and_packed_manifest", "FAIL", f"{type(exc).__name__}: {exc}"))
    for expected in (
        REPO / "results/analysis/primary/family=llama/la_summary.parquet",
        REPO / "reports/E2-E5_rules.csv",
        REPO / "derived/cognate_flags.jsonl",
    ):
        checks.append(Check(
            f"input:{expected.name}",
            "PASS" if expected.is_file() else "FAIL",
            str(expected) if expected.is_file() else "required frozen input missing",
        ))
    return checks


def main(argv: list[str] | None = None) -> int:
    """Run analysis F only after the completed Job 1 gates pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--reuse-attempt1-sgd", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.reuse_attempt1_sgd or args.smoke:
        cfg = reuse_analysis_config(cfg)
    if args.smoke:
        cfg = smoke_analysis_config(cfg)
    checks = preflight(cfg, preflight_only=args.preflight_only)
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0
    result = run_analysis_stage(cfg, repo_root=REPO, smoke=args.smoke)
    logging.info("R5 analysis outputs: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

