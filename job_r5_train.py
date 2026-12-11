"""R5 tuned-lens training and T1 gate stage."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["RAYON_NUM_THREADS"] = "4"

from vilens import env_guard

env_guard.guard(offline=True)

import argparse
import logging
from typing import Any

from vilens.config import load_config
from vilens.preflight import format_checks, preflight_ok
from vilens.r5_training import run_training_stage
from job_r5_pack import preflight


def main(argv: list[str] | None = None) -> int:
    """Run the training stage after C0, or perform its fail-fast preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    checks = preflight(cfg, gpu=not args.preflight_only, preflight_only=args.preflight_only)
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0
    result = run_training_stage(cfg, repo_root=REPO, resume=args.resume)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

