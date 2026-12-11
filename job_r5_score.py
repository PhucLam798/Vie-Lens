"""R5 paired raw/tuned Llama scoring and identity/R0 gates."""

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

from vilens.config import load_config
from vilens.preflight import format_checks, preflight_ok
from vilens.r5_scoring import run_score_stage
from job_r5_pack import preflight


def main(argv: list[str] | None = None) -> int:
    """Run the paired R5 scoring stage or its login-node preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--optimizer", choices=("sgd", "adam"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    checks = preflight(cfg, gpu=not args.preflight_only, preflight_only=args.preflight_only)
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0
    if args.optimizer is None:
        parser.error("--optimizer is required when running the R5 scoring stage")
    result = run_score_stage(cfg, repo_root=REPO, optimizer_name=args.optimizer)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

