"""R5 corpus packing stage and tokenizer-only fail-fast preflight."""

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
from vilens import locks
from vilens.models import ModelSpec, load_tokenizer, resolve_snapshot, snapshot_problems
from vilens.preflight import Check, format_checks, preflight_ok, run_preflight
from vilens.r5_data import load_r5_manifest, run_pack_stage


def preflight(cfg: dict[str, Any], *, gpu: bool, preflight_only: bool) -> list[Check]:
    """Run repository preflight plus offline R5 corpus/tokenizer checks."""
    outputs = [
        Path(cfg["r5"]["packing"]["output_dir"]),
        REPO / "reports/r5",
        REPO / "results/r5/llama",
    ]
    checks = run_preflight(
        cfg,
        repo_root=REPO,
        step="R5",
        gpu=gpu and not preflight_only,
        inputs=[],
        families=["llama"],
        records=None,
        output_dirs=outputs,
        entrypoint=Path(__file__),
    )
    try:
        locks.ensure_adjudication_committed(REPO)
        checks.append(Check("checkpoint_h", "PASS", "committed adjudication report is present"))
    except Exception as exc:
        checks.append(Check("checkpoint_h", "FAIL", f"{type(exc).__name__}: {exc}"))
    try:
        manifest = load_r5_manifest(cfg["r5"]["corpus"]["manifest"])
        if manifest.get("selected_source") != "fallback":
            raise ValueError("R5 source manifest does not select the registered all-language fallback")
        checks.append(Check("r5_corpus_hashes", "PASS", f"{len(manifest['files'])} shards verified"))
    except Exception as exc:
        checks.append(Check("r5_corpus_hashes", "FAIL", f"{type(exc).__name__}: {exc}"))
    spec_cfg = cfg["r5"]["tokenizers"]["llama"]
    try:
        spec = ModelSpec("base", "llama", spec_cfg["hf_id"], spec_cfg["revision"])
        snapshot = resolve_snapshot(spec, cfg["paths"]["model_cache"])
        issues = snapshot_problems(snapshot)
        if issues:
            raise RuntimeError("; ".join(issues))
        tokenizer = load_tokenizer(spec, cfg["paths"]["model_cache"])
        if not tokenizer.is_fast:
            raise RuntimeError("the pinned Llama tokenizer is not fast")
        checks.append(Check("r5_tokenizer", "PASS", f"{spec.hf_id}@{spec.revision}"))
    except Exception as exc:
        checks.append(Check("r5_tokenizer", "FAIL", f"{type(exc).__name__}: {exc}"))
    return checks


def main(argv: list[str] | None = None) -> int:
    """Run the R5 pack stage, or perform the login-node preflight only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    checks = preflight(cfg, gpu=not args.preflight_only, preflight_only=args.preflight_only)
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0
    run_pack_stage(cfg, REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

