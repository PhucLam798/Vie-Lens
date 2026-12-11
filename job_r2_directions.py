#!/datastore/luannt/.cache/sb/bin/python
"""Root CPU entrypoint for the OPS-41 R2 directions comparison."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Sequence

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

from vilens import env_guard

THREAD_CAPS = {
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2",
    "RAYON_NUM_THREADS": "2",
    "ARROW_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
}


def resolve_repo_path(path: str | Path, *, repo_root: Path | None = None) -> Path:
    """Resolve a config path against the project root, independent of caller cwd."""
    root = (repo_root or REPO).resolve()
    candidate = Path(path)
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the R2 metadata preflight or the registered CPU analysis."""
    env_guard.guard(offline=True)
    os.environ.update(THREAD_CAPS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--model", help="one original family or registered scale model label")
    parser.add_argument("--tier", choices=("large", "small"), help="registered scale tier")
    parser.add_argument("--equiv", action="store_true", help="write an original-family equivalence run under the isolated _equiv root")
    parser.add_argument("--equiv-group", action="store_true", help="write the three-family original equivalence run under _equiv/_group")
    args = parser.parse_args(argv)
    if args.equiv_group and (args.model is not None or args.equiv or args.tier is not None):
        parser.error("--equiv-group cannot be combined with --model or --equiv")

    from vilens.config import load_config
    from vilens.locks import ensure_adjudication_committed
    from vilens.provenance import git_state
    from scripts import analyze_r2

    cfg_path = resolve_repo_path(args.config)
    cfg = load_config(cfg_path)
    from vilens.scale_analysis import apply_analysis_selection
    try:
        scopes = apply_analysis_selection(
            cfg, args.model, repo=REPO, equiv=args.equiv, equiv_group=args.equiv_group,
            tier=args.tier,
        )
    except ValueError as exc:
        parser.error(str(exc))
    analyze_r2._ACTIVE_SCOPE = scopes[0] if args.model is not None or args.equiv_group or args.tier is not None else None
    ensure_adjudication_committed(REPO)
    commit, dirty = git_state(REPO)
    if dirty:
        raise RuntimeError(f"R2 analysis code tree is dirty at {commit}")
    table, okay = analyze_r2.preflight(cfg, repo=REPO)
    print(table)
    if args.preflight_only:
        return 0 if okay else 2
    if not okay:
        raise SystemExit("R2 inputs are incomplete; refusing R2 analysis")
    analyze_r2.analyze(cfg, repo=REPO)
    return 0


if __name__ == "__main__":
    env_guard.guard(offline=True)
    raise SystemExit(main())
