#!/datastore/luannt/.cache/sb/bin/python
"""Run the H3X post-hoc CPU diagnostics on original-model stored outputs."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
from vilens import env_guard

env_guard.guard(offline=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from scripts.posthoc.h3x.run import main


if __name__ == "__main__":
    raise SystemExit(main())
