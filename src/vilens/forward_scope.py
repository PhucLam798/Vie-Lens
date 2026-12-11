"""Runtime model-label routing for the forward entrypoints."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


def configure_forward_scope(
    cfg: dict[str, Any], label: str | None, *, equiv_fwd: bool, repo: str | Path
) -> tuple[dict[str, Any], str | None]:
    """Return an isolated config for one forward model while preserving default behavior."""
    if label is None:
        if equiv_fwd:
            raise ValueError("--equiv-fwd requires --model")
        return cfg, None
    selected = deepcopy(cfg)
    entry = selected.get("scale", {}).get("models", {}).get(label)
    if entry is not None:
        if equiv_fwd:
            raise ValueError("--equiv-fwd accepts original model labels only")
        family = str(entry["family"])
        root = Path(repo) / selected["scale"]["results_root"] / label
    elif label in {"gemma", "qwen", "llama"}:
        family = label
        root = Path(repo) / "results/scale/_equiv_fwd" / label if equiv_fwd else None
    else:
        raise ValueError(f"Unknown model label: {label}")
    selected["_active_model_label"] = label
    for step in ("e1", "pd", "pl"):
        selected[step]["families"] = [family]
    if root is not None:
        selected["e1"]["results_dir"] = str(root / "e1")
        selected["pd"]["results_dir"] = str(root / "pd")
        selected["pl"]["results_dir"] = str(root / "pl")
        selected["pl"]["trial"]["results_dir"] = str(root / "pl_trial")
        selected["pl"]["trial"]["rerun_dir"] = str(root / "pl_trial_rerun")
        selected["steering"]["results_dir"] = str(root / "ps")
        selected["steering"]["trial_results_dir"] = str(root / "ps_trial")
    elif entry is not None:
        selected["e1"]["results_dir"] = str(root / "e1")
        selected["pd"]["results_dir"] = str(root / "pd")
        selected["pl"]["results_dir"] = str(root / "pl")
        selected["pl"]["trial"]["results_dir"] = str(root / "pl_trial")
        selected["pl"]["trial"]["rerun_dir"] = str(root / "pl_trial_rerun")
        selected["steering"]["results_dir"] = str(root / "ps")
        selected["steering"]["trial_results_dir"] = str(root / "ps_trial")
    return selected, family
