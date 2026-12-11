"""Shared model-label, RNG-key, and isolated-root resolution for scale summaries."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping

from .config import scale_paths, study_models

ORIGINAL_LABELS = ("gemma", "qwen", "llama")


def input_family_key(cfg: Mapping[str, Any], label: str) -> str:
    """Return the registered family key used by stored P-L/P-D inputs."""
    entry = cfg.get("scale", {}).get("models", {}).get(label)
    return str(entry["family"]) if entry is not None else label


def input_unit_path(
    root: str | Path,
    cfg: Mapping[str, Any],
    label: str,
    filename_template: str,
) -> Path:
    """Resolve one stored input filename under its unchanged label-scoped root."""
    root_path = Path(root)
    family = input_family_key(cfg, label)
    path = root_path / filename_template.format(family=family)
    if family != label:
        alternate = root_path / filename_template.format(family=label)
        if path.exists() and alternate.exists():
            raise ValueError(f"mixed label/family keyed inputs for {label}: {path} and {alternate}")
    return path


def input_unit_paths(
    root: str | Path,
    cfg: Mapping[str, Any],
    label: str,
    filename_glob_template: str,
) -> list[Path]:
    """Find family-keyed stored units and reject mixed label/family keys."""
    root_path = Path(root)
    family = input_family_key(cfg, label)
    family_paths = sorted(root_path.glob(filename_glob_template.format(family=family)))
    if family != label:
        alternate_paths = sorted(root_path.glob(filename_glob_template.format(family=label)))
        if family_paths and alternate_paths:
            raise ValueError(
                f"mixed label/family keyed inputs for {label}: "
                f"{family_paths[0]} and {alternate_paths[0]}"
            )
    return family_paths


def _equiv_name() -> str:
    """Return a safe isolated equivalence root name, preserving the legacy default."""
    name = os.environ.get("VIELENS_EQUIV_NAME", "_equiv")
    if not name.startswith("_equiv") or "/" in name or "\\" in name or name in {"_equiv.", "_equiv.."}:
        raise ValueError("VIELENS_EQUIV_NAME must be an isolated _equiv* directory name")
    return name


@dataclass(frozen=True)
class AnalysisScope:
    """Resolve one analysis label without changing the legacy family defaults."""

    label: str
    family: str
    rng_key: str
    results_root: Path | None
    reports_root: Path | None
    equiv: bool = False
    scale: bool = False
    group: bool = False
    tier: str | None = None


def analysis_labels(cfg: Mapping[str, Any], model: str | None = None) -> list[str]:
    """Return the requested label or the configured original family sequence."""
    if model is None:
        return [str(label) for label in cfg.get("pd", {}).get("families", ORIGINAL_LABELS)]
    if model in cfg.get("scale", {}).get("models", {}):
        return [model]
    if model in study_models(dict(cfg)):
        return [model]
    raise ValueError(f"Unknown model label: {model}")


def tier_labels(cfg: Mapping[str, Any], tier: str) -> list[str]:
    """Return registered scale labels for one size tier in config order."""
    if tier not in {"large", "small"}:
        raise ValueError(f"Unknown scale tier: {tier}")
    labels = [
        str(label)
        for label, entry in cfg.get("scale", {}).get("models", {}).items()
        if str(entry.get("role", "")) == tier
    ]
    if not labels:
        raise ValueError(f"No registered scale models found for tier {tier}")
    return labels


def resolve_analysis_scope(
    cfg: Mapping[str, Any],
    label: str,
    *,
    repo: str | Path,
    equiv: bool = False,
) -> AnalysisScope:
    """Resolve model family/RNG identity and isolated output roots when requested."""
    root = Path(repo)
    scale_models = cfg.get("scale", {}).get("models", {})
    if label in scale_models:
        if equiv:
            raise ValueError("--equiv accepts original family labels only")
        entry = scale_models[label]
        paths = scale_paths(dict(cfg), label)
        return AnalysisScope(
            label=label,
            family=str(entry["family"]),
            rng_key=str(entry["family"]),
            results_root=root / paths["results"],
            reports_root=root / paths["reports"],
            scale=True,
        )
    configured_models = cfg.get("models")
    if configured_models is None and label in ORIGINAL_LABELS:
        return AnalysisScope(label, label, label, None, None)
    if label not in study_models(dict(cfg)):
        raise ValueError(f"Unknown model label: {label}")
    if equiv:
        return AnalysisScope(
            label=label,
            family=label,
            rng_key=label,
            results_root=root / "results/scale" / _equiv_name() / label,
            reports_root=root / "reports/scale" / _equiv_name() / label,
            equiv=True,
        )
    return AnalysisScope(label, label, label, None, None)


def select_scope(
    cfg: Mapping[str, Any],
    model: str | None,
    *,
    repo: str | Path,
    equiv: bool = False,
) -> list[AnalysisScope]:
    """Resolve one or the configured original scopes in stable order."""
    labels = analysis_labels(cfg, model)
    return [resolve_analysis_scope(cfg, label, repo=repo, equiv=equiv) for label in labels]


def apply_analysis_selection(
    cfg: dict[str, Any],
    model: str | None,
    *,
    repo: str | Path,
    equiv: bool = False,
    equiv_group: bool = False,
    tier: str | None = None,
) -> list[AnalysisScope]:
    """Attach an optional single-model context while leaving default configs unchanged."""
    if equiv_group:
        if model is not None or equiv or tier is not None:
            raise ValueError("grouped --equiv cannot be combined with --model or --equiv")
        labels = analysis_labels(cfg)
        if set(labels) != set(ORIGINAL_LABELS) or len(labels) != len(ORIGINAL_LABELS):
            raise ValueError("grouped --equiv requires all three original family labels")
        root = Path(repo)
        scope = AnalysisScope(
            label="_group",
            family="",
            rng_key="",
            results_root=root / "results/scale" / _equiv_name() / "_group",
            reports_root=root / "reports/scale" / _equiv_name() / "_group",
            equiv=True,
            group=True,
        )
        cfg["_analysis_labels"] = labels
        cfg["_analysis_scope"] = scope
        return [scope]
    if tier is not None:
        if model is not None or equiv:
            raise ValueError("--tier cannot be combined with --model or --equiv")
        labels = tier_labels(cfg, tier)
        root = Path(repo)
        scope = AnalysisScope(
            label=f"_tier_{tier}",
            family="",
            rng_key="",
            results_root=root / "results/scale" / f"_tier_{tier}",
            reports_root=root / "reports/scale" / f"_tier_{tier}",
            scale=True,
            group=True,
            tier=tier,
        )
        cfg["_analysis_labels"] = labels
        cfg["_analysis_scope"] = scope
        cfg["pd"]["families"] = list(labels)
        return [scope]
    if equiv and model is None:
        raise ValueError("--equiv requires --model with an original family label")
    scopes = select_scope(cfg, model, repo=repo, equiv=equiv)
    cfg["_analysis_labels"] = [scope.label for scope in scopes]
    if model is not None:
        scope = scopes[0]
        cfg["_analysis_scope"] = scope
        cfg["pd"]["families"] = [scope.label]
        if scope.scale:
            cfg["pl"]["results_dir"] = str(scope.results_root / "pl")
            cfg["pl"]["trial"]["results_dir"] = str(scope.results_root / "pl_trial")
            cfg["pd"]["results_dir"] = str(scope.results_root / "pd")
            cfg["steering"]["results_dir"] = str(scope.results_root / "ps")
    return scopes


def current_scope(cfg: Mapping[str, Any]) -> AnalysisScope | None:
    """Return the active single-model context, if CLI selection installed one."""
    scope = cfg.get("_analysis_scope")
    return scope if isinstance(scope, AnalysisScope) else None


def scoped_output_root(cfg: Mapping[str, Any], kind: str, *, repo: str | Path) -> Path:
    """Return the active scale/equivalence root or the unchanged legacy root."""
    scope = current_scope(cfg)
    root = None if scope is None else (
        scope.results_root if kind == "results" else scope.reports_root
    )
    if root is not None:
        return root
    if kind == "results":
        return Path(repo) / "results"
    if kind == "reports":
        return Path(repo) / "reports"
    raise ValueError(f"Unknown output kind: {kind}")


def output_path(scope: AnalysisScope, kind: str, relative: str | Path, *, repo: str | Path) -> Path:
    """Resolve a summary output path, retaining the original path for default runs."""
    if kind not in {"results", "reports"}:
        raise ValueError(f"Unknown output kind: {kind}")
    scoped_root = scope.results_root if kind == "results" else scope.reports_root
    if scoped_root is None:
        return Path(repo) / relative
    return scoped_root / relative
