"""Synthetic checks for scale-label and size-tier analysis routing."""

from __future__ import annotations

from pathlib import Path
import inspect

import pytest

from vilens.config import load_config
from vilens.scale_analysis import apply_analysis_selection, tier_labels
from scripts import a6_directions, analyze_core, analyze_r2


def test_registered_tiers_resolve_all_scale_labels_and_roots() -> None:
    cfg = load_config("configs/experiments.yaml")
    assert tier_labels(cfg, "large") == ["gemma12b", "qwen8b", "llama8b"]
    assert tier_labels(cfg, "small") == ["gemma1b", "qwen1p7b", "llama1b"]
    scope = apply_analysis_selection(cfg, None, repo="/repo", tier="large")[0]
    assert scope.label == "_tier_large"
    assert scope.group and scope.scale and scope.tier == "large"
    assert scope.results_root == Path("/repo/results/scale/_tier_large")
    assert scope.reports_root == Path("/repo/reports/scale/_tier_large")
    assert cfg["_analysis_labels"] == ["gemma12b", "qwen8b", "llama8b"]
    assert len(cfg["_analysis_labels"]) * 5 == 15


def test_single_scale_paths_and_original_defaults_are_preserved() -> None:
    cfg = load_config("configs/experiments.yaml")
    scope = apply_analysis_selection(cfg, "qwen1p7b", repo="/repo")[0]
    assert scope.results_root == Path("/repo/results/scale/qwen1p7b")
    assert cfg["pl"]["results_dir"] == "/repo/results/scale/qwen1p7b/pl"
    assert cfg["pl"]["trial"]["results_dir"] == "/repo/results/scale/qwen1p7b/pl_trial"
    assert cfg["pd"]["results_dir"] == "/repo/results/scale/qwen1p7b/pd"

    original = load_config("configs/experiments.yaml")
    original_paths = (original["pl"]["results_dir"], original["pd"]["results_dir"])
    original_scope = apply_analysis_selection(original, "qwen", repo="/repo")[0]
    assert original_scope.results_root is None
    assert (original["pl"]["results_dir"], original["pd"]["results_dir"]) == original_paths


def test_original_equivalence_scope_can_use_an_isolated_named_scratch_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("configs/experiments.yaml")
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67")
    scope = apply_analysis_selection(cfg, "gemma", repo="/repo", equiv=True)[0]
    assert scope.results_root == Path("/repo/results/scale/_equiv_ops67/gemma")
    assert scope.reports_root == Path("/repo/reports/scale/_equiv_ops67/gemma")

    group_cfg = load_config("configs/experiments.yaml")
    group = apply_analysis_selection(group_cfg, None, repo="/repo", equiv_group=True)[0]
    assert group.results_root == Path("/repo/results/scale/_equiv_ops67/_group")
    assert group.reports_root == Path("/repo/reports/scale/_equiv_ops67/_group")


@pytest.mark.parametrize("tier,expected", [("large", 15), ("small", 15)])
def test_holm_family_cardinality_is_registered_per_tier(tier: str, expected: int) -> None:
    cfg = load_config("configs/experiments.yaml")
    assert len(tier_labels(cfg, tier)) * 5 == expected


def test_analysis_input_resolvers_follow_scale_label_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config("configs/experiments.yaml")
    repo = Path("/repo")
    scope = apply_analysis_selection(cfg, "llama8b", repo=repo)[0]
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", scope)
    assert analyze_core._model_results_dir(repo, cfg, "llama8b", "pl") == repo / "results/scale/llama8b/pl"
    assert analyze_core._model_results_dir(repo, cfg, "llama8b", "pl_trial") == repo / "results/scale/llama8b/pl_trial"
    assert analyze_core._family_root(repo, "primary", "llama8b") == (
        repo / "results/scale/llama8b/analysis/primary/family=llama8b"
    )
    assert analyze_r2._pd_root(cfg, repo, "llama8b") == repo / "results/scale/llama8b/pd"
    assert a6_directions._pd_root(cfg, repo, "llama8b") == repo / "results/scale/llama8b/pd"


def test_tier_group_core_roots_remain_model_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config("configs/experiments.yaml")
    repo = Path("/repo")
    scope = apply_analysis_selection(cfg, None, repo=repo, tier="small")[0]
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", scope)
    for label in tier_labels(cfg, "small"):
        assert analyze_core._family_root(repo, "primary", label) == (
            repo / "results/scale" / label / "analysis/primary" / f"family={label}"
        )


@pytest.mark.parametrize(
    ("label", "family"),
    (
        ("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
        ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama"),
    ),
)
def test_a6_scale_pd_paths_use_registered_family_key(label: str, family: str) -> None:
    cfg = load_config("configs/experiments.yaml")
    root = Path("/repo") / "results/scale" / label / "pd"
    expected = root / f"family={family}__format=repetition__pass=pd__source=matched.parquet"
    assert a6_directions._matched_path(root, cfg, label, "repetition") == expected
    assert a6_directions._matched_path(root, cfg, label, "translation").name == (
        f"family={family}__format=translation__pass=pd__source=matched.parquet"
    )
    assert a6_directions._matched_path(root, cfg, label, "repetition").with_suffix(".resid.npy").name == (
        f"family={family}__format=repetition__pass=pd__source=matched.resid.npy"
    )
    assert a6_directions._flores_path(root, cfg, label, ".parquet").name == (
        f"family={family}__pass=pd__source=flores.parquet"
    )
    assert a6_directions._flores_path(root, cfg, label, ".last.npy").name == (
        f"family={family}__pass=pd__source=flores.last.npy"
    )
    assert a6_directions._flores_path(root, cfg, label, ".mean.npy").name == (
        f"family={family}__pass=pd__source=flores.mean.npy"
    )


@pytest.mark.parametrize("family", ("gemma", "qwen", "llama"))
def test_a6_original_pd_paths_keep_identity(family: str) -> None:
    cfg = load_config("configs/experiments.yaml")
    root = Path("/repo/results/pd")
    assert a6_directions._matched_path(root, cfg, family, "repetition").name == (
        f"family={family}__format=repetition__pass=pd__source=matched.parquet"
    )
    assert a6_directions._flores_path(root, cfg, family, ".parquet").name == (
        f"family={family}__pass=pd__source=flores.parquet"
    )


def test_pd_and_pl_scale_input_sites_use_ops69_helper() -> None:
    """Static regression guard for the audited plan-step P-D/P-L resolver sites."""
    sources = {
        "scripts/a6_directions.py": Path("scripts/a6_directions.py").read_text(encoding="utf-8"),
        "scripts/analyze_core.py": Path("scripts/analyze_core.py").read_text(encoding="utf-8"),
        "scripts/analyze_r2.py": Path("scripts/analyze_r2.py").read_text(encoding="utf-8"),
        "job_posthoc_ab.py": Path("job_posthoc_ab.py").read_text(encoding="utf-8"),
    }
    assert "return input_unit_path(" in inspect.getsource(a6_directions._matched_path)
    assert "return input_unit_path(" in inspect.getsource(a6_directions._flores_path)
    for path, source in sources.items():
        assert "input_unit_path" in source, f"{path} bypasses the OPS-69 input resolver"
