"""Synthetic tests for model-label analysis routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from vilens.config import load_config
from scripts.analyze_core import _m1_eligibility_column
from vilens.scale_analysis import analysis_labels, input_family_key, input_unit_path, resolve_analysis_scope, select_scope


def test_original_analysis_scope_preserves_label_key_and_legacy_paths() -> None:
    cfg = load_config("configs/experiments.yaml")
    scopes = select_scope(cfg, None, repo=Path("/repo"))
    assert [scope.label for scope in scopes] == [str(value) for value in cfg["pd"]["families"]]
    assert [(scope.family, scope.rng_key) for scope in scopes] == [
        (family, family) for family in cfg["pd"]["families"]
    ]
    assert all(scope.results_root is None and scope.reports_root is None for scope in scopes)


def test_scale_analysis_scope_uses_label_roots_and_family_rng() -> None:
    cfg = load_config("configs/experiments.yaml")
    scope = resolve_analysis_scope(cfg, "gemma12b", repo="/repo")
    assert scope.label == "gemma12b"
    assert scope.family == "gemma"
    assert scope.rng_key == "gemma"
    assert scope.results_root == Path("/repo/results/scale/gemma12b")
    assert scope.reports_root == Path("/repo/reports/scale/gemma12b")


def test_equivalence_scope_isolated_and_only_accepts_original_labels() -> None:
    cfg = load_config("configs/experiments.yaml")
    scope = resolve_analysis_scope(cfg, "qwen", repo="/repo", equiv=True)
    assert scope.results_root == Path("/repo/results/scale/_equiv/qwen")
    assert scope.reports_root == Path("/repo/reports/scale/_equiv/qwen")
    assert scope.rng_key == "qwen"
    with pytest.raises(ValueError, match="original family labels"):
        resolve_analysis_scope(cfg, "qwen8b", repo="/repo", equiv=True)


def test_analysis_labels_restrict_single_model_without_adding_families() -> None:
    cfg = load_config("configs/experiments.yaml")
    assert analysis_labels(cfg) == [str(value) for value in cfg["pd"]["families"]]
    assert analysis_labels(cfg, "llama1b") == ["llama1b"]
    with pytest.raises(ValueError, match="Unknown model label"):
        analysis_labels(cfg, "not-registered")


def test_m1_eligibility_column_uses_family_key_for_scale_labels() -> None:
    cfg = load_config("configs/experiments.yaml")
    assert _m1_eligibility_column(cfg, "gemma12b") == "m1_eligible_gemma"
    assert _m1_eligibility_column(cfg, "qwen") == "m1_eligible_qwen"


@pytest.mark.parametrize(
    ("label", "family"),
    (
        ("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
        ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama"),
    ),
)
def test_registered_input_family_keys_are_used_in_label_scoped_pl_names(
    label: str, family: str
) -> None:
    """Input names retain the label root and use the P-L producer family key."""
    from scripts.analyze_core import _planned_primary_units

    cfg = load_config("configs/experiments.yaml")
    records = [{
        "concept_id": "fixture",
        "format": "repetition",
        "condition": "diac",
        "fewshot_set": 1,
        "m1_extension": False,
        "pl_shard": 0,
    }]
    root = Path("/repo") / "results/scale" / label / "pl"
    planned = _planned_primary_units(records, label, root, cfg)
    assert input_family_key(cfg, label) == family
    assert planned[0][1] == root / (
        f"condition=diac__family={family}__fewshot_set=1__format=repetition__pass=pl__shard=0.parquet"
    )


def test_original_input_family_key_is_identity_and_keeps_legacy_path() -> None:
    """Original labels keep their exact pre-OPS-69 path key."""
    from scripts.analyze_core import _planned_primary_units

    cfg = load_config("configs/experiments.yaml")
    records = [{"concept_id": "fixture", "format": "repetition", "condition": "diac", "fewshot_set": 1, "pl_shard": 0}]
    root = Path("/repo/results/pl")
    planned = _planned_primary_units(records, "gemma", root, cfg)
    assert input_family_key(cfg, "gemma") == "gemma"
    assert planned[0][1] == root / (
        "condition=diac__family=gemma__fewshot_set=1__format=repetition__pass=pl__shard=0.parquet"
    )


@pytest.mark.parametrize(
    ("label", "family"),
    (
        ("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
        ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama"),
    ),
)
def test_pd_consumers_resolve_exact_registered_filename_under_label_root(
    label: str, family: str
) -> None:
    """Core, A/B, R2, and E5-gate P-D readers share the family-key resolver."""
    cfg = load_config("configs/experiments.yaml")
    root = Path("/repo") / "results/scale" / label / "pd"
    path = input_unit_path(
        root, cfg, label,
        "family={family}__format=repetition__pass=pd__source=matched.parquet",
    )
    assert path == root / (
        f"family={family}__format=repetition__pass=pd__source=matched.parquet"
    )


def test_scale_evaluator_selects_only_matching_label_family_or_model_id() -> None:
    """Tier tables accept a registered scale identity and reject another family."""
    from scripts.scale_evaluate import ModelInput, _row_matches

    model = ModelInput("gemma12b", "gemma", "google/gemma-3-12b-pt", Path("/repo/reports/scale/gemma12b"))
    assert _row_matches({"family": "gemma"}, model)
    assert _row_matches({"model": "gemma12b"}, model)
    assert _row_matches({"model_id": "google/gemma-3-12b-pt"}, model)
    assert not _row_matches({"family": "qwen"}, model)


@pytest.mark.parametrize(
    ("label", "family"),
    (("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
     ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama")),
)
def test_e2_m1_resolves_registered_primary_pl_filename_under_label_root(
    label: str, family: str
) -> None:
    """E2's resolver maps only the stored unit key and keeps the label directory."""
    from job_e2_m1 import REPO, _expected_primary_units
    from vilens.scale_analysis import apply_analysis_selection

    cfg = load_config("configs/experiments.yaml")
    apply_analysis_selection(cfg, label, repo=REPO)
    record = {
        "concept_id": "fixture", "format": "repetition", "condition": "diac",
        "fewshot_set": 1, "m1_extension": False, "pl_shard": 0,
    }
    resolved = _expected_primary_units(
        [record], label, REPO / "results/scale" / label / "pl", cfg
    )[0][0][1]
    assert resolved == REPO / "results/scale" / label / "pl" / (
        f"condition=diac__family={family}__fewshot_set=1__format=repetition__pass=pl__shard=0.parquet"
    )
