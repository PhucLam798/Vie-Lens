"""Synthetic tests for POSTHOC-ABC statistical and classification helpers."""

import numpy as np

from vilens.posthoc import (
    category_design,
    cluster_bootstrap_ols,
    direction_geometry,
    has_cjk_unified_ideograph,
    lens_rule_flags,
    pooled_language_design,
    target_language_class,
)


def test_direction_geometry_is_cosine_matrix() -> None:
    matrix = direction_geometry({"vi": np.array([1.0, 0.0]), "en": np.array([0.0, 1.0])})
    np.testing.assert_allclose(matrix, np.eye(2))


def test_regression_designs_have_expected_treatment_columns() -> None:
    x, names = category_design(["1", "2", "4+"], np.array([0.1, 0.2, 0.3]))
    assert names == ["intercept", "ntok_cat[2]", "ntok_cat[4+]", "zipf_en"]
    assert x.shape == (3, 4)
    pooled, pooled_names = pooled_language_design(
        ["en", "fr", "en"], ["1", "2", "1"], np.array([1.0, 2.0, 3.0])
    )
    assert pooled_names == ["intercept", "lang[fr]", "ntok_cat[2]", "zipf_en"]
    assert pooled.shape == (3, 4)


def test_regression_design_uses_first_observed_token_category_when_one_is_absent() -> None:
    x, names = category_design(["2", "3", "2"], np.array([0.1, 0.2, 0.3]))
    assert names == ["intercept", "ntok_cat[3]", "zipf_en"]
    assert x.shape == (3, 3)
    pooled, pooled_names = pooled_language_design(
        ["en", "fr", "en"], ["2", "3", "2"], np.array([1.0, 2.0, 3.0])
    )
    assert pooled_names == ["intercept", "lang[fr]", "ntok_cat[3]", "zipf_en"]
    assert pooled.shape == (3, 4)


def test_cluster_bootstrap_ols_recovers_synthetic_slope() -> None:
    categories = ["1", "2", "1", "2"]
    x, _ = category_design(categories, np.zeros(4))
    y = np.array([0.0, 2.0, 0.0, 2.0])
    point, draws = cluster_bootstrap_ols(
        x, y, ["a", "a", "b", "b"], resamples=20, seed=17, key="posthoc-test"
    )
    np.testing.assert_allclose(point[1], 2.0, atol=1e-12)
    assert draws.shape == (20, 3)


def test_target_language_class_precedence_and_single_form() -> None:
    concept = {}
    assert target_language_class("bonjour", concept, "fr", base_class="VI", target_form="bonjour") == "VI"
    assert target_language_class("bonjour", concept, "fr", base_class="OTHER-LANG", target_form="bonjour") == "TARGET_L"
    assert target_language_class("bonsoir", concept, "fr", base_class="OTHER-LANG", target_form="bonjour") == "OTHER-LANG"
    assert target_language_class("hello", concept, "en", base_class="VI", target_form="hello") == "VI"
    assert target_language_class("hello", concept, "en", base_class="DAMAGE", target_form="hello") == "DAMAGE"
    assert target_language_class("hello", concept, "en", base_class="OTHER-LANG", target_form="hello") == "OTHER-LANG"
    assert target_language_class("hello", concept, "en", base_class="EN", target_form="hello") == "EN"


def test_cjk_unified_ideograph_detection_excludes_other_scripts() -> None:
    assert has_cjk_unified_ideograph("你好")
    assert has_cjk_unified_ideograph("𠀀")
    assert not has_cjk_unified_ideograph("かな")
    assert not has_cjk_unified_ideograph("한글")


def test_b_rule_lens_h1_uses_each_aggregation_rise_quantity() -> None:
    aggregation_maxima = {
        "s": {"vi": 3.0, "en": 4.0, "zh": 2.0, "fr": 1.0, "id": 1.0},
        "s1": {"vi": 3.0, "en": 2.0, "zh": 2.0, "fr": 1.5, "id": 1.5},
    }
    ratios = {
        name: maxima["en"] / ((maxima["fr"] + maxima["id"]) / 2.0)
        for name, maxima in aggregation_maxima.items()
    }
    flags = {name: lens_rule_flags(maxima)[0] for name, maxima in aggregation_maxima.items()}
    assert ratios["s"] != ratios["s1"]
    assert flags["s"]
    assert not flags["s1"]
