"""Synthetic boundary tests for the registered S0--S4 evaluator."""

from scripts.scale_evaluate import interval_overlap_status, model_status, s3_status, s4_status


def test_s2_strict_nonoverlap_and_touching_boundary() -> None:
    assert interval_overlap_status(0.0, 1.0, 1.000001, 2.0) == "HOLDS"
    assert interval_overlap_status(0.0, 1.0, 1.0, 2.0) == "FAILS"
    assert interval_overlap_status(0.0, 1.1, 1.0, 2.0) == "FAILS"
    assert interval_overlap_status(0.0, 1.0, 0.5, 2.0) == "FAILS"
    assert interval_overlap_status(None, 1.0, 2.0, 3.0) == "NOT ESTIMABLE"


def test_s4_upper_bound_is_strict_at_point_two() -> None:
    assert s4_status(0.199999) == "HOLDS"
    assert s4_status(0.20) == "FAILS"
    assert s4_status(0.200001) == "FAILS"
    assert s4_status(None) == "NOT ESTIMABLE"


def test_s3_requires_every_absolute_adjusted_coefficient_to_shrink() -> None:
    assert s3_status((-2.0, 1.0, -0.5), (-1.0, 0.5, -0.25)) == "HOLDS"
    assert s3_status((-2.0, 1.0, -0.5), (-1.0, 1.0, -0.25)) == "FAILS"
    assert s3_status((-2.0, 1.0, -0.5), (-1.0, 1.000001, -0.25)) == "FAILS"
    assert s3_status((-2.0, 1.0, -0.5), (-1.0, None, -0.25)) == "NOT ESTIMABLE"


def test_s2_s4_model_level_requires_both_evaluable_formats() -> None:
    assert model_status(("HOLDS", "HOLDS")) == "HOLDS"
    assert model_status(("HOLDS", "FAILS")) == "FAILS"
    assert model_status(("NOT ESTIMABLE", "HOLDS")) == "NOT EVALUABLE"
