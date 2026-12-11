"""Synthetic unit checks for descriptive E8 Wilson intervals."""

from __future__ import annotations

import pytest

from scripts.e8_rate_ci import rate_gate, selected_peak_flag, wilson_interval


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(5, 10, 0.95)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_interval_boundaries() -> None:
    assert wilson_interval(0, 10, 0.95)[0] == 0.0
    assert wilson_interval(10, 10, 0.95)[1] == 1.0


def test_rate_gate_rejects_synthetic_mismatch() -> None:
    assert rate_gate(0.0, 6, 6)
    assert not rate_gate(0.01, 6, 6)
    assert not rate_gate(0.0, 5, 6)


def test_selected_peak_flag_only_marks_recorded_k1_peak() -> None:
    peaks = {"gemma": 18}
    assert selected_peak_flag("gemma", "k1", 18, peaks)
    assert not selected_peak_flag("gemma", "k1", 17, peaks)
    assert not selected_peak_flag("gemma", "random", 18, peaks)
    assert not selected_peak_flag("gemma", "k2", 18, peaks)
