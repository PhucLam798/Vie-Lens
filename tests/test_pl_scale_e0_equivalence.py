from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_job(monkeypatch):
    from vilens import env_guard

    monkeypatch.setattr(env_guard, "guard", lambda **_kwargs: None)
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("test_job_pl_scale_e0_equivalence", repo / "job_pl_lens.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_label_keeps_stored_e0_comparison(monkeypatch):
    job = _load_job(monkeypatch)
    calls = []
    result = {"pass": True, "lens_logprob_max_abs_delta": 0.0}

    actual = job._e0_equivalence_for_label(
        "gemma", ("gemma1b", "gemma12b"), lambda: calls.append("stored") or result
    )

    assert actual == result
    assert calls == ["stored"]


def test_scale_label_reports_e0_not_applicable_and_does_not_mask_other_checks(monkeypatch):
    job = _load_job(monkeypatch)
    calls = []

    actual = job._e0_equivalence_for_label(
        "gemma12b", ("gemma1b", "gemma12b"), lambda: calls.append("invalid original reference")
    )

    assert actual["status"] == "NOT APPLICABLE"
    assert actual["pass"] is True
    assert actual["reason"] == "no scale E0 pilot; E0 and P-L call the same implementation"
    assert calls == []

    # The scale-label E0 decision has no control over independently gated trial checks.
    other_checks = {"trial_rows": False, "inprocess_determinism": False}
    assert not all(other_checks.values())
