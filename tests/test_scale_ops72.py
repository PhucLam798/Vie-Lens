"""Regression checks for OPS-72 scale-only name and path bindings."""

from __future__ import annotations

import builtins
import logging
from pathlib import Path
import symtable

import pandas as pd
import pytest

import job_posthoc_c
import job_ps_steer
from scripts import analyze_core
from vilens.config import load_config
from vilens.scale_analysis import AnalysisScope, tier_labels


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_MODULES = (
    "job_e2_m1.py",
    "job_analyze_core.py",
    "scripts/analyze_core.py",
    "job_posthoc_ab.py",
    "job_posthoc_c.py",
    "job_ps_steer.py",
    "job_r2_directions.py",
    "scripts/analyze_r2.py",
    "scripts/a6_directions.py",
    "scripts/e8_summary.py",
    "scripts/e8_rate_ci.py",
    "scripts/scale_evaluate_s5.py",
    "job_scale_tier.py",
    "job_scale_equiv.py",
)


def _analysis_sources() -> list[Path]:
    return [ROOT / relative for relative in ANALYSIS_MODULES] + sorted(
        (ROOT / "src/vilens").rglob("*.py")
    )


def _undefined_function_globals(path: Path) -> list[tuple[str, str, int]]:
    source = path.read_text(encoding="utf-8")
    module = symtable.symtable(source, str(path), "exec")
    module_names = {
        symbol.get_name()
        for symbol in module.get_symbols()
        if symbol.is_assigned() or symbol.is_imported()
    }
    builtin_names = set(dir(builtins)) | {"__file__"}
    undefined: list[tuple[str, str, int]] = []

    def visit(table: symtable.SymbolTable) -> None:
        if table.get_type() in {"function", "lambda"}:
            for symbol in table.get_symbols():
                name = symbol.get_name()
                if (
                    symbol.is_global()
                    and symbol.is_referenced()
                    and name not in module_names
                    and name not in builtin_names
                ):
                    undefined.append((table.get_name(), name, table.get_lineno()))
        for child in table.get_children():
            visit(child)

    visit(module)
    return undefined


def test_analysis_modules_have_no_undefined_global_names() -> None:
    unresolved = {
        path.relative_to(ROOT).as_posix(): _undefined_function_globals(path)
        for path in _analysis_sources()
    }
    unresolved = {path: names for path, names in unresolved.items() if names}
    assert unresolved == {}


def test_collect_e2_summary_binds_config_and_preserves_family_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_collect = analyze_core._collect_e2_summary
    config = {"scale": {"models": {"gemma12b": {"family": "gemma"}}}}
    scale_scope = AnalysisScope(
        label="large", family="large", rng_key="large", results_root=None,
        reports_root=None, scale=True, group=True, tier="large",
    )
    scopes: list[AnalysisScope] = []

    def collect_base(repo, cfg, *, families, sources):
        assert cfg is config
        scopes.append(analyze_core._ACTIVE_SCOPE)
        return pd.DataFrame({"label": [families[0]]}), {
            "sources": {}, "units": [], "gate_a_max_abs_delta": {},
        }

    monkeypatch.setattr(analyze_core, "_collect_e2_summary", collect_base)
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", scale_scope)
    frame, info = original_collect(
        ROOT, config, families=["gemma12b"], sources=("primary",)
    )
    assert frame.to_dict(orient="records") == [{"label": "gemma12b"}]
    assert info["units"] == []
    assert scopes[0].label == "gemma12b"
    assert scopes[0].family == "gemma12b"
    assert scopes[0].rng_key == "gemma"
    assert scopes[0].results_root == ROOT / "results/scale/gemma12b"

    scopes.clear()
    original_scope = AnalysisScope(
        label="original", family="gemma", rng_key="original", results_root=None,
        reports_root=None, equiv=True, scale=False, group=True,
    )
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", original_scope)
    original_collect(ROOT, config, families=["gemma"], sources=("primary",))
    assert scopes[0].label == "gemma"
    assert scopes[0].family == "gemma"
    assert scopes[0].rng_key == "gemma"
    assert scopes[0].results_root == ROOT / "results/scale/_equiv/gemma"
    assert scopes[0].reports_root == ROOT / "reports/scale/_equiv/gemma"


def _active_config(label: str | None):
    cfg = load_config(ROOT / "configs/experiments.yaml")
    if label is not None:
        cfg["_active_model_label"] = label
    return cfg


@pytest.mark.parametrize("label", ["gemma12b", "qwen8b", "llama8b", "gemma1b", "qwen1p7b", "llama1b"])
def test_steering_competence_reads_are_label_keyed_for_scale(label: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _active_config(label)
    read_paths: list[Path] = []
    monkeypatch.setattr(job_ps_steer, "_read_jsonl", lambda _path: [])
    monkeypatch.setattr(job_ps_steer, "_load_competence_rows", lambda path: read_paths.append(path) or [])
    monkeypatch.setattr(job_ps_steer.steer, "selected_competent_ids", lambda *_args: ([], {}))

    job_ps_steer._primary_selection(cfg)

    expected = ROOT / "results/scale" / label / "analysis/primary" / f"family={label}" / "competence.parquet"
    assert read_paths == [expected, expected, expected]


@pytest.mark.parametrize("label", ["gemma", "qwen", "llama"])
def test_steering_competence_reads_keep_original_family_paths(label: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _active_config(None)
    read_paths: list[Path] = []
    monkeypatch.setattr(job_ps_steer, "_read_jsonl", lambda _path: [])
    monkeypatch.setattr(job_ps_steer, "_load_competence_rows", lambda path: read_paths.append(path) or [])
    monkeypatch.setattr(job_ps_steer.steer, "selected_competent_ids", lambda *_args: ([], {}))
    monkeypatch.setattr(job_ps_steer, "FAMILIES", (label,))

    job_ps_steer._primary_selection(cfg)

    assert read_paths == [ROOT / "results/analysis/primary" / f"family={label}" / "competence.parquet"]


@pytest.mark.parametrize("label", [None, "gemma12b", "qwen8b", "llama8b", "gemma1b", "qwen1p7b", "llama1b"])
def test_steering_input_table_resolves_competence_path(label: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _active_config(label)
    missing = ROOT / "results/_ops72_missing"
    monkeypatch.setattr(
        job_ps_steer,
        "_pd_input_paths",
        lambda _cfg, family, fmt: [missing / f"{family}-{fmt}.parquet", missing / f"{family}-{fmt}.json", missing / f"{family}-{fmt}.npy"],
    )
    records = {family: {fmt: [] for fmt in job_ps_steer.FORMATS} for family in job_ps_steer.FAMILIES}
    table, _failures = job_ps_steer._input_table(cfg, "primary", records, {})
    scale = label in cfg.get("scale", {}).get("models", {})
    for family in job_ps_steer.FAMILIES:
        key = label if scale else family
        root = ROOT / "results/scale" / str(label) if scale else ROOT / "results"
        expected = root / "analysis/primary" / f"family={key}" / "competence.parquet"
        assert str(expected.relative_to(ROOT)) in table


@pytest.mark.parametrize("label, family", [(None, "gemma"), ("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"), ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama")])
def test_posthoc_c_preflight_uses_scale_competence_path_and_family_p_d(
    label: str | None, family: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _active_config(label)
    monkeypatch.setattr(job_posthoc_c, "_c_results_root", lambda _cfg: tmp_path / "results")
    if label is not None:
        scope = AnalysisScope(
            label=label, family=family, rng_key=family,
            results_root=tmp_path / "results/scale" / label,
            reports_root=tmp_path / "reports/scale" / label,
            scale=True,
        )
    else:
        scope = None
    monkeypatch.setattr(job_posthoc_c, "_ACTIVE_SCOPE", scope)
    monkeypatch.setattr(job_posthoc_c, "FAMILIES", (family,))
    monkeypatch.setattr(job_posthoc_c, "LOGGER", logging.getLogger("test_scale_ops72"))
    monkeypatch.setattr(job_posthoc_c, "run_preflight", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(job_posthoc_c, "_peak_layers", lambda *_args, **_kwargs: {})
    captured: list[object] = []
    monkeypatch.setattr(job_posthoc_c, "preflight_ok", lambda checks: captured.extend(checks) or False)

    job_posthoc_c._preflight(cfg, gpu=False, records={family: []})

    root = tmp_path / "results/scale" / str(label) if label is not None else tmp_path / "results"
    key = label if label is not None else family
    competence = root / "analysis/primary" / f"family={key}" / "competence.parquet"
    p_d = root / "pd" / f"family={family}__format=translation__pass=pd__source=matched.parquet"
    details = [str(check.detail) for check in captured]
    assert any(str(competence) in detail for detail in details)
    assert any(str(p_d) in detail for detail in details)


def test_registered_tier_labels_are_covered_by_path_cases() -> None:
    cfg = load_config(ROOT / "configs/experiments.yaml")
    assert tier_labels(cfg, "large") == ["gemma12b", "qwen8b", "llama8b"]
    assert tier_labels(cfg, "small") == ["gemma1b", "qwen1p7b", "llama1b"]
