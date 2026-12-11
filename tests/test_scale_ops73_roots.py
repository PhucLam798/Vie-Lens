from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import job_analyze_core
import job_scale_tier as tier_runner
from scripts import analyze_core, analyze_r2
from vilens.scale_analysis import AnalysisScope


def test_r2_uses_tier_gate_and_original_scope_keeps_original_gate(tmp_path: Path, monkeypatch) -> None:
    tier_scope = AnalysisScope(
        label="_tier_large", family="", rng_key="", results_root=tmp_path / "results/scale/_tier_large",
        reports_root=tmp_path / "reports/scale/_tier_large", scale=True, group=True, tier="large",
    )
    prior = AnalysisScope("prior", "prior", "prior", None, None)
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", prior)

    def capture_gate(**_kwargs):
        return analyze_core._report_path(tmp_path, "E5_gate.csv")

    monkeypatch.setattr(analyze_core, "_compute_la_source", capture_gate)
    result = analyze_r2._compute_la_in_scope(analyze_core, tier_scope, source="primary")
    assert result == tmp_path / "reports/scale/_tier_large/E5_gate.csv"
    assert analyze_core._ACTIVE_SCOPE is prior

    original_scope = AnalysisScope("gemma", "gemma", "gemma", None, None)
    result = analyze_r2._compute_la_in_scope(analyze_core, original_scope, source="primary")
    assert result == tmp_path / "reports/E5_gate.csv"
    assert analyze_core._ACTIVE_SCOPE is prior


def test_large_tier_gate_has_all_gemma12b_layers_for_both_formats() -> None:
    gate = Path("reports/scale/_tier_large/E5_gate.csv")
    assert gate.is_file()
    with gate.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["family"] == "gemma12b"]
    assert {row["fit_format"] for row in rows} >= {"repetition", "translation"}
    for fmt in ("repetition", "translation"):
        layers = {int(row["layer"]) for row in rows if row["fit_format"] == fmt}
        assert layers == set(range(1, 49))


def test_grouped_tier_sidecar_uses_tier_results_root_and_original_uses_legacy_root(tmp_path: Path) -> None:
    tier_scope = AnalysisScope(
        label="_tier_large", family="", rng_key="", results_root=tmp_path / "results/scale/_tier_large",
        reports_root=tmp_path / "reports/scale/_tier_large", scale=True, group=True, tier="large",
    )
    assert job_analyze_core._stage_results_root([tier_scope]) == str(tmp_path / "results/scale/_tier_large")
    original_scope = AnalysisScope("all", "", "", None, None)
    assert job_analyze_core._stage_results_root([original_scope]) is None


def _run_one_guarded_stage(
    tmp_path: Path, monkeypatch, write_paths: str | tuple[str, ...]
) -> tuple[int, str, str]:
    monkeypatch.setattr(tier_runner, "m1_outputs_complete", lambda *_, **__: True)
    monkeypatch.setattr(tier_runner, "_marker_paths", lambda *_, **__: [])
    monkeypatch.setattr(tier_runner, "stage_commands", lambda *_: [("guard_test", [["fake-stage"]])])
    monkeypatch.setattr(tier_runner, "_preflight_commands", lambda *_: [])

    def fake_subprocess_run(command, **_kwargs):
        if "--check-family-logic" not in command:
            paths = (write_paths,) if isinstance(write_paths, str) else write_paths
            for write_path in paths:
                target = tmp_path / write_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("stage output\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(tier_runner.subprocess, "run", fake_subprocess_run)
    result = tier_runner.run_tier("large", config="configs/experiments.yaml", repo=tmp_path)
    csv_path = tmp_path / "reports/scale/tier_large_stages.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    log_path = tmp_path / "reports/scale/tier_large_stage_1_guard_test.log"
    return result, row["write_guard"], log_path.read_text(encoding="utf-8")


def test_tier_guard_fails_and_records_original_tree_write(tmp_path: Path, monkeypatch) -> None:
    result, status, log = _run_one_guarded_stage(
        tmp_path, monkeypatch, "results/analysis/primary/provenance/stray.json"
    )
    assert result == 1
    assert status == "FAIL"
    assert "results/analysis/primary/provenance/stray.json" in log
    with (tmp_path / "reports/scale/tier_large_stages.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert "results/analysis/primary/provenance/stray.json" in row["out_of_root_paths"]


def test_tier_guard_passes_for_scale_root_write(tmp_path: Path, monkeypatch) -> None:
    result, status, log = _run_one_guarded_stage(
        tmp_path, monkeypatch, "results/scale/gemma12b/analysis/primary/new.parquet"
    )
    assert result == 0
    assert status == "PASS"
    assert "POST_STAGE_WRITE_GUARD=PASS" in log


def test_tier_guard_ignores_only_agent_bookkeeping_files(tmp_path: Path, monkeypatch) -> None:
    result, status, log = _run_one_guarded_stage(
        tmp_path,
        monkeypatch,
        ("update_progress.md", "reports/SCALE-S6w.md", "codex_logs/x.md"),
    )
    assert result == 0
    assert status == "PASS"
    assert (
        "INFO write_guard_ignored_bookkeeping_paths="
        "codex_logs/x.md;reports/SCALE-S6w.md;update_progress.md"
    ) in log
    assert "POST_STAGE_WRITE_GUARD=PASS out_of_root_paths=none" in log


def test_tier_guard_still_fails_for_other_out_of_root_writes(tmp_path: Path, monkeypatch) -> None:
    paths = (
        "reports/E5_gate.csv",
        "reports/r5/x.csv",
        "results/analysis/x",
        "AGENTS.md",
    )
    for index, path in enumerate(paths):
        result, status, log = _run_one_guarded_stage(
            tmp_path / f"case_{index}", monkeypatch, path
        )
        assert result == 1
        assert status == "FAIL"
        assert "INFO write_guard_ignored_bookkeeping_paths=none" in log
        assert path in log
