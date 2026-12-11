from __future__ import annotations

from pathlib import Path

import job_scale_tier as runner


LABELS = {
    "large": ("gemma12b", "qwen8b", "llama8b"),
    "small": ("gemma1b", "qwen1p7b", "llama1b"),
}


def test_stage_commands_match_s6m_part_d_exactly() -> None:
    large = runner.stage_commands("large", LABELS["large"])
    small = runner.stage_commands("small", LABELS["small"])
    assert [stage for stage, _ in large] == ["E5_gate", "core_competence_c1", "checkpoint_h", "posthoc_ab", "R2"]
    assert large[0][1] == [["scripts/a6_directions.py", "--config", "configs/experiments.yaml", "--tier", "large"]]
    assert large[1][1] == [
        ["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--model", label, "--stages", "core", "competence", "c1"]
        for label in LABELS["large"]
    ]
    assert large[2][1] == [["job_analyze_core.py", "--config", "configs/experiments.yaml", "--confirm-checkpoint-h", "--tier", "large", "--stages", "checkpoint_h"]]
    assert large[3][1] == [["job_posthoc_ab.py", "--config", "configs/experiments.yaml", "--model", label] for label in LABELS["large"]]
    assert large[4][1] == [["job_r2_directions.py", "--config", "configs/experiments.yaml", "--tier", "large"]]
    assert small[0][1] == [["scripts/a6_directions.py", "--config", "configs/experiments.yaml", "--tier", "small"]]
    assert small[1][1][0][5] == "gemma1b"
    assert [stage for stage, _ in small] == [stage for stage, _ in large]


def test_runner_refuses_missing_m1_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "REPO", tmp_path)
    assert runner.m1_outputs_complete("large", LABELS["large"], repo=tmp_path) is False
    assert runner.main(["--tier", "large"]) == 2


def test_stops_at_first_failed_stage_and_writes_only_completed_rows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "REPO", tmp_path)
    monkeypatch.setattr(runner, "m1_outputs_complete", lambda *_, **__: True)
    monkeypatch.setattr(runner, "stage_outputs_complete", lambda *_: True)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        class Result:
            returncode = 7 if len(calls) == 3 else 0
        return Result()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = runner.run_tier("large", config="configs/experiments.yaml", repo=tmp_path)
    assert result == 7
    # First stage preflight, family logic check, and first actual command; no later stage starts.
    assert len(calls) == 3
    assert (tmp_path / "reports/scale/tier_large_stages.csv").is_file()


def test_from_stage_requires_prior_outputs(tmp_path: Path) -> None:
    assert not runner.stage_outputs_complete("large", 1, LABELS["large"], repo=tmp_path)


def test_from_stage_refuses_to_resume_without_prior_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "m1_outputs_complete", lambda *_, **__: True)
    monkeypatch.setattr(runner, "stage_outputs_complete", lambda *_, **__: False)
    result = runner.run_tier("large", config="configs/experiments.yaml", repo=tmp_path, from_stage=2)
    assert result == 2
    assert not (tmp_path / "reports/scale/tier_large_stages.csv").exists()

