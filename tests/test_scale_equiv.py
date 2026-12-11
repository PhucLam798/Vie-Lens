"""Pure-CSV and stored-output tests for the scale equivalence helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import job_scale_equiv
from job_scale_equiv import compare_csv
import job_posthoc_c
import job_posthoc_ab
from job_analyze_core import _analysis_args
from scripts.e8_summary import summarize
from scripts import a6_directions
from scripts import analyze_core
from scripts import analyze_r2
from vilens.config import load_config
from vilens.scale_analysis import apply_analysis_selection


@pytest.fixture(autouse=True)
def _explicit_equivalence_selector(monkeypatch):
    """Keep helper tests explicit now that the runner has no scratch default."""
    if "VIELENS_EQUIV_NAME" not in os.environ:
        monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_test")


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("family", "layer", "value"))
        writer.writeheader()
        writer.writerows(rows)


def test_equivalence_core_arguments_use_model_without_conflicting_family():
    args = _analysis_args("configs/experiments.yaml", "core", "gemma", "gemma", True)
    assert "--model" in args
    assert args[args.index("--model") + 1] == "gemma"
    assert "--family" not in args


def test_original_family_arguments_remain_unchanged_without_model_selection():
    args = _analysis_args("configs/experiments.yaml", "core", "gemma")
    assert args[args.index("--family") + 1] == "gemma"
    assert "--model" not in args


def test_pre_b_scale_input_audit_exposes_only_registered_family_key_mismatch():
    """Pre-fix expectations and producer files differ only in the family key."""
    rows = job_scale_equiv._scale_input_specs("configs/experiments.yaml", pre_b=True)
    for label, family in (
        ("gemma12b", "gemma"), ("qwen8b", "qwen"), ("llama8b", "llama"),
        ("gemma1b", "gemma"), ("qwen1p7b", "qwen"), ("llama1b", "llama"),
    ):
        row = next(
            item for item in rows
            if item["label"] == label and item["stage"] == "E2 M1"
            and f"family={label}__" in item["consumer_path"]
            and "format=repetition" in item["consumer_path"]
            and "shard=0" in item["consumer_path"]
        )
        assert row["consumer_path"].replace(f"family={label}", f"family={family}") == row["actual_path"]
        assert row["disk_status"] == "MISSING"
        assert row["actual_status"] == "PRESENT"
        assert row["agreement"] == "MATCH"


def test_regenerated_e5_gate_is_seeded_only_into_isolated_label_root(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    source = tmp_path / "reports/scale/_equiv_test/_group/E5_gate.csv"
    source.parent.mkdir(parents=True)
    source.write_text("family,gate_pass\ngemma,true\nqwen,false\n", encoding="utf-8")

    copied = job_scale_equiv._seed_e5_gate_input("gemma")

    assert copied == tmp_path / "reports/scale/_equiv_test/gemma/E5_gate.csv"
    assert copied.read_text(encoding="utf-8") == "family,gate_pass\ngemma,true\n"
    assert source.read_text(encoding="utf-8") == "family,gate_pass\ngemma,true\nqwen,false\n"


def test_e5_gate_seed_archives_different_prior_label_input(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    source = tmp_path / "reports/scale/_equiv_test/_group/E5_gate.csv"
    target = tmp_path / "reports/scale/_equiv_test/gemma/E5_gate.csv"
    source.parent.mkdir(parents=True)
    target.parent.mkdir(parents=True)
    source.write_text("family,gate_pass\ngemma,true\n", encoding="utf-8")
    target.write_text("preserved partial\n", encoding="utf-8")

    job_scale_equiv._reset_seed_state()
    copied = job_scale_equiv._seed_e5_gate_input("gemma")
    assert copied.read_text(encoding="utf-8") == "family,gate_pass\ngemma,true\n"
    backups = list(target.parent.glob("_prev_*/E5_gate.csv"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "preserved partial\n"


def test_seed_target_archives_conflicting_equiv_file_and_records_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    job_scale_equiv._reset_seed_state()
    target = tmp_path / "reports/scale/_equiv_test/llama/posthoc/C_rates.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old\n")
    job_scale_equiv._seed_target(target, b"new\n")
    assert target.read_bytes() == b"new\n"
    backup, = target.parent.glob("_prev_*/C_rates.csv")
    assert backup.read_bytes() == b"old\n"
    manifest = tmp_path / "reports/scale/_equiv_test/seed_manifest.json"
    entry, = json.loads(manifest.read_text())["seeded_files"]
    assert entry["sha256"] == hashlib.sha256(b"new\n").hexdigest()


def test_seeded_only_detection_requires_seed_time_file_signature(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    job_scale_equiv._reset_seed_state()
    target = tmp_path / "reports/scale/_equiv_test/llama/E8_rates.csv"
    job_scale_equiv._seed_target(target, b"family,value\nllama,1\n")
    row = {"status": "PASS"}
    job_scale_equiv._mark_seed_status(row, target)
    assert row["status"] == "SEEDED_ONLY"
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    assert not job_scale_equiv._seeded_only(target)


def test_seed_target_refuses_paths_outside_equiv(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    with pytest.raises(ValueError, match="outside reports/scale/_equiv"):
        job_scale_equiv._seed_target(tmp_path / "reports/original.csv", b"x")


def test_a1_primary_m1_inputs_are_copied_with_source_and_destination_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_test")
    job_scale_equiv._reset_seed_state()
    labels = ("gemma", "qwen", "llama")
    formats = ("repetition", "translation", "cloze")
    sources = {}
    for label in labels:
        for fmt in formats:
            name = f"family={label}__format={fmt}__pass=m1__source=primary.parquet"
            source = tmp_path / "results/analysis/m1/primary" / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"fixture:{label}:{fmt}".encode())
            sources[(label, fmt)] = source

    copied = job_scale_equiv._seed_primary_m1_inputs(labels)

    assert len(copied) == 9
    for label in labels:
        for fmt in formats:
            source = sources[(label, fmt)]
            destination = (
                tmp_path / "results/scale/_equiv_test" / label
                / "analysis/m1/primary" / source.name
            )
            assert destination.read_bytes() == source.read_bytes()
    manifest = json.loads(
        (tmp_path / "reports/scale/_equiv_test/seed_manifest.json").read_text()
    )
    entries = manifest["seeded_files"]
    assert len(entries) == 9
    for entry in entries:
        source = tmp_path / entry["source_path"]
        destination = tmp_path / entry["destination_path"]
        expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        assert entry["source_sha256"] == expected_hash
        assert entry["destination_sha256"] == expected_hash
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash


def test_a1_primary_m1_seed_fails_loudly_when_any_source_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_test")
    labels = ("gemma", "qwen", "llama")
    formats = ("repetition", "translation", "cloze")
    for label in labels:
        for fmt in formats:
            if (label, fmt) == ("llama", "cloze"):
                continue
            name = f"family={label}__format={fmt}__pass=m1__source=primary.parquet"
            source = tmp_path / "results/analysis/m1/primary" / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"fixture")

    with pytest.raises(FileNotFoundError, match="family=llama__format=cloze"):
        job_scale_equiv._seed_primary_m1_inputs(labels)


def test_posthoc_c_arm_inputs_are_copied_with_hashes_for_all_original_families(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_test")
    job_scale_equiv._reset_seed_state()
    labels = ("gemma", "qwen", "llama")
    arms = (
        "raw_en", "raw_fr", "raw_zh", "raw_id",
        "norm_matched_fr", "norm_matched_zh", "norm_matched_id",
    )
    sources = {}
    for label in labels:
        for arm in arms:
            source = tmp_path / "results/posthoc_c" / f"family={label}__arm={arm}.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"fixture:{label}:{arm}\n".encode())
            sources[(label, arm)] = source

    copied = job_scale_equiv._seed_c_arm_inputs(labels)

    assert len(copied) == 21
    for (label, arm), source in sources.items():
        destination = (
            tmp_path / "results/scale/_equiv_test" / label / "posthoc_c" / source.name
        )
        assert destination.read_bytes() == source.read_bytes()
    manifest = json.loads(
        (tmp_path / "reports/scale/_equiv_test/seed_manifest.json").read_text()
    )
    entries = manifest["seeded_files"]
    assert len(entries) == 21
    for entry in entries:
        source = tmp_path / entry["source_path"]
        destination = tmp_path / entry["destination_path"]
        expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        assert entry["source_sha256"] == expected_hash
        assert entry["destination_sha256"] == expected_hash
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash


def test_posthoc_c_arm_seed_fails_loudly_for_missing_family_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_test")
    labels = ("gemma", "qwen", "llama")
    arms = (
        "raw_en", "raw_fr", "raw_zh", "raw_id",
        "norm_matched_fr", "norm_matched_zh", "norm_matched_id",
    )
    for label in labels:
        for arm in arms:
            if (label, arm) == ("llama", "norm_matched_id"):
                continue
            source = tmp_path / "results/posthoc_c" / f"family={label}__arm={arm}.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"fixture\n")

    with pytest.raises(FileNotFoundError, match="family=llama__arm=norm_matched_id"):
        job_scale_equiv._seed_c_arm_inputs(labels)


def test_cpu_equivalence_seeds_primary_m1_before_any_analysis_stage(monkeypatch):
    order = []
    labels = ("gemma", "qwen", "llama")
    monkeypatch.setattr(job_scale_equiv, "_seed_all_equiv_inputs", lambda selected, _ids: order.append(("m1", tuple(selected))) or [])
    monkeypatch.setattr(job_scale_equiv, "_run_e5_gate", lambda _config: order.append(("e5",)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_core", lambda label, _config: order.append(("core", label)))
    monkeypatch.setattr(job_scale_equiv, "_call", lambda args: order.append(("call", args[0])))
    monkeypatch.setattr(job_scale_equiv, "load_config", lambda _config: {})
    monkeypatch.setattr(job_scale_equiv, "study_models", lambda _cfg: {label: {"hf_id": label} for label in labels})
    monkeypatch.setattr(job_scale_equiv, "_seed_group_checkpoint_inputs", lambda label, _model: order.append(("group-seed", label)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_posthoc", lambda label, _config, _model: order.append(("posthoc", label)))
    monkeypatch.setattr(job_scale_equiv, "_run_r2_group", lambda _config: order.append(("r2",)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_post_r2", lambda label, _config, _model: order.append(("post-r2", label)))
    monkeypatch.setattr(job_scale_equiv, "run_gate", lambda _config, selected: order.append(("gate", tuple(selected))) or 0)

    assert job_scale_equiv.run_cpu_stages("fixture.yaml", labels) == 0
    assert order[0] == ("m1", labels)
    assert order.index(("m1", labels)) < order.index(("e5",)) < order.index(("core", "gemma"))


def test_c_smoke_prepares_references_then_e8_if_missing_then_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    order = []
    monkeypatch.setattr(job_scale_equiv, "study_models", lambda _cfg: {
        "llama": {"hf_id": "meta-llama/Llama-3.2-3B"}
    })
    monkeypatch.setattr(job_scale_equiv, "_seed_c_summary_inputs", lambda label, model_id: order.append(("seed", label, model_id)))
    monkeypatch.setattr(job_scale_equiv, "_call", lambda args: order.append(("call", args)))
    job_scale_equiv._reset_seed_state()
    job_scale_equiv._run_c_smoke({}, "configs/experiments.yaml", "llama")
    assert order[0] == ("seed", "llama", "meta-llama/Llama-3.2-3B")
    assert order[1][1][0] == "scripts/e8_summary.py"
    assert order[2][1][0] == "job_posthoc_c.py"
    assert order[2][1][-1] == "--resummarize"


def test_e5_gate_is_grouped_regenerated_output_not_seeded_reference():
    assert "E5_gate.csv" in job_scale_equiv.GROUPED_PATTERNS
    assert "E5_gate.csv" not in job_scale_equiv.NOT_REGENERATED
    assert "E5_gate.csv" not in job_scale_equiv.SEEDED_REFERENCE


def test_r2_is_grouped_and_compared_once(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setattr(job_scale_equiv, "_call", lambda args: calls.append(args))
    calls = []
    grouped = tmp_path / "reports/scale/_equiv_test/_group"
    grouped.mkdir(parents=True)
    prior = grouped / "R2_alignment.csv"
    prior.write_text("old scratch\n", encoding="utf-8")

    job_scale_equiv._run_r2_group("configs/experiments.yaml")

    assert calls == [["job_r2_directions.py", "--config", "configs/experiments.yaml", "--equiv-group"]]
    archived, = grouped.glob("_prev_*/R2_alignment.csv")
    assert archived.read_text(encoding="utf-8") == "old scratch\n"
    assert any("R2_*.csv" in pattern for pattern in job_scale_equiv.GROUPED_PATTERNS)


def test_post_smoke_seeds_prior_inputs_then_runs_e8_ci_and_c(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    monkeypatch.setattr(job_scale_equiv, "study_models", lambda _cfg: {
        "llama": {"hf_id": "meta-llama/Llama-3.2-3B"}
    })
    order = []
    monkeypatch.setattr(job_scale_equiv, "_seed_group_checkpoint_inputs", lambda label, model: order.append(("core-seed", label, model)))
    monkeypatch.setattr(job_scale_equiv, "_seed_c_summary_inputs", lambda label, model: order.append(("c-seed", label, model)))
    monkeypatch.setattr(job_scale_equiv, "_archive_generated_target", lambda path: order.append(("archive", path.name)))
    monkeypatch.setattr(job_scale_equiv, "_call", lambda args: order.append(("call", args[0])))

    job_scale_equiv._run_post_smoke({}, "configs/experiments.yaml", "llama")

    assert order[0] == ("core-seed", "llama", "meta-llama/Llama-3.2-3B")
    assert [row[1] for row in order if row[0] == "call"] == [
        "scripts/e8_summary.py", "scripts/e8_rate_ci.py", "job_posthoc_c.py"
    ]
    assert order[-2] == ("c-seed", "llama", "meta-llama/Llama-3.2-3B")
    assert "R2 skipped for llama" in capsys.readouterr().out


def test_e5_gate_stage_uses_frozen_a6_computation_and_isolated_output(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    source_cfg = {"pd": {"families": ["gemma", "qwen", "llama"]}}
    monkeypatch.setattr(job_scale_equiv, "load_config", lambda _path: source_cfg)
    calls = []

    def collect(cfg, *, repo):
        calls.append(("collect", cfg["pd"]["families"], repo))
        return pd.DataFrame([{"family": "llama", "gate_pass": True}])

    def write(frame, *, report_md, report_csv):
        calls.append(("write", report_md, report_csv))
        report_md.write_text("smoke\n", encoding="utf-8")
        frame.to_csv(report_csv, index=False)

    monkeypatch.setattr(a6_directions, "collect_a6", collect)
    monkeypatch.setattr(a6_directions, "write_report", write)
    path = job_scale_equiv._run_e5_gate(
        "configs/experiments.yaml", labels=("llama",), output_label="_smoke/llama"
    )

    assert path == tmp_path / "reports/scale/_equiv_test/_smoke/llama/E5_gate.csv"
    assert path.is_file()
    assert calls[0] == ("collect", ["llama"], tmp_path)
    assert calls[1][0] == "write"
    assert source_cfg["pd"]["families"] == ["gemma", "qwen", "llama"]
    assert not (tmp_path / "reports/E5_gate.csv").exists()


def test_label_summary_seed_filters_and_archives_differing_target(tmp_path, monkeypatch):
    monkeypatch.setattr(job_scale_equiv, "REPO", tmp_path)
    job_scale_equiv._reset_seed_state()
    source = tmp_path / "source.csv"
    target = tmp_path / "reports/scale/_equiv_test/isolated/gemma.csv"
    source.write_text("family,value\ngemma,1\nqwen,2\nllama,3\n", encoding="utf-8")

    copied = job_scale_equiv._seed_label_csv(source, target, "gemma", "unused-id")

    assert copied.read_text(encoding="utf-8") == "family,value\ngemma,1\n"
    job_scale_equiv._seed_label_csv(source, target, "qwen", "unused-id")
    assert target.read_text(encoding="utf-8") == "family,value\nqwen,2\n"
    backup, = target.parent.glob("_prev_*/gemma.csv")
    assert backup.read_text(encoding="utf-8") == "family,value\ngemma,1\n"


def test_equivalence_csv_comparison_sorts_keys_and_compares_numeric_values_exactly(tmp_path):
    repo = tmp_path
    original = repo / "reports/E8_rates.csv"
    reproduced = repo / "reports/scale/_equiv_test/gemma/E8_rates.csv"
    _write(original, [
        {"family": "gemma", "layer": "2", "value": "0.5"},
        {"family": "qwen", "layer": "1", "value": "0.3"},
        {"family": "gemma", "layer": "1", "value": "0.2"},
    ])
    _write(reproduced, [
        {"family": "gemma", "layer": "1", "value": "0.20000000000000001"},
        {"family": "gemma", "layer": "2", "value": "0.5"},
    ])
    result = compare_csv(original, reproduced, "gemma", "id")
    assert result["status"] == "PASS"
    assert result["n_exact_mismatch"] == 0
    assert result["n_within_tol"] == 0
    assert result["rows_original"] == 2
    assert result["rows_reproduced"] == 2


def test_equivalence_csv_comparison_detects_one_ulp_difference(tmp_path):
    repo = tmp_path
    original = repo / "reports/E8_rates.csv"
    reproduced = repo / "reports/scale/_equiv_test/gemma/E8_rates.csv"
    _write(original, [{"family": "gemma", "layer": "1", "value": "0.2"}])
    _write(reproduced, [{"family": "gemma", "layer": "1", "value": "0.20000000000000004"}])
    result = compare_csv(original, reproduced, "gemma", "id")
    assert result["status"] == "FAIL"
    assert result["n_exact_mismatch"] == 1


def test_equivalence_per_label_empty_selection_is_failure(tmp_path):
    original = tmp_path / "reports/E8_rates.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/llama/E8_rates.csv"
    _write(original, [{"family": "llama", "layer": "1", "value": "0.2"}])
    _write(reproduced, [{"family": "qwen", "layer": "1", "value": "0.2"}])
    result = compare_csv(original, reproduced, "llama", "unused-id")
    assert result["status"] == "EMPTY"
    assert result["rows_original"] == 1
    assert result["rows_reproduced"] == 0


def test_equivalence_filter_uses_identity_value_found_in_committed_file(tmp_path):
    original = tmp_path / "reports/posthoc/A_summary.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/llama/posthoc/A_summary.csv"
    original.parent.mkdir(parents=True)
    reproduced.parent.mkdir(parents=True)
    original.write_text("model,format,value\nmeta-llama/Llama-3.2-3B,repetition,2\n", encoding="utf-8")
    reproduced.write_text("model,format,value\nmeta-llama/Llama-3.2-3B,repetition,2\n", encoding="utf-8")
    result = compare_csv(original, reproduced, "llama", "meta-llama/Llama-3.2-3B")
    assert result["id_column"] == "model"
    assert result["id_value"] == "meta-llama/Llama-3.2-3B"
    assert result["status"] == "PASS"


def test_equivalence_changed_cell_fails_exactly(tmp_path):
    original = tmp_path / "reports/E8_rates.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/llama/E8_rates.csv"
    _write(original, [{"family": "llama", "layer": "1", "value": "0.2"}])
    _write(reproduced, [{"family": "llama", "layer": "1", "value": "0.21"}])
    result = compare_csv(original, reproduced, "llama", "unused-id")
    assert result["status"] == "FAIL"
    assert result["n_exact_mismatch"] == 1


def _write_custom_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def test_comparator_ignores_registered_provenance_column(tmp_path):
    original = tmp_path / "reports/E2-E5_e2_units.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/_group/E2-E5_e2_units.csv"
    header = ["family", "unit", "value", "code_tree_sha256"]
    _write_custom_csv(original, header, [{"family": "gemma", "unit": "a", "value": "1", "code_tree_sha256": "old"}])
    _write_custom_csv(reproduced, header, [{"family": "gemma", "unit": "a", "value": "1", "code_tree_sha256": "new"}])
    result = compare_csv(original, reproduced, None, None)
    assert result["status"] == "PASS"
    assert result["excluded_columns"] == "code_tree_sha256"
    assert result["cells"] == 3


def test_comparator_tolerance_is_only_used_for_named_numeric_files(tmp_path):
    original = tmp_path / "reports/posthoc/A_summary.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/gemma/posthoc/A_summary.csv"
    header = ["family", "format", "estimate"]
    _write_custom_csv(original, header, [{"family": "gemma", "format": "repetition", "estimate": "0.5"}])
    _write_custom_csv(reproduced, header, [{"family": "gemma", "format": "repetition", "estimate": "0.5000005"}])
    tolerated = compare_csv(original, reproduced, "gemma", "id")
    assert tolerated["status"] == "PASS_TOL"
    assert tolerated["n_within_tol"] == 1
    assert tolerated["n_exact_mismatch"] == 0

    exact_original = tmp_path / "reports/E8_rates.csv"
    exact_reproduced = tmp_path / "reports/scale/_equiv_test/gemma/E8_rates.csv"
    _write_custom_csv(exact_original, ["family", "value"], [{"family": "gemma", "value": "0.5"}])
    _write_custom_csv(exact_reproduced, ["family", "value"], [{"family": "gemma", "value": "0.5000005"}])
    exact = compare_csv(exact_original, exact_reproduced, "gemma", "id")
    assert exact["status"] == "FAIL"
    assert exact["n_within_tol"] == 0


@pytest.mark.parametrize("relative", sorted(job_scale_equiv.TOLERANCE_FILES))
def test_each_ops59_tolerance_file_accepts_only_small_numeric_delta(tmp_path, relative):
    original = tmp_path / "reports" / relative
    reproduced = tmp_path / "reports/scale/_equiv_test/gemma" / relative
    _write_custom_csv(original, ["family", "estimate"], [{"family": "gemma", "estimate": "1.0"}])
    _write_custom_csv(reproduced, ["family", "estimate"], [{"family": "gemma", "estimate": "1.0000005"}])
    result = compare_csv(original, reproduced, "gemma", "id")
    assert result["status"] == "PASS_TOL"
    assert result["n_within_tol"] == 1


def test_comparator_flag_difference_is_exact_even_in_tolerance_file(tmp_path):
    original = tmp_path / "reports/E5_gate.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/_group/E5_gate.csv"
    header = ["family", "c_random", "gate_pass"]
    _write_custom_csv(original, header, [{"family": "gemma", "c_random": "0.1", "gate_pass": "True"}])
    _write_custom_csv(reproduced, header, [{"family": "gemma", "c_random": "0.1000001", "gate_pass": "False"}])
    result = compare_csv(original, reproduced, None, None)
    assert result["status"] == "FAIL"
    assert result["n_exact_mismatch"] == 1
    assert result["n_within_tol"] == 1


def test_comparator_tolerance_limit_is_enforced(tmp_path):
    original = tmp_path / "reports/E8_delta.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/gemma/E8_delta.csv"
    header = ["family", "mean_delta"]
    _write_custom_csv(original, header, [{"family": "gemma", "mean_delta": "0.1"}])
    _write_custom_csv(reproduced, header, [{"family": "gemma", "mean_delta": "0.1000011"}])
    result = compare_csv(original, reproduced, "gemma", "id")
    assert result["status"] == "FAIL"
    assert result["n_exact_mismatch"] == 1
    assert result["n_within_tol"] == 0


def test_posthoc_equiv_reads_full_grouped_primary_summaries(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "configs/experiments.yaml")
    scope = apply_analysis_selection(cfg, "qwen", repo=tmp_path, equiv=True)[0]
    monkeypatch.setattr(job_posthoc_ab, "REPO", tmp_path)
    monkeypatch.setattr(job_posthoc_ab, "_ACTIVE_SCOPE", scope)
    expected = tmp_path / "reports/scale/_equiv/_group"
    assert job_posthoc_ab._frozen_summary_root() == expected

    source = expected / "E2-E5_rules.csv"
    source.parent.mkdir(parents=True)
    source.write_text(
        "model,format,metric,target_lang,item_set,metric_variant,value,ci_low,ci_high\n"
        "gemma-id,repetition,M_L,en,cf729,s,1,0,2\n"
        "qwen-id,repetition,M_L,en,cf729,s,3,2,4\n", encoding="utf-8"
    )
    rules = pd.read_csv(job_posthoc_ab._frozen_summary_root() / "E2-E5_rules.csv")
    source_row, line = job_posthoc_ab._lookup_rule_value(rules, "qwen-id", "repetition", "M_L", "en", "s")
    assert source_row["value"] == 3
    assert line == 3


def test_posthoc_equiv_a_curve_filter_keeps_only_selected_model(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "configs/experiments.yaml")
    scope = apply_analysis_selection(cfg, "qwen", repo=tmp_path, equiv=True)[0]
    monkeypatch.setattr(job_posthoc_ab, "REPO", tmp_path)
    monkeypatch.setattr(job_posthoc_ab, "_ACTIVE_SCOPE", scope)
    group = tmp_path / "reports/scale/_equiv/_group"
    group.mkdir(parents=True)
    pd.DataFrame([
        {"model": "gemma-id", "metric": "LA", "target_lang": "en", "format": "repetition", "layer": 1, "value": 0.9},
        {"model": "qwen-id", "metric": "LA", "target_lang": "en", "format": "repetition", "layer": 1, "value": 0.1},
    ]).to_csv(group / "E2-E5_la_curves.csv", index=False)
    stored = tmp_path / "results/scale/_equiv_test/qwen/analysis/primary/family=qwen/la.parquet"
    stored.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"metric": "LA", "target_lang": "en", "format": "repetition", "layer": 1, "value": 0.1},
    ])), stored)
    recomputed = pd.DataFrame([
        {"model": "qwen-id", "metric": "LA", "target_lang": "en", "format": "repetition", "layer": 1, "value": 0.1},
    ])

    comparison, report_curves, _parquet_curves = job_posthoc_ab._stored_la_comparisons(
        recomputed, {"qwen-id": "qwen"}
    )

    assert report_curves["model"].tolist() == ["qwen-id"]
    assert comparison["family"].tolist() == ["qwen"]


def test_c_saved_arm_paths_filter_model_scope_but_default_keeps_all(tmp_path):
    arm_root = tmp_path / "posthoc_c"
    arm_root.mkdir()
    for label in ("gemma", "qwen", "llama"):
        (arm_root / f"family={label}__arm=raw_en.jsonl").write_text("{}\n", encoding="utf-8")
    (arm_root / "family=llama__arm=raw_en__c0.jsonl").write_text("{}\n", encoding="utf-8")
    selected = job_posthoc_c._saved_arm_paths(tmp_path, ("llama",), scoped=True)
    default = job_posthoc_c._saved_arm_paths(tmp_path, ("llama",), scoped=False)
    assert [path.name for path in selected] == ["family=llama__arm=raw_en.jsonl"]
    assert len(default) == 3


def test_c_a10_absolute_counts_only_apply_to_original_labels():
    job_posthoc_c._check_a10_en_counts([{"family": "gemma", "a10_en": 266}, {"family": "llama12b", "a10_en": 1}])
    with pytest.raises(AssertionError, match="expected 266"):
        job_posthoc_c._check_a10_en_counts([{"family": "gemma", "a10_en": 265}])


def test_grouped_equivalence_comparison_keeps_all_three_models(tmp_path):
    original = tmp_path / "reports/checkpoint_h_verdicts.csv"
    reproduced = tmp_path / "reports/scale/_equiv_test/_group/checkpoint_h_verdicts.csv"
    original.parent.mkdir(parents=True)
    reproduced.parent.mkdir(parents=True)
    contents = "model,verdict\ngemma,H1\nqwen,H2\nllama,inconclusive\n"
    original.write_text(contents, encoding="utf-8")
    reproduced.write_text(contents, encoding="utf-8")

    result = compare_csv(original, reproduced, None, None)

    assert result["status"] == "PASS"
    assert result["rows_original"] == 3
    assert result["rows_reproduced"] == 3


def test_group_scope_reads_each_label_root_and_writes_only_group_reports(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "configs/experiments.yaml")
    scopes = apply_analysis_selection(cfg, None, repo=tmp_path, equiv_group=True)
    monkeypatch.setattr(analyze_core, "_ACTIVE_SCOPE", scopes[0])

    assert cfg["pd"]["families"] == ["llama", "qwen", "gemma"]
    assert analyze_core._family_root(tmp_path, "primary", "gemma") == (
        tmp_path / "results/scale/_equiv/gemma/analysis/primary/family=gemma"
    )
    assert analyze_core._family_root(tmp_path, "primary", "qwen") == (
        tmp_path / "results/scale/_equiv/qwen/analysis/primary/family=qwen"
    )
    assert analyze_core._report_path(tmp_path, "checkpoint_h_rules.csv") == (
        tmp_path / "reports/scale/_equiv_test/_group/checkpoint_h_rules.csv"
    )
    assert analyze_core._results_path(tmp_path, "placeholder") == (
        tmp_path / "results/scale/_equiv_test/_group/placeholder"
    )


def test_r2_group_scope_keeps_original_inputs_and_uses_group_reports(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).parents[1] / "configs/experiments.yaml")
    scopes = apply_analysis_selection(cfg, None, repo=tmp_path, equiv_group=True)
    monkeypatch.setattr(analyze_r2, "_ACTIVE_SCOPE", scopes[0])

    assert cfg["pd"]["families"] == ["llama", "qwen", "gemma"]
    assert cfg["pd"]["results_dir"] == "results/pd"
    assert cfg["pl"]["results_dir"] == "results/pl"
    assert analyze_r2._reports_root(tmp_path) == tmp_path / "reports/scale/_equiv_test/_group"


def test_per_label_equiv_still_uses_its_existing_roots(tmp_path):
    cfg = load_config(Path(__file__).parents[1] / "configs/experiments.yaml")
    scope = apply_analysis_selection(cfg, "qwen", repo=tmp_path, equiv=True)[0]
    assert scope.results_root == tmp_path / "results/scale/_equiv_test/qwen"
    assert scope.reports_root == tmp_path / "reports/scale/_equiv_test/qwen"


def test_cpu_equivalence_regenerates_e5_before_consumers_and_checkpoint_h(monkeypatch):
    calls = []
    monkeypatch.setattr(job_scale_equiv, "REPO", Path("/tmp/s3bfix-test"))
    monkeypatch.setattr(job_scale_equiv, "load_config", lambda _path: {})
    monkeypatch.setattr(job_scale_equiv, "_seed_all_equiv_inputs", lambda labels, _ids: calls.append(("seed_inputs", tuple(labels))) or [])
    monkeypatch.setattr(job_scale_equiv, "_run_e5_gate", lambda _cfg: calls.append(("e5_gate", "_group")))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_core", lambda label, _cfg: calls.append(("core", label)))
    monkeypatch.setattr(job_scale_equiv, "study_models", lambda _cfg: {name: {"hf_id": name} for name in ("gemma", "qwen", "llama")})
    monkeypatch.setattr(job_scale_equiv, "_seed_group_checkpoint_inputs", lambda label, _model: calls.append(("copy", label)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_posthoc", lambda label, _cfg, _model: calls.append(("posthoc", label)))
    monkeypatch.setattr(job_scale_equiv, "_run_r2_group", lambda _cfg: calls.append(("r2_group",)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_post_r2", lambda label, _cfg, _model: calls.append(("post_r2", label)))
    monkeypatch.setattr(job_scale_equiv, "_call", lambda args: calls.append(("group", args)))
    monkeypatch.setattr(job_scale_equiv, "run_gate", lambda _cfg, _labels: 0)

    assert job_scale_equiv.run_cpu_stages("cfg.yaml", ("gemma", "qwen", "llama")) == 0
    assert calls[:5] == [("seed_inputs", ("gemma", "qwen", "llama")), ("e5_gate", "_group"), ("core", "gemma"), ("core", "qwen"), ("core", "llama")]
    assert calls[5][0] == "group"
    assert calls[5][1][-1] == "--equiv-group"
    assert calls[6:13] == [
        ("copy", "gemma"), ("posthoc", "gemma"),
        ("copy", "qwen"), ("posthoc", "qwen"),
        ("copy", "llama"), ("posthoc", "llama"),
        ("r2_group",),
    ]
    assert calls[13:] == [("post_r2", "gemma"), ("post_r2", "qwen"), ("post_r2", "llama")]


def test_rerun_failed_selects_only_e5_ab_e8_then_compare(monkeypatch):
    calls = []
    monkeypatch.setattr(job_scale_equiv, "REPO", Path("/tmp/s3bfix6-test"))
    monkeypatch.setattr(job_scale_equiv, "load_config", lambda _path: {})
    monkeypatch.setattr(job_scale_equiv, "study_models", lambda _cfg: {
        name: {"hf_id": f"id-{name}"} for name in ("gemma", "qwen", "llama")
    })
    monkeypatch.setattr(job_scale_equiv, "_run_e5_gate", lambda _cfg: calls.append(("e5",)))
    monkeypatch.setattr(job_scale_equiv, "_run_original_label_posthoc", lambda label, _cfg, _model: calls.append(("ab", label)))
    monkeypatch.setattr(job_scale_equiv, "_run_e8_summary", lambda _cfg, label: calls.append(("e8", label)))
    monkeypatch.setattr(job_scale_equiv, "run_gate", lambda _cfg, labels: calls.append(("compare", tuple(labels))) or 0)
    monkeypatch.setattr(job_scale_equiv, "_set_stage_threads", lambda stage, values=None: calls.append(("threads", stage, values)))

    assert job_scale_equiv.run_rerun_failed("cfg.yaml", ("gemma", "qwen", "llama")) == 0
    assert [call[0] for call in calls] == [
        "threads", "e5", "threads", "ab", "threads", "ab", "threads", "ab",
        "threads", "e8", "threads", "e8", "threads", "e8", "compare",
    ]
    thread_calls = [call for call in calls if call[0] == "threads"]
    assert thread_calls[0][2]["OMP_NUM_THREADS"] == "2"
    assert all(call[2]["OMP_NUM_THREADS"] == "4" for call in thread_calls[1:4])
    assert all(call[2]["OMP_NUM_THREADS"] == "8" for call in thread_calls[4:])


def test_e8_stored_summary_reads_only_saved_rows_and_uses_family_key(tmp_path):
    results = tmp_path / "results/ps"
    results.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"format": "translation", "setting": "k1", "layer": 2,
         "competence_class": "EN", "shared_ru_source": False},
        {"format": "translation", "setting": "k1", "layer": 2,
         "competence_class": "VI", "shared_ru_source": True},
    ])), results / "family=gemma__format=translation__kind=generation-k1__layer=2__pass=ps__source=primary.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([
        {"format": "translation", "setting": "k1", "layer": 2, "concept_id": "c1", "value": 1.0},
        {"format": "translation", "setting": "k1", "layer": 2, "concept_id": "c2", "value": 3.0},
    ])), results / "family=gemma__format=translation__kind=delta-k1__layer=2__pass=ps__source=primary.parquet")
    rates, deltas = summarize({
        "seed": 20260925,
        "steering": {
            "bootstrap_key_template": "bootstrap|e8|{family}|{format}",
            "bootstrap_resamples": 2,
        },
    }, "gemma", repo=tmp_path)
    assert rates.loc[0, "en_rate"] == 0.5
    assert rates.loc[0, "shared_ru_source_count"] == 1
    assert deltas.loc[0, "mean_delta"] == 2.0
    assert deltas.loc[0, "bootstrap_key"] == "bootstrap|e8|gemma|translation"
