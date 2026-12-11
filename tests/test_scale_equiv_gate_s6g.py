"""End-to-end OPS-67 gate tests on tiny local fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import job_scale_equiv


def _csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _gate_fixture(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    repo = tmp_path
    config_dir = repo / "configs"
    config_dir.mkdir()
    shutil.copyfile(Path(__file__).parents[1] / "configs/experiments.yaml", config_dir / "experiments.yaml")
    monkeypatch.setattr(job_scale_equiv, "REPO", repo)
    monkeypatch.setattr(job_scale_equiv, "_GATE_MODE_ACTIVE", True)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    required_root = repo / "reports/scale/_equiv_ops67_r4"
    required_root.mkdir(parents=True)
    rows: list[dict[str, str]] = []

    def add(table: str, label: str, original: str, reproduced: str, kind: str, expected: str = "PASS|PASS_TOL") -> None:
        rows.append({
            "table": table, "label": label, "original_path": original,
            "expected_path": reproduced, "format": kind,
            "expected_verdict": expected, "reason": "fixture",
        })

    _csv(repo / "reports/fixture.csv", ["family", "value"], [{"family": "gemma", "value": "2"}])
    _csv(repo / "reports/scale/_equiv_ops67_r4/_group/fixture.csv", ["family", "value"], [{"family": "gemma", "value": "2"}])
    add("fixture.csv", "_group", "reports/fixture.csv", "reports/scale/_equiv_ops67_r4/_group/fixture.csv", "csv")

    _csv(repo / "reports/scale/_equiv/_group/E2-E5_rules.csv", ["model", "value"], [{"model": "gemma", "value": "2"}])
    _csv(repo / "reports/scale/_equiv_ops67_r4/_group/E2-E5_rules.csv", ["model", "value"], [{"model": "gemma", "value": "2"}])
    _csv(repo / "reports/scale/_equiv_ops67_r4/chain_tables.csv", ["table", "label", "original_path", "expected_path", "format", "expected_verdict", "reason"], [{
        "table": "legacy_chain/E2-E5_rules.csv", "label": "_group",
        "original_path": "reports/scale/_equiv/_group/E2-E5_rules.csv",
        "expected_path": "reports/scale/_equiv_ops67_r4/_group/E2-E5_rules.csv",
        "format": "csv", "expected_verdict": "PASS|PASS_TOL", "reason": "fixture chain",
    }])

    _csv(repo / "reports/posthoc/A_summary.csv", ["family", "format", "estimate"], [{"family": "gemma", "format": "repetition", "estimate": "0.5"}])
    _csv(repo / "reports/scale/_equiv_ops67_r4/gemma/posthoc/A_summary.csv", ["family", "format", "estimate"], [{"family": "gemma", "format": "repetition", "estimate": "0.5000005"}])
    add("posthoc/A_summary.csv", "gemma", "reports/posthoc/A_summary.csv", "reports/scale/_equiv_ops67_r4/gemma/posthoc/A_summary.csv", "csv")

    _csv(repo / "reports/posthoc/B_rules.csv", ["family", "gate_pass"], [{"family": "qwen", "gate_pass": "True"}])
    _csv(repo / "reports/scale/_equiv_ops67_r4/qwen/posthoc/B_rules.csv", ["family", "gate_pass"], [{"family": "qwen", "gate_pass": "False"}])
    add("posthoc/B_rules.csv", "qwen", "reports/posthoc/B_rules.csv", "reports/scale/_equiv_ops67_r4/qwen/posthoc/B_rules.csv", "csv")

    json_original = repo / "reports/fixture.json"
    json_reproduced = repo / "reports/scale/_equiv_ops67_r4/_group/fixture.json"
    json_original.parent.mkdir(parents=True, exist_ok=True)
    json_reproduced.parent.mkdir(parents=True, exist_ok=True)
    json_original.write_text('{"value": 3}\n', encoding="utf-8")
    json_reproduced.write_text('{"value": 3}\n', encoding="utf-8")
    add("fixture.json", "_group", "reports/fixture.json", "reports/scale/_equiv_ops67_r4/_group/fixture.json", "json")

    parquet_original = repo / "reports/fixture.parquet"
    parquet_reproduced = repo / "results/scale/_equiv_ops67_r4/_group/fixture.parquet"
    parquet_original.parent.mkdir(parents=True, exist_ok=True)
    parquet_reproduced.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"unit": ["a", "b"], "value": [1.0, 2.0]})
    pq.write_table(pa.Table.from_pandas(frame), parquet_original)
    pq.write_table(pa.Table.from_pandas(frame), parquet_reproduced)
    add("fixture.parquet", "_group", "reports/fixture.parquet", "results/scale/_equiv_ops67_r4/_group/fixture.parquet", "parquet")

    seeded_original = repo / "reports/posthoc/C_rates.csv"
    seeded_target = repo / "reports/scale/_equiv_ops67_r4/llama/posthoc/C_rates.csv"
    _csv(seeded_original, ["family", "rate"], [{"family": "llama", "rate": "0.4"}])
    seeded_target.parent.mkdir(parents=True)
    shutil.copyfile(seeded_original, seeded_target)
    seed_stat = seeded_target.stat()
    seed_manifest = {
        "seeded_files": [{
            "path": seeded_target.relative_to(repo).as_posix(),
            "sha256": hashlib.sha256(seeded_target.read_bytes()).hexdigest(),
            "size": seed_stat.st_size,
            "mtime_ns": seed_stat.st_mtime_ns,
        }]
    }
    (required_root / "seed_manifest.json").write_text(json.dumps(seed_manifest), encoding="utf-8")
    add("posthoc/C_rates.csv", "llama", "reports/posthoc/C_rates.csv", "reports/scale/_equiv_ops67_r4/llama/posthoc/C_rates.csv", "csv")

    trial_original = repo / "reports/posthoc/C_trial_gate.csv"
    _csv(trial_original, ["family", "gate"], [{"family": label, "gate": "pass"} for label in ("gemma", "qwen", "llama")])
    for label in ("gemma", "qwen", "llama"):
        add("posthoc/C_trial_gate.csv", label, "reports/posthoc/C_trial_gate.csv", f"reports/scale/_equiv_ops67_r4/{label}/posthoc/C_trial_gate.csv", "csv", "NOT_APPLICABLE_GENERATION_TIME")

    with (required_root / "required_tables.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("table", "label", "original_path", "expected_path", "format", "expected_verdict", "reason"))
        writer.writeheader()
        writer.writerows(rows)
    def fixture_chain(_scratch_name=None):
        with (required_root / "chain_tables.csv").open("r", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    monkeypatch.setattr(job_scale_equiv, "derive_chain_table_rows", fixture_chain)
    return repo / "configs/experiments.yaml", repo / "reports/scale/_equiv_ops67/equivalence.csv"


def test_real_run_gate_exercises_formats_verdicts_and_amendment(tmp_path, monkeypatch):
    config, output = _gate_fixture(tmp_path, monkeypatch)
    result = job_scale_equiv.run_gate(str(config.relative_to(tmp_path)), ("gemma", "qwen", "llama"))

    assert result == 1  # The intentionally altered B flag fails closed.
    statuses = {
        (row["table"], row["label"]): row["status"]
        for row in csv.DictReader(output.open(encoding="utf-8", newline=""))
    }
    assert statuses[("fixture.csv", "_group")] == "PASS"
    assert statuses[("legacy_chain/E2-E5_rules.csv", "_group")] == "PASS"
    assert statuses[("posthoc/A_summary.csv", "gemma")] == "PASS_TOL"
    assert statuses[("posthoc/B_rules.csv", "qwen")] == "FAIL"
    assert statuses[("fixture.json", "_group")] == "PASS"
    assert statuses[("fixture.parquet", "_group")] == "PASS"
    assert statuses[("posthoc/C_rates.csv", "llama")] == "NOT_REGENERATED"
    assert all(statuses[("posthoc/C_trial_gate.csv", label)] == "NOT_APPLICABLE_GENERATION_TIME" for label in ("gemma", "qwen", "llama"))
    with pytest.raises(ValueError, match="not eligible"):
        job_scale_equiv._generation_time_verdict("posthoc/other.csv", "gemma")


def test_missing_comparator_result_is_not_compared():
    attached = job_scale_equiv._attach_comparison_results(
        [{"table": "missing.csv", "label": "gemma", "expected_verdict": "PASS|PASS_TOL"}],
        [],
    )
    assert attached[0]["status"] == "NOT COMPARED"


def test_committed_chain_inventory_has_every_requested_legacy_input():
    path = Path(__file__).parents[1] / "reports/scale/_equiv_ops67_r4/chain_tables.csv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    assert sum(row["label"] == "_group" for row in rows) == 2
    for label in ("gemma", "qwen", "llama"):
        selected = [row for row in rows if row["label"] == label]
        assert len(selected) == 10
        assert {Path(row["original_path"]).name for row in selected} == {
            "scores.parquet", "deltas.parquet", "rise.parquet", "rule_quantities.parquet",
            "landmarks.parquet", "holm_w_raw.parquet", "la.parquet", "la_summary.parquet",
            "competence.parquet", "c1.parquet",
        }


def test_chain_rows_are_derived_from_the_installed_resolvers_for_r4_and_ops69():
    root = Path(__file__).parents[1]
    path = root / "reports/scale/_equiv_ops67_r4/chain_tables.csv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        expected_r4 = list(csv.DictReader(stream))
    key = lambda row: (row["table"], row["original_path"], row["expected_path"])
    derived_r4 = job_scale_equiv.derive_chain_table_rows("_equiv_ops67_r4")
    derived_ops69 = job_scale_equiv.derive_chain_table_rows("_equiv_ops69")
    assert {key(row) for row in derived_r4} == {key(row) for row in expected_r4}
    assert len(derived_r4) == len(derived_ops69) == 32
    assert {
        key(row) for row in derived_ops69
    } == {
        (row["table"], row["original_path"], row["expected_path"].replace("_equiv_ops67_r4", "_equiv_ops69"))
        for row in expected_r4
    }


def test_run_gate_emits_incomplete_inventory_for_zero_chain_rows_or_missing_required_row(
    tmp_path, monkeypatch,
):
    config, output = _gate_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(job_scale_equiv, "derive_chain_table_rows", lambda _scratch_name=None: [])
    assert job_scale_equiv.run_gate(str(config.relative_to(tmp_path)), ("gemma", "qwen", "llama")) == 1
    rows = list(csv.DictReader(output.open(encoding="utf-8", newline="")))
    assert any(row["status"] == "INCOMPLETE_INVENTORY" for row in rows)

    required_path = tmp_path / "reports/scale/_equiv_ops67_r4/required_tables.csv"
    with required_path.open("r", encoding="utf-8", newline="") as stream:
        required_rows = list(csv.DictReader(stream))
    with required_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=required_rows[0].keys())
        writer.writeheader()
        writer.writerows(required_rows[:-1])
    monkeypatch.setattr(job_scale_equiv, "derive_chain_table_rows", lambda _scratch_name=None: [
        {"table": "one-chain", "label": "_group", "original_path": "a", "expected_path": "b",
         "format": "csv", "expected_verdict": "PASS|PASS_TOL", "reason": "fixture"}
    ])
    assert job_scale_equiv.run_gate(str(config.relative_to(tmp_path)), ("gemma", "qwen", "llama")) == 1
    rows = list(csv.DictReader(output.open(encoding="utf-8", newline="")))
    assert any(row["status"] == "INCOMPLETE_INVENTORY" for row in rows)


def test_gate_lock_detects_changed_file_and_gate_dispatch_skips_stages(tmp_path, monkeypatch):
    config, _output = _gate_fixture(tmp_path, monkeypatch)
    locked_files = []
    lock_rows = []
    for index in range(184):
        locked = tmp_path / "results/scale/_equiv_ops67_r4/locked" / f"{index:03d}.bin"
        locked.parent.mkdir(parents=True, exist_ok=True)
        locked.write_bytes(f"file-{index}".encode())
        locked_files.append(locked)
        lock_rows.append({
            "path": locked.relative_to(tmp_path).as_posix(),
            "sha256": hashlib.sha256(locked.read_bytes()).hexdigest(),
        })
    lock_path = tmp_path / "reports/scale/_equiv_ops67_r4/post8677_hashes.json"
    lock_path.write_text(json.dumps({"file_count": 184, "files": lock_rows}), encoding="utf-8")
    extra = tmp_path / "reports/scale/_equiv_ops67_r4/unlocked.bin"
    extra.write_bytes(b"unlocked")
    assert len(job_scale_equiv.verify_hash_lock(lock_path)) == 184
    locked_files[0].write_bytes(b"changed")
    try:
        job_scale_equiv.verify_hash_lock(lock_path)
    except RuntimeError as exc:
        assert "HASH_MISMATCH" in str(exc)
    else:
        raise AssertionError("changed locked input was accepted")
    locked_files[0].write_bytes(b"file-0")

    calls: list[str] = []
    for name in ("run_cpu_stages", "run_rerun_failed", "_run_e5_gate", "_run_r2_group"):
        monkeypatch.setattr(job_scale_equiv, name, lambda *args, _name=name, **kwargs: calls.append(_name))
    monkeypatch.setattr(job_scale_equiv, "run_gate", lambda *args, **kwargs: calls.append("run_gate") or 0)
    assert job_scale_equiv.run_gate_only(
        str(config.relative_to(tmp_path)), ("gemma", "qwen", "llama"), lock_path=lock_path
    ) == 0
    assert calls == ["run_gate"]

    def mutate_during_comparison(*_args, **_kwargs):
        locked_files[0].write_bytes(b"changed during comparator")
        return 0

    monkeypatch.setattr(job_scale_equiv, "run_gate", mutate_during_comparison)
    with pytest.raises(RuntimeError, match="HASH_MISMATCH"):
        job_scale_equiv.run_gate_only(
            str(config.relative_to(tmp_path)), ("gemma", "qwen", "llama"), lock_path=lock_path
        )
