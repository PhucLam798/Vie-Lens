"""S6e input, selector, and generation-time exception regression tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import job_scale_equiv as equiv


FAMILIES = ("gemma", "qwen", "llama")


def test_scratch_selector_is_mandatory_and_rejects_existing_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(equiv, "REPO", tmp_path)
    monkeypatch.delenv("VIELENS_EQUIV_NAME", raising=False)
    with pytest.raises(ValueError, match="mandatory"):
        equiv._equiv_name()

    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r3")
    with pytest.raises(ValueError, match="existing equivalence tree"):
        equiv._equiv_name()

    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    assert equiv._equiv_name() == "_equiv_ops67_r4"


def test_only_generation_time_c_trial_gate_gets_n_a_for_three_originals():
    for family in FAMILIES:
        assert equiv._generation_time_verdict("posthoc/C_trial_gate.csv", family) == (
            "NOT_APPLICABLE_GENERATION_TIME"
        )
    with pytest.raises(ValueError, match="not eligible"):
        equiv._generation_time_verdict("posthoc/C_rates.csv", "gemma")
    with pytest.raises(ValueError, match="not eligible"):
        equiv._generation_time_verdict("posthoc/C_trial_gate.csv", "gemma12b")


def test_required_tables_accept_configured_original_family_order(tmp_path, monkeypatch):
    monkeypatch.setattr(equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    gate = tmp_path / "reports/posthoc/C_trial_gate.csv"
    gate.parent.mkdir(parents=True)
    gate.write_text("family,gate\ngemma,True\n", encoding="utf-8")
    rows = equiv._required_table_rows(("llama", "qwen", "gemma"))
    gate_rows = [row for row in rows if row["table"] == "posthoc/C_trial_gate.csv"]
    assert {row["label"] for row in gate_rows} == set(FAMILIES)
    assert {row["expected_verdict"] for row in gate_rows} == {"NOT_APPLICABLE_GENERATION_TIME"}


def test_c_trial_gate_seed_must_still_match_original(tmp_path):
    original = tmp_path / "reports/posthoc/C_trial_gate.csv"
    copy = tmp_path / "reports/scale/_equiv_ops67_r4/gemma/posthoc/C_trial_gate.csv"
    original.parent.mkdir(parents=True)
    copy.parent.mkdir(parents=True)
    original.write_bytes(b"family,gate\ngemma,True\n")
    copy.write_bytes(original.read_bytes())
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    entry = {
        "path": "results/scale/_equiv_ops67_r4/gemma/posthoc/C_trial_gate.csv",
        "source_path": "reports/posthoc/C_trial_gate.csv",
        "source_sha256": digest,
        "sha256": digest,
    }
    assert equiv._verify_nonregenerated_seed(original, copy, entry)
    copy.write_bytes(b"family,gate\ngemma,False\n")
    with pytest.raises(ValueError, match="seeded C_trial_gate changed"):
        equiv._verify_nonregenerated_seed(original, copy, entry)


def test_missing_required_comparison_is_not_compared():
    required = [
        {"table": "E8_rates.csv", "label": "gemma"},
        {"table": "posthoc/C_trial_gate.csv", "label": "gemma"},
    ]
    result = equiv._attach_comparison_results(required, [
        {"file": "E8_rates.csv", "label": "gemma", "status": "PASS"},
    ])
    assert [row["status"] for row in result] == ["PASS", "NOT COMPARED"]


def test_input_check_reports_only_absent_llama_pd_translation_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    expected = (
        "results/scale/_equiv_ops67_r4/llama/pd/"
        "family=llama__format=translation__pass=pd__source=matched.parquet"
    )
    specs = [
        ("C resummarize", family, f"fixture/{family}.present")
        for family in FAMILIES
    ] + [("C resummarize", "llama", expected),
         ("C resummarize", "llama", expected.removesuffix(".parquet") + ".resid.npy")]
    for _stage, _family, path in specs:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"present")
    (tmp_path / expected).unlink()
    missing = equiv._check_input_specs(specs)
    assert missing == [expected]


def test_a1_and_a2_inputs_are_covered_by_seed_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    equiv._reset_seed_state()
    labels = FAMILIES
    pd_formats = ("translation",)
    for family in labels:
        for fmt in pd_formats:
            name = f"family={family}__format={fmt}__pass=pd__source=matched.parquet"
            source = tmp_path / "results/pd" / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"parquet:{family}:{fmt}".encode())
            source.with_suffix(".resid.npy").write_bytes(f"resid:{family}:{fmt}".encode())
        for fmt in equiv.PRIMARY_M1_INPUT_FORMATS:
            name = f"family={family}__format={fmt}__pass=m1__source=primary.parquet"
            source = tmp_path / "results/analysis/m1/primary" / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"m1:{family}:{fmt}".encode())
        for arm in equiv.POSTHOC_C_SAVED_ARMS:
            source = tmp_path / "results/posthoc_c" / f"family={family}__arm={arm}.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"arm:{family}:{arm}\n".encode())
    for name in ("C_rates.csv", "C_delta.csv", "C_contrasts.csv", "C_norms.csv"):
        source = tmp_path / "reports/posthoc" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("family,value\n" + "".join(f"{family},1\n" for family in labels), encoding="utf-8")
    copied = equiv._seed_all_equiv_inputs(labels, {family: f"{family}-model" for family in labels})
    assert len(copied) == 48
    manifest = json.loads(
        (tmp_path / "reports/scale/_equiv_ops67_r4/seed_manifest.json").read_text()
    )
    by_path = {entry["path"]: entry for entry in manifest["seeded_files"]}
    for target in copied:
        entry = by_path[target.relative_to(tmp_path).as_posix()]
        source = tmp_path / entry["source_path"]
        assert entry["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert entry["destination_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        assert target.is_file()


def test_pd_seed_fails_loudly_when_a_required_source_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(equiv, "REPO", tmp_path)
    monkeypatch.setenv("VIELENS_EQUIV_NAME", "_equiv_ops67_r4")
    for family in FAMILIES:
        for fmt in ("repetition", "translation"):
            if (family, fmt) == ("llama", "translation"):
                continue
            path = tmp_path / "results/pd" / f"family={family}__format={fmt}__pass=pd__source=matched.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"p")
            path.with_suffix(".resid.npy").write_bytes(b"r")
    with pytest.raises(FileNotFoundError, match="llama__format=translation"):
        equiv._seed_pd_inputs(FAMILIES)


def test_seeded_regenerated_table_requires_mtime_after_seed(tmp_path):
    target = tmp_path / "reports/scale/_equiv_ops67_r4/gemma/posthoc/C_rates.csv"
    target.parent.mkdir(parents=True)
    target.write_text("family,value\ngemma,1\n", encoding="utf-8")
    entry = {"mtime_ns": target.stat().st_mtime_ns}
    assert equiv._nonvacuity_status("PASS", target, entry) == "NOT_REGENERATED"
    stat = target.stat()
    target.write_text("family,value\ngemma,2\n", encoding="utf-8")
    if target.stat().st_mtime_ns <= stat.st_mtime_ns:
        import os
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert equiv._nonvacuity_status("PASS", target, entry) == "PASS"

