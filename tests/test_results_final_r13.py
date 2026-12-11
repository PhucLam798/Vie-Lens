from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

import pytest

from paper.results_final import build_r13, verify_r13, verify_results

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def r13_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for rel in build_r13.SOURCES:
        source = REPO / rel
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    helper = tmp_path / "paper/results_final/verify_results.py"
    helper.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "paper/results_final/verify_results.py", helper)
    monkeypatch.setattr(verify_results, "ROOT", tmp_path)
    monkeypatch.setattr(verify_results, "OUT", tmp_path / "paper/results_final")
    monkeypatch.setattr(verify_results, "TABLES", {})
    build_r13.build_to(tmp_path)
    return tmp_path


def run_verify(root: Path) -> int:
    return verify_r13.main(root, write_audit=False)


def test_build_and_verify_write_only_under_tmp(r13_root: Path) -> None:
    final_dir = REPO / "paper/results_final"
    before = {}
    for path in sorted(p for p in final_dir.rglob("*") if p.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"REPOSITORY INPUT {path.resolve()} sha256={digest}")
        before[path.relative_to(final_dir).as_posix()] = digest

    outputs = [r13_root / "paper/results_final/key_numbers_r13.csv",
               r13_root / "paper/results_final/R13_scale_extension.md"]
    assert all(p.resolve().is_relative_to(r13_root.resolve()) for p in outputs)
    assert all(p.is_file() for p in outputs)
    assert verify_r13.main(r13_root, write_audit=True) == 0
    audit = r13_root / "paper/results_final/R13_audit.json"
    outputs.append(audit)
    assert audit.is_file()
    assert all(p.resolve().is_relative_to(r13_root.resolve()) for p in outputs)

    after = {}
    for path in sorted(p for p in final_dir.rglob("*") if p.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"REPOSITORY CHECK {path.resolve()} sha256={digest}")
        after[path.relative_to(final_dir).as_posix()] = digest
    assert after == before


def test_ledger_value_mismatch_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/key_numbers_r13.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    rows[0]["value"] = str(float(rows[0]["value"]) + 1)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    assert run_verify(r13_root) == 1


def test_exact_derived_value_mismatch_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/key_numbers_r13.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    row = next(r for r in rows if r["derived_formula"])
    row["value"] = str(float(row["value"]) + 1)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    assert run_verify(r13_root) == 1


def test_section_without_source_tag_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/R13_scale_extension.md"
    text = path.read_text()
    start, end = text.index("## Key quantities"), text.index("## §5 outcome")
    section = text[start:end].replace("[src: ", "[source removed: ")
    path.write_text(text[:start] + section + text[end:])
    assert run_verify(r13_root) == 1


def test_unmapped_display_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/R13_scale_extension.md"
    text = path.read_text()
    marker = text.index("<!--r13-")
    end = text.index("-->", marker) + 3
    path.write_text(text[:marker] + text[end:])
    assert run_verify(r13_root) == 1


def test_unresolvable_source_tag_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/R13_scale_extension.md"
    text = path.read_text().replace("reports/scale/S_eval_calibration.csv#csv:2:status", "missing.csv#csv:2:status", 1)
    path.write_text(text)
    assert run_verify(r13_root) == 1


def test_line_budget_fails(r13_root: Path) -> None:
    path = r13_root / "paper/results_final/R13_scale_extension.md"
    path.write_text(path.read_text() + "\n" * 260)
    assert run_verify(r13_root) == 1
