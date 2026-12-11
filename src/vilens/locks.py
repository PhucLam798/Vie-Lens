"""Fail-closed guards for preregistered test items and adjudication."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Iterable


class IntegrityLockError(RuntimeError):
    """Raised when an integrity lock does not permit the requested operation."""


def _scale_tag_commit(cfg: dict[str, Any], repo_root: str | Path | None = None) -> str | None:
    """Return the registered scale tag commit only when its file hash and ancestry match."""
    root = Path(repo_root or cfg.get("paths", {}).get("repo_root", "."))
    scale = cfg.get("scale", {})
    tag = scale.get("registration_tag")
    relative = scale.get("registration_file")
    expected = scale.get("registration_sha256")
    if not all(isinstance(value, str) and value for value in (tag, relative, expected)):
        return None
    try:
        tag_commit = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout.strip()
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", tag_commit, "HEAD"], cwd=root, check=False
        )
        if ancestor.returncode != 0:
            return None
        registration = subprocess.run(
            ["git", "show", f"{tag}:{relative}"], cwd=root, check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    if hashlib.sha256(registration).hexdigest() != expected:
        return None
    return tag_commit


def scale_weights_allowed(cfg: dict[str, Any], repo_root: str | Path | None = None) -> bool:
    """Return whether the exact v1.5 registration tag is present, ancestral, and hash-valid."""
    return _scale_tag_commit(cfg, repo_root) is not None


def scale_registration_tag_commit(
    cfg: dict[str, Any], repo_root: str | Path | None = None
) -> str | None:
    """Return the validated registration tag's commit for scale provenance."""
    return _scale_tag_commit(cfg, repo_root)


def scale_e8_allowed(cfg: dict[str, Any], label: str, repo_root: str | Path | None = None) -> bool:
    """Require the scale Checkpoint-H and S evaluation tables to be committed and clean."""
    root = Path(repo_root or cfg.get("paths", {}).get("repo_root", "."))
    if label not in cfg.get("scale", {}).get("models", {}):
        return False
    reports_root = str(cfg["scale"].get("reports_root", "reports/scale")).rstrip("/")
    for filename in ("checkpoint_h_rules.csv", "S_eval.csv"):
        relative = f"{reports_root}/{label}/{filename}"
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative], cwd=root,
            check=False, capture_output=True,
        )
        committed = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{relative}"], cwd=root, check=False,
            capture_output=True,
        )
        clean = subprocess.run(
            ["git", "status", "--porcelain", "--", relative], cwd=root,
            check=False, capture_output=True, text=True,
        )
        if tracked.returncode != 0 or committed.returncode != 0 or clean.returncode != 0 or clean.stdout:
            return False
        if not (root / relative).is_file():
            return False
    return True


def ensure_model_access_allowed(cfg: dict[str, Any], records: Iterable[dict[str, Any]]) -> None:
    """Reject locked test prompts and D12-overlap directions before preregistration unlock."""
    record_list = list(records)
    prereg = cfg.get("prereg", {})
    analysis_tag = prereg.get("analysis_tag")
    unlocked = prereg.get("test_items_unlocked")
    lock_open = isinstance(analysis_tag, str) and bool(analysis_tag.strip()) and unlocked is True
    if lock_open:
        return
    if any(record.get("split") == "test" for record in record_list):
        raise IntegrityLockError(
            "Test-item model access requires a non-empty prereg.analysis_tag "
            "and prereg.test_items_unlocked is true"
        )
    excluded = {
        (item["concept_id"], item["format"], item["lang"])
        for item in cfg.get("data", {}).get("pretag_excluded_directions", [])
        if isinstance(item, dict)
        and all(isinstance(item.get(key), str) for key in ("concept_id", "format", "lang"))
    }
    blocked = [
        record
        for record in record_list
        if record.get("split") in {"fit", "validate"}
        and (record.get("concept_id"), record.get("format"), record.get("lang")) in excluded
    ]
    if blocked:
        identities = [
            (record.get("concept_id"), record.get("format"), record.get("lang")) for record in blocked
        ]
        raise IntegrityLockError(
            "Pre-tag D12 lock forbids model access to excluded directions records: "
            + ", ".join(map(str, identities))
        )


def pretag_filter(
    cfg: dict[str, Any], records: Iterable[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split D12-overlap directions only while the preregistration lock is closed."""
    prereg = cfg.get("prereg", {})
    analysis_tag = prereg.get("analysis_tag")
    lock_open = isinstance(analysis_tag, str) and bool(analysis_tag.strip()) and prereg.get(
        "test_items_unlocked"
    ) is True
    if lock_open:
        return list(records), []
    excluded_ids = {
        (item["concept_id"], item["format"], item["lang"])
        for item in cfg.get("data", {}).get("pretag_excluded_directions", [])
        if isinstance(item, dict)
        and all(isinstance(item.get(key), str) for key in ("concept_id", "format", "lang"))
    }
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for record in records:
        identity = (record.get("concept_id"), record.get("format"), record.get("lang"))
        if record.get("split") in {"fit", "validate"} and identity in excluded_ids:
            excluded.append(record)
        else:
            kept.append(record)
    return kept, excluded


def ensure_adjudication_committed(repo_root: str | Path) -> None:
    """Require reports/adjudication.md to be tracked and clean relative to HEAD."""
    root = Path(repo_root)
    relative = "reports/adjudication.md"
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if tracked.returncode != 0:
        raise IntegrityLockError(f"{relative} must be tracked in git")
    clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", relative],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if clean.returncode != 0:
        raise IntegrityLockError(f"{relative} has uncommitted changes")
