"""Paired raw/tuned R5 teacher-forced scoring and the R0 gate."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import io
from .cognates import id_list_sha256
from .derived import target_string
from .lens import LensHead, TFResult, teacher_forced_pair
from .passes import (
    Item,
    _long_row,
    _score_path_forms,
    _sequence_batches,
    _sequence_specs,
    build_pl_items,
    pl_unit_group_key,
    pl_unit_key,
)
from .provenance import capture_run_git
from .r5_data import R5_TITLE
from .tuned_lens import make_translator, sha256_file
from .tokenize import TokenClassifier


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file in source order."""
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_scoring_prerequisites(
    cfg: Mapping[str, Any], *, repo_root: str | Path, optimizer_name: str = "sgd"
) -> dict[str, Path]:
    """Verify saved training, T1 and packed-data gates before scoring-only restart."""
    root = Path(repo_root)
    r5 = cfg["r5"]
    c0_path = root / r5["gates"]["c0"]["report"]
    t1_path = root / r5["gates"]["t1"]["report"]
    translator_path = root / str(r5["training"]["translators_template"]).format(
        optimizer=optimizer_name
    )
    provenance_path = root / str(r5["training"]["provenance_template"]).format(
        optimizer=optimizer_name
    )

    if not all(path.is_file() for path in (c0_path, t1_path, translator_path, provenance_path)):
        missing = [str(path) for path in (c0_path, t1_path, translator_path, provenance_path) if not path.is_file()]
        raise FileNotFoundError("R5 scoring-only restart is missing prerequisites: " + ", ".join(missing))

    c0 = pd.read_csv(c0_path)
    expected_languages = {str(value) for value in r5["corpus"]["languages"]}
    if (
        set(c0["language"].astype(str)) != expected_languages
        or len(c0) != len(expected_languages)
        or not c0["gate"].astype(str).isin({"PASS", "PASS (reused)"}).all()
    ):
        raise RuntimeError("R5 scoring-only restart requires a PASS C0 record for every language")

    t1 = pd.read_csv(t1_path)
    expected_rows = len(expected_languages) * (int(r5["model"]["n_layers"]) - 1)
    layers = set(range(1, int(r5["model"]["n_layers"])))
    if (
        len(t1) != expected_rows
        or not t1["gate"].astype(str).eq("PASS").all()
        or not t1["optimizer"].astype(str).eq(optimizer_name).all()
        or set(t1["language"].astype(str)) != expected_languages
        or set(t1["layer"].astype(int)) != layers
        or t1.groupby("language")["layer"].nunique().ne(len(layers)).any()
    ):
        raise RuntimeError("R5 scoring-only restart requires every expected T1 row to PASS")

    with provenance_path.open("r", encoding="utf-8") as stream:
        provenance = json.load(stream)
    packed_manifest = root / r5["packing"]["report_manifest"]
    config_sha = hashlib.sha256((root / "configs/experiments.yaml").read_bytes()).hexdigest()
    if (
        provenance.get("attempt") != 2
        or provenance.get("optimizer") != optimizer_name
        or provenance.get("t1_status") != "PASS"
        or provenance.get("config_sha256") != config_sha
        or provenance.get("packed_manifest_sha256") != sha256_file(packed_manifest)
        or provenance.get("translators_sha256") != sha256_file(translator_path)
    ):
        raise ValueError("R5 translator hash/provenance does not match the saved training run")

    from .r5_training import _verify_packed_arrays

    _verify_packed_arrays(cfg, root)
    return {
        "c0": c0_path,
        "t1": t1_path,
        "translators": translator_path,
        "provenance": provenance_path,
        "packed_manifest": packed_manifest,
    }


def _table_row(
    loaded: Any, item: Item, lens_name: str, *, role: str, ref_id: str,
    target_lang: str, target_variant: str, tok_idx: int, token_id: int,
    is_content: bool, layer: int, metric: str, value: float,
) -> dict[str, Any]:
    """Build one P-L-compatible long row and attach the R5 lens label."""
    row = _long_row(
        loaded, item, role=role, ref_concept_id=ref_id,
        target_lang=target_lang, target_variant=target_variant,
        tok_idx=tok_idx, token_id=token_id, is_content=is_content,
        layer=layer, metric=metric, value=value,
    )
    row["lens"] = lens_name
    return row


def _rows_for_result(
    loaded: Any, item: Item, ref_id: str, role: str, pair: tuple[TFResult, TFResult],
    classifier: TokenClassifier,
) -> list[dict[str, Any]]:
    """Convert raw/tuned target scores to the R5 long format."""
    rows: list[dict[str, Any]] = []
    for lens_name, result in zip(("raw", "tuned"), pair, strict=True):
        for token_index, token_id_value in enumerate(result.target_ids):
            token_id = int(token_id_value)
            content = classifier.is_content(token_id)
            for layer in range(loaded.n_layers + 1):
                rows.append(_table_row(
                    loaded, item, lens_name, role=role, ref_id=ref_id,
                    target_lang=item.target_lang, target_variant=item.target_variant,
                    tok_idx=token_index, token_id=token_id, is_content=content,
                    layer=layer, metric="lens_logprob",
                    value=float(result.lens_logprobs[layer, token_index]),
                ))
            rows.append(_table_row(
                loaded, item, lens_name, role=role, ref_id=ref_id,
                target_lang=item.target_lang, target_variant=item.target_variant,
                tok_idx=token_index, token_id=token_id, is_content=content,
                layer=loaded.n_layers, metric="model_logprob",
                value=float(result.model_logprobs[token_index]),
            ))
    return rows


def _path_rows(
    loaded: Any,
    lens: LensHead,
    translators: Sequence[Any],
    items: Sequence[Item],
    correct_encodings: Sequence[Any],
    classifier: TokenClassifier,
    *,
    pad_id: int,
) -> list[dict[str, Any]]:
    """Use P-L's VI-only separate forward and pair raw/tuned path rows from one capture."""
    return _score_path_forms(
        loaded,
        lens,
        items,
        correct_encodings,
        classifier,
        pad_id=pad_id,
        translators=translators,
    )


def _paired_rows_identical(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Return whether raw and tuned rows have identical keys and values."""
    frame = pd.DataFrame(rows, columns=[*io.LENS_COLUMNS, "lens"])
    if frame.empty:
        return True
    keys = list(io.LENS_COLUMNS[:-1])
    raw = frame.loc[frame["lens"].eq("raw"), [*keys, "value"]]
    tuned = frame.loc[frame["lens"].eq("tuned"), [*keys, "value"]]
    if len(raw) != len(tuned):
        return False
    paired = raw.merge(tuned, on=keys, how="outer", suffixes=("_raw", "_tuned"), indicator=True, validate="one_to_one")
    return bool(
        paired["_merge"].eq("both").all()
        and np.array_equal(paired["value_raw"].to_numpy(), paired["value_tuned"].to_numpy())
    )


def _stored_pl_path(repo_root: Path, unit_key: Mapping[str, Any]) -> Path:
    """Resolve the matching stored P-L unit path."""
    stem = "__".join(f"{key}={unit_key[key]}" for key in sorted(unit_key))
    return repo_root / "results/pl" / f"{stem}.parquet"


def _compare_raw_to_pl(
    frame: pd.DataFrame, stored_path: Path, *, allow_subset: bool = False
) -> float:
    """Return max raw-vs-frozen P-L delta after exact key matching, optionally on a subset."""
    if not stored_path.is_file():
        raise FileNotFoundError(f"Stored P-L comparison unit is missing: {stored_path.name}")
    stored = pd.read_parquet(stored_path)
    keys = list(io.LENS_COLUMNS[:-1])
    raw = frame.loc[frame["lens"].eq("raw"), io.LENS_COLUMNS].copy()
    if not allow_subset and len(raw) != len(stored):
        raise ValueError(f"R5 raw/P-L row count differs: {len(raw)} vs {len(stored)}")
    merged = raw.merge(
        stored, on=keys, how="left" if allow_subset else "outer",
        suffixes=("_r5", "_pl"), indicator=True, validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("R5 raw/P-L long-format row keys differ")
    return float(np.max(np.abs(merged["value_r5"].to_numpy() - merged["value_pl"].to_numpy())))


def _write_gate(path: Path, row: Mapping[str, Any]) -> None:
    """Write the R0 result and any failure reason before the stage exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def run_score_stage(
    cfg: Mapping[str, Any], *, repo_root: str | Path, optimizer_name: str
) -> dict[str, Any]:
    """Run paired Llama P-L scoring, identity assertion and R0 raw comparison."""
    import torch
    from . import models

    root = Path(repo_root)
    r5 = cfg["r5"]
    t1_path = root / r5["gates"]["t1"]["report"]
    t1 = pd.read_csv(t1_path)
    final_t1 = t1.loc[t1["optimizer"].astype(str).eq(optimizer_name)]
    if final_t1.empty or not final_t1["gate"].astype(str).eq("PASS").all():
        raise RuntimeError(f"R5 scoring requires T1 PASS for selected optimizer {optimizer_name}")
    translator_path = root / str(r5["training"]["translators_template"]).format(optimizer=optimizer_name)
    provenance_path = root / str(r5["training"]["provenance_template"]).format(optimizer=optimizer_name)
    with provenance_path.open("r", encoding="utf-8") as stream:
        training_provenance = json.load(stream)
    packed_manifest = root / r5["packing"]["report_manifest"]
    config_sha = hashlib.sha256((root / "configs/experiments.yaml").read_bytes()).hexdigest()
    if (
        training_provenance.get("config_sha256") != config_sha
        or training_provenance.get("packed_manifest_sha256") != sha256_file(packed_manifest)
        or training_provenance.get("translators_sha256") != sha256_file(translator_path)
    ):
        raise ValueError("R5 translator provenance does not match the current config/packed data/weights")
    loaded = models.load(cfg, "llama", device="cuda")
    lens = LensHead.from_loaded(loaded, mode="fp32")
    translators = torch.nn.ModuleList(
        [make_translator(loaded.d_model, device="cuda") for _ in range(loaded.n_layers - 1)]
    )
    saved = torch.load(translator_path, map_location="cuda", weights_only=False)
    translators.load_state_dict(saved["state_dict"])

    import job_pl_lens
    from .passes import _pad_id, _pl_item_stable_key

    records = [
        row for row in job_pl_lens._primary_records(dict(cfg))
        if str(row.get("format")) in r5["scoring"]["formats"]
    ]
    target_rows = _read_jsonl(root / cfg["paths"]["derived"] / "target_forms.jsonl")
    distractor_rows = _read_jsonl(root / cfg["paths"]["derived"] / "distractors.jsonl")
    concepts_rows = _read_jsonl(root / cfg["paths"]["concepts_jsonl"])
    concepts = {str(row["concept_id"]): row for row in concepts_rows}
    items = build_pl_items(
        cfg, records, concepts, target_rows, distractor_rows, "llama", "primary"
    )
    grouped: dict[tuple[Any, ...], list[Item]] = {}
    for item in items:
        grouped.setdefault(pl_unit_group_key(item.record), []).append(item)
    run_git = capture_run_git(root, cfg)
    results_dir = root / r5["scoring"]["output_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    classifier = TokenClassifier(loaded.tokenizer)
    identity_checked = False
    path_identity_checked = False
    max_delta = 0.0
    unit_count = 0
    smoke_batches: list[tuple[list[Any], list[Item], Path]] = []
    sorted_groups = sorted(
        grouped,
        key=lambda key: (key[0], key[1], key[2], -1 if key[3] is None else key[3]),
    )
    for group in sorted_groups:
        unit_items = sorted(grouped[group], key=_pl_item_stable_key)
        specs = _sequence_specs(unit_items, loaded.tokenizer, None)
        batch_size = int(cfg["pl"]["batch_size"]["llama"])
        for batch in _sequence_batches(specs, batch_size, keep_prompt_groups=True):
            raw_unit_key = pl_unit_key("llama", unit_items[0].record)
            smoke_batches.append((batch, unit_items, _stored_pl_path(root, raw_unit_key)))
            if len(smoke_batches) == 2:
                break
        if len(smoke_batches) == 2:
            break

    smoke_identity = False
    smoke_delta = float("inf")
    try:
        if len(smoke_batches) != 2:
            raise RuntimeError(f"R5 scoring smoke requires 2 batches; found {len(smoke_batches)}")
        identity_pass = True
        for batch, unit_items, stored_path in smoke_batches:
            paired = teacher_forced_pair(
                loaded, lens, translators, [entry[4] for entry in batch], pad_id=_pad_id(loaded)
            )
            zero_translators = torch.nn.ModuleList(
                [make_translator(loaded.d_model, device="cuda") for _ in range(loaded.n_layers - 1)]
            )
            zero_pair = teacher_forced_pair(
                loaded, lens, zero_translators,
                [entry[4] for entry in batch], pad_id=_pad_id(loaded),
            )
            batch_identity = not any(
                not np.array_equal(raw.lens_logprobs, tuned.lens_logprobs)
                for raw, tuned in zero_pair
            )
            batch_rows: list[dict[str, Any]] = []
            for entry, pair in zip(batch, paired, strict=True):
                _item_index, item, role, ref_id, _encoding = entry
                batch_rows.extend(_rows_for_result(loaded, item, ref_id, role, pair, classifier))
            path_entries = [
                entry for entry in batch
                if entry[2] == "correct" and entry[1].target_lang == "vi" and entry[1].path_forms
            ]
            path_rows = _path_rows(
                loaded,
                lens,
                translators,
                [entry[1] for entry in path_entries],
                [entry[4] for entry in path_entries],
                classifier,
                pad_id=_pad_id(loaded),
            )
            zero_path_rows = _path_rows(
                loaded,
                lens,
                zero_translators,
                [entry[1] for entry in path_entries],
                [entry[4] for entry in path_entries],
                classifier,
                pad_id=_pad_id(loaded),
            )
            batch_identity = batch_identity and _paired_rows_identical(zero_path_rows)
            identity_pass = identity_pass and batch_identity
            batch_rows.extend(path_rows)
            smoke_frame = pd.DataFrame(batch_rows, columns=[*io.LENS_COLUMNS, "lens"])
            smoke_delta = max(
                smoke_delta if np.isfinite(smoke_delta) else 0.0,
                _compare_raw_to_pl(smoke_frame, stored_path, allow_subset=True),
            )
        smoke_identity = identity_pass
        smoke_r0_pass = smoke_delta <= float(r5["gates"]["r0"]["ops19_max_abs_delta"])
        logger = logging.getLogger("r5.scoring")
        logger.info(
            "R5 scoring smoke batches=2 identity=%s max_abs_raw_delta=%.9g R0=%s",
            "PASS" if smoke_identity else "FAIL", smoke_delta,
            "PASS" if smoke_r0_pass else "FAIL",
        )
        if not smoke_identity or not smoke_r0_pass:
            reason = (
                "R5 scoring smoke failed: "
                f"identity={'PASS' if smoke_identity else 'FAIL'}, "
                f"max_abs_raw_delta={smoke_delta:.9g}, "
                f"R0_tolerance={r5['gates']['r0']['ops19_max_abs_delta']}"
            )
            _write_gate(root / r5["gates"]["r0"]["report"], {
                "table_title": R5_TITLE,
                "optimizer": optimizer_name,
                "max_abs_raw_delta": smoke_delta,
                "smoke_batches": 2,
                "smoke_identity": "PASS" if smoke_identity else "FAIL",
                "exact_tolerance": r5["gates"]["r0"]["exact_max_abs_delta"],
                "ops19_tolerance": r5["gates"]["r0"]["ops19_max_abs_delta"],
                "identity_zero_translators": "PASS" if smoke_identity else "FAIL",
                "units": 0,
                "gate": "FAIL",
                "reason": reason,
            })
            raise RuntimeError(reason)
        _write_gate(root / r5["gates"]["r0"]["report"], {
            "table_title": R5_TITLE,
            "optimizer": optimizer_name,
            "max_abs_raw_delta": smoke_delta,
            "smoke_batches": 2,
            "smoke_identity": "PASS",
            "exact_tolerance": r5["gates"]["r0"]["exact_max_abs_delta"],
            "ops19_tolerance": r5["gates"]["r0"]["ops19_max_abs_delta"],
            "identity_zero_translators": "PASS",
            "units": 0,
            "gate": "IN_PROGRESS",
            "reason": "two-batch smoke passed; full scoring continues",
        })
    except Exception as exc:
        logging.getLogger("r5.scoring").exception(
            "R5 scoring smoke crashed batches=%d identity=%s max_abs_raw_delta=%s",
            len(smoke_batches), "PASS" if smoke_identity else "FAIL", smoke_delta,
        )
        gate_path = root / r5["gates"]["r0"]["report"]
        _write_gate(gate_path, {
            "table_title": R5_TITLE,
            "optimizer": optimizer_name,
            "max_abs_raw_delta": smoke_delta,
            "smoke_batches": len(smoke_batches),
            "smoke_identity": "PASS" if smoke_identity else "FAIL",
            "exact_tolerance": r5["gates"]["r0"]["exact_max_abs_delta"],
            "ops19_tolerance": r5["gates"]["r0"]["ops19_max_abs_delta"],
            "identity_zero_translators": "PASS" if smoke_identity else "FAIL",
            "units": 0,
            "gate": "FAIL",
            "reason": f"{type(exc).__name__}: {exc}",
        })
        raise

    for group in sorted(grouped, key=lambda key: (key[0], key[1], key[2], -1 if key[3] is None else key[3])):
        unit_items = sorted(grouped[group], key=_pl_item_stable_key)
        specs = _sequence_specs(unit_items, loaded.tokenizer, None)
        batch_size = int(cfg["pl"]["batch_size"]["llama"])
        batches = _sequence_batches(specs, batch_size, keep_prompt_groups=True)
        rows: list[dict[str, Any]] = []
        for batch in batches:
            paired = teacher_forced_pair(
                loaded, lens, translators, [entry[4] for entry in batch], pad_id=_pad_id(loaded)
            )
            for entry, pair in zip(batch, paired, strict=True):
                _item_index, item, role, ref_id, _encoding = entry
                rows.extend(_rows_for_result(loaded, item, ref_id, role, pair, classifier))
            path_entries = [
                entry for entry in batch
                if entry[2] == "correct" and entry[1].target_lang == "vi" and entry[1].path_forms
            ]
            path_rows = _path_rows(
                loaded,
                lens,
                translators,
                [entry[1] for entry in path_entries],
                [entry[4] for entry in path_entries],
                classifier,
                pad_id=_pad_id(loaded),
            )
            rows.extend(path_rows)
            if not identity_checked:
                zero_translators = torch.nn.ModuleList(
                    [make_translator(loaded.d_model, device="cuda") for _ in range(loaded.n_layers - 1)]
                )
                zero_pair = teacher_forced_pair(
                    loaded, lens, zero_translators,
                    [entry[4] for entry in batch], pad_id=_pad_id(loaded),
                )
                if any(not np.array_equal(raw.lens_logprobs, tuned.lens_logprobs) for raw, tuned in zero_pair):
                    raise AssertionError("R5 identity check failed: zero translators differ from raw")
                identity_checked = True
            if not path_identity_checked and path_entries:
                zero_translators = torch.nn.ModuleList(
                    [make_translator(loaded.d_model, device="cuda") for _ in range(loaded.n_layers - 1)]
                )
                zero_path_rows = _path_rows(
                    loaded,
                    lens,
                    zero_translators,
                    [entry[1] for entry in path_entries],
                    [entry[4] for entry in path_entries],
                    classifier,
                    pad_id=_pad_id(loaded),
                )
                if not _paired_rows_identical(zero_path_rows):
                    raise AssertionError("R5 path identity check failed: zero translators differ from raw")
                path_identity_checked = True

        frame = pd.DataFrame(rows, columns=[*io.LENS_COLUMNS, "lens"])
        io.validate_long(frame, [*io.LENS_COLUMNS, "lens"])
        raw_unit_key = pl_unit_key("llama", unit_items[0].record)
        stored_path = _stored_pl_path(root, raw_unit_key)
        delta = _compare_raw_to_pl(frame, stored_path)
        max_delta = max(max_delta, delta)
        provenance_key = {**raw_unit_key, "pass": "r5"}
        from .passes import _unit_provenance

        provenance = _unit_provenance(
            loaded, cfg, root, root / "job_r5_score.py", provenance_key,
            batch_size, len(frame), run_git,
        )
        provenance["title"] = R5_TITLE
        filename = "__".join(f"{key}={provenance_key[key]}" for key in sorted(provenance_key)) + ".parquet"
        path, sidecar = io.write_unit(
            frame, results_dir, provenance,
            columns=[*io.LENS_COLUMNS, "lens"],
            sort_by=["format", "condition", "fewshot_set", "concept_id", "target_lang", "target_variant", "role", "ref_concept_id", "tok_idx", "layer", "metric", "lens"],
            compression=str(cfg["runtime"]["parquet_compression"]),
            filename=filename,
        )
        unit_count += 1
    if not identity_checked or not path_identity_checked:
        raise RuntimeError("R5 identity check did not run for both regular and path rows")

    exact_limit = float(r5["gates"]["r0"]["exact_max_abs_delta"])
    loose_limit = float(r5["gates"]["r0"]["ops19_max_abs_delta"])
    status = "PASS" if max_delta <= exact_limit else "PASS_OPS19_TOLERANCE" if max_delta <= loose_limit else "FAIL"
    gate = {
        "table_title": R5_TITLE,
        "optimizer": optimizer_name,
        "max_abs_raw_delta": max_delta,
        "smoke_batches": 2,
        "smoke_max_abs_raw_delta": smoke_delta,
        "smoke_identity": "PASS",
        "exact_tolerance": exact_limit,
        "ops19_tolerance": loose_limit,
        "identity_zero_translators": "PASS",
        "units": unit_count,
        "gate": status,
        "reason": "" if status != "FAIL" else "raw-vs-P-L max absolute delta exceeds 1e-2",
    }
    _write_gate(root / r5["gates"]["r0"]["report"], gate)
    return {"passed": status != "FAIL", "gate": gate}

