"""Diagnose R5 raw-versus-P-L score deltas on the first two smoke batches."""

from __future__ import annotations

from pathlib import Path
import logging
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["RAYON_NUM_THREADS"] = "4"

from vilens import env_guard

env_guard.guard(offline=True)

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from vilens import io, models
from vilens.config import load_config
from vilens.lens import LensHead, teacher_forced, teacher_forced_pair
from vilens.passes import (
    _append_sequence_columns,
    _pad_id,
    _pl_item_stable_key,
    _sequence_batches,
    _sequence_specs,
    _score_path_forms,
    build_pl_items,
    plan_pl_units,
    pl_unit_group_key,
    pl_unit_key,
)
from vilens.preflight import format_checks, preflight_ok, run_preflight
from vilens.provenance import capture_run_git
from vilens.r5_diagnostics import (
    align_diagnostic_rows,
    delta_summary,
    grouped_delta_summaries,
    layer_band,
    sequence_signature,
)
from vilens.r5_scoring import (
    _path_rows,
    _read_jsonl,
    _rows_for_result,
    _stored_pl_path,
)
from vilens.tokenize import TokenClassifier
from vilens.tuned_lens import make_translator

DIAG_DIR = REPO / "reports/r5/attempt2_reuse/diag"


def _r5_smoke_batches(
    items: list[Any], loaded: Any, root: Path, batch_size: int
) -> list[tuple[list[Any], Path]]:
    """Rebuild the exact current R5 smoke selection from its scoring loop."""
    grouped: dict[tuple[Any, ...], list[Any]] = {}
    for item in items:
        grouped.setdefault(pl_unit_group_key(item.record), []).append(item)
    selected: list[tuple[list[Any], Path]] = []
    for group in sorted(
        grouped, key=lambda key: (key[0], key[1], key[2], -1 if key[3] is None else key[3])
    ):
        unit_items = sorted(grouped[group], key=_pl_item_stable_key)
        specs = _sequence_specs(unit_items, loaded.tokenizer, None)
        for batch in _sequence_batches(specs, batch_size, keep_prompt_groups=True):
            selected.append((batch, _stored_pl_path(root, pl_unit_key("llama", unit_items[0].record))))
            if len(selected) == 2:
                return selected
    return selected


def _raw_rows_r5(
    loaded: Any,
    lens: Any,
    batch: list[Any],
    classifier: Any,
    *,
    path_p_l_forward: bool = False,
) -> list[dict[str, Any]]:
    """Render R5 raw targets with either its path forward or P-L's path forward."""
    import torch

    zeros = torch.nn.ModuleList(
        [make_translator(loaded.d_model, device="cuda") for _ in range(loaded.n_layers - 1)]
    )
    pairs = teacher_forced_pair(
        loaded, lens, zeros, [entry[4] for entry in batch], pad_id=_pad_id(loaded)
    )
    rows: list[dict[str, Any]] = []
    correct: dict[int, Any] = {}
    for entry, pair in zip(batch, pairs, strict=True):
        item_index, item, role, ref_id, _encoding = entry
        rows.extend(
            row for row in _rows_for_result(loaded, item, ref_id, role, pair, classifier)
            if row["lens"] == "raw" and row["metric"] == "lens_logprob"
        )
        if role == "correct":
            correct[item_index] = pair[0]
    vi_entries = [
        entry for entry in batch
        if entry[2] == "correct" and entry[1].target_lang == "vi" and entry[1].path_forms
    ]
    if path_p_l_forward and vi_entries:
        rows.extend(
            {
                **row,
                "lens": "raw",
            }
            for row in _score_path_forms(
                loaded,
                lens,
                [entry[1] for entry in vi_entries],
                [entry[4] for entry in vi_entries],
                classifier,
                pad_id=_pad_id(loaded),
            )
            if row["metric"] == "lens_logprob"
        )
    else:
        for entry in vi_entries:
            item_index, item, _role, _ref_id, _encoding = entry
            rows.extend(
                row for row in _path_rows(loaded, lens, zeros, item, correct[item_index], classifier)
                if row["lens"] == "raw" and row["metric"] == "lens_logprob"
            )
    return rows


def _raw_rows_pl(loaded: Any, lens: Any, batch: list[Any], classifier: Any) -> pd.DataFrame:
    """Render P-L main scores and its separate VI-only path forward."""
    columns = {column: [] for column in io.LENS_COLUMNS}
    results = teacher_forced(loaded, lens, [entry[4] for entry in batch], pad_id=_pad_id(loaded))
    for entry, result in zip(batch, results, strict=True):
        _index, item, role, ref_id, _encoding = entry
        _append_sequence_columns(columns, loaded, item, role, ref_id, result, classifier)
    frame = pd.DataFrame({key: np.concatenate(parts) if parts else np.asarray([]) for key, parts in columns.items()})
    frame = frame.loc[frame["metric"].eq("lens_logprob")].copy()

    vi_specs = [entry for entry in batch if entry[2] == "correct" and entry[1].target_lang == "vi" and entry[1].path_forms]
    if vi_specs:
        path_rows = _score_path_forms(
            loaded,
            lens,
            [entry[1] for entry in vi_specs],
            [entry[4] for entry in vi_specs],
            classifier,
            pad_id=_pad_id(loaded),
        )
        frame = pd.concat((frame, pd.DataFrame(path_rows, columns=io.LENS_COLUMNS)), ignore_index=True)
    return frame


def _load_stored(path: Path) -> pd.DataFrame:
    """Load only P-L raw-lens rows used in R0."""
    if not path.is_file():
        raise FileNotFoundError(f"Stored P-L unit missing: {path}")
    frame = pd.read_parquet(path)
    return frame.loc[frame["metric"].eq("lens_logprob"), io.LENS_COLUMNS].copy()


def _write_diagnostic(
    root: Path,
    batches: list[tuple[list[Any], Path]],
    actual_by_mode: dict[str, list[pd.DataFrame]],
    n_layers: int,
) -> dict[str, Any]:
    """Save all row deltas and return concise summaries for the Markdown report."""
    all_rows: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}
    b_frames: list[pd.DataFrame] = []
    c_frames: list[pd.DataFrame] = []
    for mode, frames in actual_by_mode.items():
        unique_paths = list(dict.fromkeys(path for _batch, path in batches))
        stored_frames = [_load_stored(path) for path in unique_paths]
        actual = pd.concat(frames, ignore_index=True)
        stored = pd.concat(stored_frames, ignore_index=True)
        aligned = align_diagnostic_rows(actual, stored, mode=mode)
        aligned["layer_band"] = aligned["layer"].astype(int).map(
            lambda layer: layer_band(layer, n_layers)
        )
        all_rows.append(aligned)
        summaries[mode] = delta_summary(aligned, group_column="layer_band")
        summaries[f"{mode}_key_mismatch_columns"] = aligned.attrs.get("mismatch_key_columns", [])
        summaries[f"{mode}_unmatched_examples"] = aligned.attrs.get("unmatched_examples", [])
        summaries[f"{mode}_by_role"] = grouped_delta_summaries(aligned, "role")
        summaries[f"{mode}_by_variant"] = grouped_delta_summaries(aligned, "target_variant")
        if mode == "B":
            b_frames.append(actual)
        elif mode == "C":
            c_frames.append(actual)

        shifted = align_diagnostic_rows(actual, stored, mode=f"{mode}_shifted_tok_idx", shifted_control=True)
        shifted["layer_band"] = shifted["layer"].astype(int).map(
            lambda layer: layer_band(layer, n_layers)
        )
        all_rows.append(shifted)
        summaries[f"{mode}_shifted_control"] = delta_summary(shifted)
        summaries[f"{mode}_shifted_by_role"] = grouped_delta_summaries(shifted, "role")
        summaries[f"{mode}_shifted_by_variant"] = grouped_delta_summaries(shifted, "target_variant")

    if b_frames and c_frames:
        paired = align_diagnostic_rows(
            pd.concat(c_frames, ignore_index=True), pd.concat(b_frames, ignore_index=True), mode="C_minus_B"
        )
        all_rows.append(paired)
        summaries["C_minus_B"] = delta_summary(paired)
        summaries["C_minus_B_by_role"] = grouped_delta_summaries(paired, "role")
        summaries["C_minus_B_by_variant"] = grouped_delta_summaries(paired, "target_variant")

    output = pd.concat(all_rows, ignore_index=True)
    path = root / "R0_diag_deltas.csv"
    output.to_csv(path, index=False)
    summaries["csv"] = str(path.relative_to(root))
    return summaries


def _report(summary: dict[str, Any], batch_signatures_equal: bool, root: Path) -> None:
    """Write a factual diagnostic report without changing the R0 gate."""
    lines = [
        "# R5 tuned lens (registered check D8; run after OPS-47 reversal, after Checkpoint H) — R0 smoke diagnosis",
        "",
        "## Code audit",
        "",
        "- Ordinary correct/distractor sequence composition is reconstructed by the same P-L item builder, stable unit ordering, joint encodings, prompt-group batcher, and configured batch size (64). Batch sequence signatures equal: " + ("PASS" if batch_signatures_equal else "FAIL") + ".",
        "- Both paths right-pad each batch to its longest joint prompt+target sequence; attention masks cover true tokens, and target positions are prompt length − 1 plus target offset. Prompt/target pairing comes from the same joint encoding.",
        "- Path rows differ: P-L runs a second forward on only correct Vietnamese readouts in each batch (`_score_path_forms`); current R5 reads path scores from residuals captured during the mixed main batch (`_path_rows`).",
        "- Current R5 stored-row comparison joins on every `LENS_COLUMNS` key except `value`, including `token_id`; a mismatch raises instead of reporting a rate. This diagnostic joins without token_id and records `token_id_match` explicitly.",
        "- R0 tolerance and scoring behavior were not changed. Full scoring was not run.",
        "",
        "Layer bands: embedding = 0; early = 1–9; middle = 10–18; final = 19–28 (Llama N=28). Exact layer maxima are also included in the CSV.",
        "",
        "## Diagnostic results",
        "",
        "Mode / breakdown | n_rows | n_matched | row match | token ID match | median | p95 | p99 | max | max by layer band",
        "---|---:|---:|---:|---:|---:|---:|---:|---:|---",
    ]
    modes = ("A", "B", "C", "D", "A_shifted_control", "B_shifted_control", "C_shifted_control", "D_shifted_control", "C_minus_B")
    for mode in modes:
        if mode not in summary:
            continue
        row = summary[mode]
        bands = row.get("max_abs_delta_by_group", {})
        band_string = ", ".join(f"{key}={value:.9g}" for key, value in bands.items())
        lines.append(
            f"{mode} | {row['n_rows']} | {row['n_matched']} | {row['row_match_rate']:.6%} | "
            f"{row['token_id_match_rate']:.6%} | "
            f"{row['median_abs_delta']:.9g} | {row['p95_abs_delta']:.9g} | "
            f"{row['p99_abs_delta']:.9g} | {row['max_abs_delta']:.9g} | {band_string}"
        )
        role_key = f"{mode}_by_role" if mode in {"A", "B", "C", "D", "C_minus_B"} else f"{mode.removesuffix('_shifted_control')}_shifted_by_role"
        variant_key = f"{mode}_by_variant" if mode in {"A", "B", "C", "D", "C_minus_B"} else f"{mode.removesuffix('_shifted_control')}_shifted_by_variant"
        for dimension, breakdown_key in (("role", role_key), ("target_variant", variant_key)):
            for group_name, values in summary.get(breakdown_key, {}).items():
                lines.append(
                    f"{mode} / {dimension}={group_name} | {values['n_rows']} | {values['n_matched']} | "
                    f"{values['row_match_rate']:.6%} | {values['token_id_match_rate']:.6%} | {values['median_abs_delta']:.9g} | "
                    f"{values['p95_abs_delta']:.9g} | {values['p99_abs_delta']:.9g} | "
                    f"{values['max_abs_delta']:.9g} | |"
                )
    mismatch_modes = [
        mode for mode in ("A", "B", "C", "D")
        if summary.get(f"{mode}_key_mismatch_columns")
    ]
    if mismatch_modes:
        lines += ["", "## Unmatched row-key diagnostics", ""]
        for mode in mismatch_modes:
            columns = summary[f"{mode}_key_mismatch_columns"]
            lines.append(f"- Mode {mode}: mismatched key columns: `{', '.join(columns)}`.")
            for example in summary.get(f"{mode}_unmatched_examples", [])[:5]:
                lines.append(
                    "  - " + json.dumps(example, ensure_ascii=False, sort_keys=True)
                )
    else:
        lines += ["", "## Unmatched row-key diagnostics", "", "No unmatched actual rows in modes A–D."]
    b = summary.get("B", {})
    c_minus_b = summary.get("C_minus_B", {})
    shifted = summary.get("B_shifted_control", {})
    a_roles = summary.get("A_by_role", {})
    d_roles = summary.get("D_by_role", {})
    correct_dist_max = max(
        (a_roles.get(role, {}).get("max_abs_delta", 0.0) for role in ("correct", "distractor")),
        default=0.0,
    )
    path_a = a_roles.get("path", {}).get("max_abs_delta", 0.0)
    path_d = d_roles.get("path", {}).get("max_abs_delta", float("inf"))
    threshold = 1e-2
    if any(summary.get(mode, {}).get("row_match_rate", 1.0) < 1.0 for mode in ("A", "B", "C", "D")):
        interpretation = "BUG: one or more diagnostic modes had unmatched actual rows. Review the reported key-column differences and examples; delta summaries cover matched rows only and include explicit row counts/rates."
    elif path_a > threshold and correct_dist_max <= threshold and path_d <= 1e-4:
        interpretation = "PATH-BATCHING CASE: current R5 correct/distractor rows are within 1e-2, current path rows are larger, and mode D's P-L-style separate-forward path rows match P-L within 1e-4. Proposed fix: score path rows with P-L's separate VI-only forward. No scoring code was changed."
    elif b and b.get("token_id_match_rate") != 1.0:
        interpretation = "BUG: P-L exact-batch rows did not match token IDs 100%; inspect row/batch alignment."
    elif b and b.get("max_abs_delta", float("inf")) <= threshold:
        interpretation = "BATCHING CASE: mode B is within 1e-2 with exact token IDs; R5 current batching/path behavior is the likely source."
    elif (
        b
        and b.get("max_abs_delta", 0.0) > threshold
        and c_minus_b.get("max_abs_delta", float("inf")) <= 1e-6
        and shifted.get("max_abs_delta", 0.0) > b.get("max_abs_delta", float("inf"))
    ):
        interpretation = "UNREPRODUCIBLE STORED P-L CASE: B remains above 1e-2, token IDs match, C−B is approximately zero, and shifted control is larger. Stop for the human's R0 decision."
    elif b and b.get("token_id_match_rate") != 1.0:
        interpretation = "BUG: token IDs mismatch in exact-batch mode; inspect row/batch alignment."
    else:
        interpretation = "INCONCLUSIVE: the measured results do not satisfy one of the pre-specified cases; no R0 change or full scoring was performed."
    lines += [
        "",
        "## Pre-specified interpretation",
        "",
        interpretation,
        "",
        "The shifted control is deliberately misaligned; its token-ID mismatch is expected and is not treated as a production-mode bug.",
        "",
        f"Detailed row-level deltas: `{summary['csv']}`.",
        "",
    ]
    (root / "R0_diag.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the offline three-mode R0 diagnostic on the first two smoke batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = REPO / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / f"{os.environ.get('SLURM_JOB_ID', 'login')}_r5_r0_diag.log"),
        ],
    )
    logger = logging.getLogger("r5.r0_diag")
    logger.info("offline env: OK")
    cfg = load_config(args.config)

    import job_pl_lens

    checks = run_preflight(
        cfg,
        repo_root=REPO,
        step="R5-R0-DIAG",
        gpu=not args.preflight_only,
        inputs=job_pl_lens._selected_inputs("primary", cfg),
        families=["llama"],
        records=None,
        output_dirs=[DIAG_DIR],
        entrypoint=Path(__file__),
    )
    print(format_checks(checks))
    if not preflight_ok(checks):
        return 1
    if args.preflight_only:
        return 0

    loaded = models.load(cfg, "llama", device="cuda")
    lens = LensHead.from_loaded(loaded, mode="fp32")
    r5 = cfg["r5"]
    records = [
        row for row in job_pl_lens._primary_records(dict(cfg))
        if str(row.get("format")) in r5["scoring"]["formats"]
    ]
    target_rows = _read_jsonl(REPO / cfg["paths"]["derived"] / "target_forms.jsonl")
    distractor_rows = _read_jsonl(REPO / cfg["paths"]["derived"] / "distractors.jsonl")
    concept_rows = _read_jsonl(REPO / cfg["paths"]["concepts_jsonl"])
    concepts = {str(row["concept_id"]): row for row in concept_rows}
    items = build_pl_items(cfg, records, concepts, target_rows, distractor_rows, "llama", "primary")
    run_git = capture_run_git(REPO, cfg)
    plans = plan_pl_units(
        loaded,
        items,
        REPO / cfg["pl"]["results_dir"],
        cfg,
        repo_root=REPO,
        entrypoint=Path(__file__),
        batch_size=int(cfg["pl"]["batch_size"]["llama"]),
        run_git=run_git,
    )
    pl_batches: list[tuple[list[Any], Path]] = []
    for plan in plans:
        specs = _sequence_specs(plan.items, loaded.tokenizer, plan.encodings)
        path = _stored_pl_path(REPO, plan.unit_key)
        for batch in _sequence_batches(specs, int(cfg["pl"]["batch_size"]["llama"]), keep_prompt_groups=True):
            pl_batches.append((batch, path))
            if len(pl_batches) == 2:
                break
        if len(pl_batches) == 2:
            break
    batch_size = int(cfg["pl"]["batch_size"]["llama"])
    r5_batches = _r5_smoke_batches(items, loaded, REPO, batch_size)
    if len(pl_batches) != 2 or len(r5_batches) != 2:
        raise RuntimeError(f"Diagnostic requires two batches; P-L={len(pl_batches)}, R5={len(r5_batches)}")
    equal = all(
        sequence_signature(pl_batch) == sequence_signature(r5_batch)
        and pl_path == r5_path
        for (pl_batch, pl_path), (r5_batch, r5_path) in zip(pl_batches, r5_batches, strict=True)
    )
    if not equal:
        logger.warning("P-L and R5 first-two batch signatures differ")
    actual: dict[str, list[pd.DataFrame]] = {"A": [], "B": [], "C": [], "D": []}
    classifier = TokenClassifier(loaded.tokenizer)
    for mode in ("A", "B", "C", "D"):
        source_batches = r5_batches if mode in {"A", "D"} else pl_batches
        for batch, _path in source_batches:
            if mode in {"A", "D"}:
                rows = _raw_rows_r5(
                    loaded,
                    lens,
                    batch,
                    classifier,
                    path_p_l_forward=(mode == "D"),
                )
                frame = pd.DataFrame(rows, columns=[*io.LENS_COLUMNS, "lens"])
                frame = frame.loc[frame["metric"].eq("lens_logprob"), io.LENS_COLUMNS].copy()
            else:
                frame = _raw_rows_pl(loaded, lens, batch, classifier)
            actual[mode].append(frame)
        logger.info("Mode %s completed on %d batches", mode, len(source_batches))

    summary = _write_diagnostic(DIAG_DIR, pl_batches, actual, loaded.n_layers)
    _report(summary, equal, DIAG_DIR)
    for mode in ("A", "B", "C", "D", "C_minus_B"):
        logger.info("Mode %s summary=%s", mode, json.dumps(summary.get(mode, {}), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
