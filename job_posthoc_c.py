"""GPU job for the exploratory other-language steering control."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

from vilens import env_guard

env_guard.guard(offline=True)
# Import E8's frozen record/classification helpers before this entrypoint loads Torch;
# job_ps_steer.py also enforces the startup import guard.
from job_ps_steer import _generation_rows, _prepare_records

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import gc
import json
import logging
import math
import shutil
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq

from vilens import locks, models, steer
from vilens.config import load_config, study_models
from vilens.scale_analysis import (
    AnalysisScope, apply_analysis_selection, current_scope, input_unit_path,
    input_unit_paths, scoped_output_root,
)
from vilens.derived import stream, target_string
from vilens.posthoc import POSTHOC_TITLE, has_cjk_unified_ideograph, percentile_ci, target_language_class
from vilens.preflight import format_checks, preflight_ok, run_preflight
from vilens.forward_scope import configure_forward_scope

LOGGER = logging.getLogger("job_posthoc_c")
FAMILIES = ("gemma", "qwen", "llama")
LANGUAGES = ("en", "fr", "zh", "id")
EXPECTED_PEAKS = {"gemma": 18, "qwen": 24, "llama": 14}
CLASS_ORDER = ("VI", "TARGET_L", "EN", "OTHER-LANG", "DAMAGE")
_ACTIVE_SCOPE: AnalysisScope | None = None
_ACTIVE_CONFIG: Mapping[str, Any] | None = None


def _family_input_path(root: Path, family: str, template: str) -> Path:
    """Resolve an analysis input with the registered family key under its label root."""
    if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale and _ACTIVE_CONFIG is not None:
        return input_unit_path(root, _ACTIVE_CONFIG, _ACTIVE_SCOPE.label, template)
    return root / template.format(family=family)


def _reports_root() -> Path:
    """Resolve summary reports for an isolated label or the legacy reports root."""
    return _ACTIVE_SCOPE.reports_root if _ACTIVE_SCOPE and _ACTIVE_SCOPE.reports_root else REPO / "reports"


def _c_results_root(cfg: Mapping[str, Any]) -> Path:
    """Resolve saved C/E8 inputs, retaining the original input tree for equivalence."""
    scope = _ACTIVE_SCOPE or current_scope(cfg)
    return scope.results_root if scope is not None and scope.results_root is not None else REPO / "results"


def _c0_stored_coverage(
    cfg: Mapping[str, Any],
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    peaks: Mapping[str, int],
) -> list[Any]:
    """Require every C0 item to exist in that scope's stored E8 EN/k=1 rows."""
    from vilens.preflight import Check

    checks = []
    root = _c_results_root(cfg) / "ps"
    for family in FAMILIES:
        expected = {str(row["concept_id"]) for row in records[family][:20]}
        path = _family_input_path(
            root,
            family,
            f"family={{family}}__format=translation__kind=generation-k1__layer={peaks[family]}__pass=ps__source=primary.parquet",
        )
        if not path.is_file():
            checks.append(Check("c0_stored_coverage", "FAIL", f"{family}: missing stored E8 {path}"))
            continue
        stored = set(pq.read_table(path, columns=["concept_id"]).column("concept_id").to_pylist())
        missing = sorted(expected - stored)
        status = "PASS" if not missing else "FAIL"
        checks.append(Check(
            "c0_stored_coverage",
            status,
            f"{family}: {len(expected) - len(missing)}/20 present; layer={peaks[family]}; path={path}; missing={missing}",
        ))
    return checks


def _rng_label(label: str) -> str:
    """Preserve original stream keys and use a scale model's registered family key."""
    return _ACTIVE_SCOPE.rng_key if _ACTIVE_SCOPE and _ACTIVE_SCOPE.scale else label


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a small frozen JSONL manifest."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV with the required POSTHOC-ABC table title."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    if "table_title" in output.columns:
        output["table_title"] = POSTHOC_TITLE
    else:
        output.insert(0, "table_title", POSTHOC_TITLE)
    output.to_csv(path, index=False)


def _logger() -> logging.Logger:
    """Configure stdout and persistent job logging."""
    from vilens.cli import setup_logging

    return setup_logging("job_posthoc_c", "logs")


def _selected_records(cfg: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Reuse E8's exact selected concepts and primary prompts."""
    import job_ps_steer
    job_ps_steer.FAMILIES = FAMILIES
    _prepare_records = job_ps_steer._prepare_records

    by_family, concepts, _counts = _prepare_records(cfg, "primary")
    return {family: list(by_family[family]["translation"]) for family in FAMILIES}, concepts


def _peak_layers(labels: Sequence[str] | None = None) -> dict[str, int]:
    """Read each family’s E8 k=1 English-rate peak and require the frozen expected layer."""
    if labels is None:
        labels = FAMILIES
    rates = pd.read_csv(_reports_root() / "E8_rates.csv")
    peaks: dict[str, int] = {}
    for family in labels:
        group = rates.loc[
            rates["family"].astype(str).eq(family)
            & rates["format"].astype(str).eq("translation")
            & rates["setting"].astype(str).eq("k1")
        ].copy()
        if group.empty:
            raise FileNotFoundError(f"No E8 translation k1 rates for {family}")
        maximum = pd.to_numeric(group["en_rate"], errors="raise").max()
        layers = sorted(pd.to_numeric(group.loc[pd.to_numeric(group["en_rate"]).eq(maximum), "layer"]).astype(int).unique())
        print(f"{POSTHOC_TITLE}: E8 k=1 EN-rate peak {family} layer={layers} rate={maximum:.9f}", flush=True)
        peak_layer = min(layers)
        expected = None if (_ACTIVE_SCOPE and _ACTIVE_SCOPE.scale) else EXPECTED_PEAKS.get(family)
        if expected is not None and peak_layer != expected:
            raise AssertionError(f"E8 k=1 EN-rate peak for {family} is {layers}, expected {EXPECTED_PEAKS[family]}")
        peaks[family] = peak_layer
    return peaks


def _preflight(cfg: dict[str, Any], gpu: bool, records: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
    """Validate manifests, data, pinned snapshots, locks, and output paths."""
    from vilens.data import prompt_file_paths

    paths = prompt_file_paths(cfg)
    inputs = [str(cfg["paths"]["concepts_jsonl"])]
    inputs.extend(str(paths[str(stem)]) for stem in cfg["pl"]["primary"]["files"])
    rel_inputs = [str(Path(path).resolve().relative_to(REPO.resolve())) for path in inputs]
    all_records = [row for family in FAMILIES for row in records[family]]
    checks = run_preflight(
        cfg, repo_root=REPO, step="POSTHOC-ABC", gpu=gpu,
        inputs=rel_inputs, families=list(FAMILIES), records=all_records,
        output_dirs=[_reports_root() / "posthoc", _c_results_root(cfg) / "posthoc_c"],
        entrypoint=Path(__file__),
    )
    from vilens.preflight import Check
    for relative in (
        "derived/e8_order.jsonl", "derived/target_forms.jsonl",
        "derived/cognate_flags.jsonl", "reports/E8_rates.csv",
    ):
        path = (_reports_root() / "E8_rates.csv") if relative == "reports/E8_rates.csv" else REPO / relative
        if path.is_file():
            checks.append(Check("C frozen manifest", "PASS", f"{relative}; bytes={path.stat().st_size}"))
        else:
            checks.append(Check("C frozen manifest", "FAIL", f"missing {relative}"))
    try:
        peaks = _peak_layers()
    except Exception as exc:
        peaks = {}
        checks.append(Check("C E8 peak", "FAIL", f"{type(exc).__name__}: {exc}"))
    for family in FAMILIES:
        input_root = (
            _ACTIVE_SCOPE.results_root
            if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.results_root is not None
            else _c_results_root(cfg)
        )
        pd_path = _family_input_path(
            input_root / "pd", family,
            "family={family}__format=translation__pass=pd__source=matched.parquet",
        )
        pd_residual = pd_path.with_suffix(".resid.npy")
        competence_key = (
            _ACTIVE_SCOPE.label
            if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale
            else family
        )
        for path in (
            pd_path,
            pd_residual,
            input_root / "analysis/primary" / f"family={competence_key}" / "competence.parquet",
        ):
            if not path.is_file():
                checks.append(Check("C input", "FAIL", f"missing {path}"))
        if pd_path.is_file() and pd_residual.is_file():
            residual = np.load(pd_residual, mmap_mode="r", allow_pickle=False)
            pd_rows = int(pq.ParquetFile(pd_path).metadata.num_rows)
            status = "PASS" if residual.ndim == 3 and residual.shape[0] == pd_rows else "FAIL"
            checks.append(Check(
                "C translation P-D residuals", status,
                f"{pd_residual.relative_to(REPO)}; shape={residual.shape}; index_rows={pd_rows}",
            ))
        peak = peaks.get(family)
        if peak is not None:
            path = _family_input_path(
                _c_results_root(cfg) / "ps", family,
                f"family={{family}}__format=translation__kind=generation-k1__layer={peak}__pass=ps__source=primary.parquet",
            )
            if not path.is_file():
                from vilens.preflight import Check
                checks.append(Check("C E8 generation", "FAIL", f"missing {path}"))
    if peaks:
        checks.extend(_c0_stored_coverage(cfg, records, peaks))
    LOGGER.info("C preflight\n%s", format_checks(checks))
    return preflight_ok(checks)


def _target_forms() -> dict[tuple[str, str, str], str]:
    """Load frozen selected target forms, including the primary no-space Chinese form."""
    forms: dict[tuple[str, str, str], str] = {}
    for row in _read_jsonl(REPO / "derived/target_forms.jsonl"):
        forms[(str(row["concept_id"]), str(row["target_lang"]), str(row["target_variant"]))] = str(row["target"])
    return forms


def _french_cognate_flags(cfg: Mapping[str, Any]) -> dict[str, bool]:
    """Read the frozen English–French distance flag at its configured threshold."""
    threshold = float(cfg["text"]["cognate_max_distance"])
    output: dict[str, bool] = {}
    for row in _read_jsonl(REPO / "derived/cognate_flags.jsonl"):
        distance = float(row["d_en_fr"])
        output[str(row["concept_id"])] = distance < threshold
    return output


def _direction_vectors(family: str, layer: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Construct translation fit-split class means and L-minus-VI steering vectors."""
    from vilens.analysis.la import fit_layer_directions

    pd_root = (
        _ACTIVE_SCOPE.results_root / "pd"
        if _ACTIVE_SCOPE and _ACTIVE_SCOPE.results_root is not None
        else REPO / "results/pd"
    )
    path = _family_input_path(
        pd_root, family, "family={family}__format=translation__pass=pd__source=matched.parquet"
    )
    frame = pq.read_table(path, columns=["row", "lang", "split"]).to_pandas().sort_values("row", kind="stable")
    residual = np.load(path.with_suffix(".resid.npy"), mmap_mode="r", allow_pickle=False)
    fit = frame["split"].astype(str).eq("fit").to_numpy()
    labels = frame.loc[fit, "lang"].astype(str).to_numpy()
    activations = np.asarray(residual[fit, int(layer), :], dtype=np.float32)
    _center, _centered_directions, means = fit_layer_directions(
        activations, labels, class_order=("vi", *LANGUAGES)
    )
    counts = {language: int(np.count_nonzero(labels == language)) for language in means}
    vectors = {language: np.asarray(means[language] - means["vi"], dtype=np.float32) for language in LANGUAGES}
    return vectors, counts


def _target_delta_first_batch(
    loaded: Any,
    family: str,
    records: Sequence[Mapping[str, Any]],
    concepts: Mapping[str, Mapping[str, Any]],
    language: str,
    target_forms: Mapping[tuple[str, str, str], str],
    *,
    layer: int,
    vector: np.ndarray,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Compute target-language minus Vietnamese first-content-token log-probability."""
    from vilens.steer import _left_pad, _pad_id, steer_block
    from vilens.tokenize import TokenClassifier, encode_joint

    tokenizer = loaded.tokenizer
    classifier = TokenClassifier(tokenizer)
    device = next(loaded.model.parameters()).device
    specs: list[dict[str, Any]] = []
    variant = "nospace" if language == "zh" else "released"
    for record in records:
        concept_id = str(record["concept_id"])
        concept = concepts[concept_id]
        targets = []
        for target_language, target_variant in ((language, variant), ("vi", "released")):
            form = target_forms.get((concept_id, target_language, target_variant))
            if form is None:
                # The vi released form is present in the same frozen target-form manifest.
                raise KeyError(f"No frozen target form for {concept_id}/{target_language}/{target_variant}")
            encoding = encode_joint(
                tokenizer, str(record["prompt"]), target_string(concept, target_language, target_variant),
                strict=True, vocab_head=int(loaded.vocab_size), context=f"C {family}/{concept_id}/{target_language}",
            )
            content_index = next((i for i, token_id in enumerate(encoding.target_ids) if classifier.is_content(token_id)), None)
            if content_index is None:
                raise ValueError(f"No first content token for {concept_id}/{target_language}")
            sequence = list(encoding.joint_ids[: len(encoding.prompt_ids) + int(content_index) + 1])
            targets.append({
                "sequence": sequence,
                "token_id": int(encoding.target_ids[content_index]),
                "positions_start": len(encoding.prompt_ids) - 1,
                "predict_position": len(encoding.prompt_ids) - 1 + int(content_index),
            })
        specs.append({"concept_id": concept_id, "targets": targets})
    output_rows: list[dict[str, Any]] = []
    for start in range(0, len(specs), int(batch_size)):
        batch = specs[start : start + int(batch_size)]
        flat = [target for item in batch for target in item["targets"]]
        sequences = [target["sequence"] for target in flat]
        ids, mask, position_ids = _left_pad(sequences, _pad_id(tokenizer), device)
        width = ids.shape[1]
        positions = [
            list(range(width - len(target["sequence"]) + target["positions_start"], width))
            for target in flat
        ]
        with steer_block(loaded, layer, vector, 1.0, positions=positions), torch.inference_mode():
            result = loaded.model(input_ids=ids, attention_mask=mask, position_ids=position_ids, use_cache=False)
        prediction_positions = torch.as_tensor(
            [width - len(target["sequence"]) + target["predict_position"] for target in flat],
            dtype=torch.long, device=device,
        )
        row_indices = torch.arange(len(flat), dtype=torch.long, device=device)
        logits = result.logits[row_indices, prediction_positions]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        token_ids = torch.as_tensor([target["token_id"] for target in flat], dtype=torch.long, device=device)
        logp = log_probs.gather(1, token_ids[:, None]).squeeze(1).detach().cpu().numpy()
        for local_index, item in enumerate(batch):
            l_value, vi_value = float(logp[2 * local_index]), float(logp[2 * local_index + 1])
            output_rows.append({
                "concept_id": item["concept_id"], "target_logprob": l_value,
                "vi_logprob": vi_value, "delta": l_value - vi_value,
            })
    return output_rows


def _bootstrap_values(values: Sequence[float], concept_ids: Sequence[str], cfg: Mapping[str, Any], key: str) -> tuple[float, float, float, int]:
    """Return mean and named concept-bootstrap confidence interval."""
    if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale:
        key = key.replace(f"|{_ACTIVE_SCOPE.label}|", f"|{_ACTIVE_SCOPE.rng_key}|")
    ordered = sorted(zip(map(str, concept_ids), map(float, values), strict=True))
    ids = [value[0] for value in ordered]
    arr = np.asarray([value[1] for value in ordered], dtype=np.float64)
    if not ids:
        return float("nan"), float("nan"), float("nan"), 0
    rng = stream(int(cfg["seed"]), key)
    draws = rng.integers(0, len(ids), size=(int(cfg["steering"]["bootstrap_resamples"]), len(ids)), endpoint=False)
    samples = arr[draws].mean(axis=1)
    low, high, valid = percentile_ci(samples)
    return float(arr.mean()), low, high, valid


def _generate_arm(
    loaded: Any,
    family: str,
    records: Sequence[Mapping[str, Any]],
    concepts: Mapping[str, Mapping[str, Any]],
    target_forms: Mapping[tuple[str, str, str], str],
    vector: np.ndarray,
    layer: int,
    arm: str,
    cfg: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Generate an arm with the frozen E8 greedy decoder and score A10 classes."""
    batch_size = int(cfg["steering"]["batch_size"][family])
    generated = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        generated.extend(steer.greedy_generate_batch(
            loaded,
            [str(row["prompt"]) for row in batch],
            max_new_tokens=int(cfg["steering"]["gen_max_new_tokens"]),
            stop_strings=cfg["steering"]["stop_strings"],
            vector=vector, layer=layer, k=1.0,
        ))
    from job_ps_steer import _generation_rows
    base_rows = _generation_rows(
        loaded, "primary", "translation", records, generated, concepts,
        layer=layer, setting=arm, k_value=1.0,
    )
    fr_cognate = _french_cognate_flags(cfg)
    rows = []
    l_lang = arm.split("_")[-1]
    language = l_lang if l_lang in LANGUAGES else arm.removeprefix("raw_").removeprefix("norm_matched_")
    if language not in LANGUAGES:
        raise ValueError(f"Cannot resolve target language for arm {arm}")
    variant = "nospace" if language == "zh" else "released"
    for record, result, base in zip(records, generated, base_rows, strict=True):
        concept_id = str(record["concept_id"])
        answer = str(result["answer_text"])
        base_class = str(base["competence_class"])
        target_form = target_forms[(concept_id, language, variant)]
        class_name = target_language_class(
            answer, concepts[concept_id], language,
            base_class=base_class, target_form=target_form,
        )
        fr_equal_en = False
        if language == "fr":
            from vilens.score import normalize_answer
            fr_equal_en = normalize_answer(str(concepts[concept_id]["fr"])) == normalize_answer(str(concepts[concept_id]["en"]))
        rows.append({
            "family": family, "arm": arm, "concept_id": concept_id,
            "layer": int(layer), "answer_text": answer,
            "competence_class_a10": base_class, "posthoc_class": class_name,
            "zh_script_any": has_cjk_unified_ideograph(answer),
            "fr_cognate_or_equal_en": bool(language == "fr" and (fr_equal_en or fr_cognate.get(concept_id, False))),
            "table_title": POSTHOC_TITLE,
        })
    return rows


def _arm_provenance(
    loaded: Any, cfg: Mapping[str, Any], run_git: Any, family: str, arm: str,
    layer: int, expected_rows: int,
) -> dict[str, Any]:
    """Build standard run provenance for one generated-string unit."""
    from vilens.provenance import build

    return build(
        cfg, repo_root=REPO,
        unit_key={"family": family, "pass": "posthoc_c", "format": "translation", "arm": arm, "layer": int(layer)},
        entrypoint=Path(__file__), model_id=str(loaded.spec.hf_id),
        model_revision=str(loaded.spec.revision), dtype="torch.bfloat16",
        batch_size=int(cfg["steering"]["batch_size"][family]),
        expected_row_count=int(expected_rows), run_git=run_git,
    )


def _arm_is_complete(path: Path, provenance: Mapping[str, Any], cfg: Mapping[str, Any]) -> bool:
    """Check JSONL row count and the same provenance identity fields as pipeline units."""
    sidecar = path.with_suffix(".provenance.json")
    if not path.is_file() or not sidecar.is_file():
        return False
    try:
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        row_count = sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
    except (OSError, json.JSONDecodeError):
        return False
    fields = list(cfg["runtime"]["provenance_compare"])
    return (
        row_count == int(provenance["expected_row_count"])
        and saved.get("row_count") == row_count
        and saved.get("expected_row_count") == row_count
        and all(saved.get(field) == provenance.get(field) for field in fields)
    )


def _write_arm_jsonl(
    rows: Sequence[Mapping[str, Any]], path: Path, provenance: Mapping[str, Any]
) -> None:
    """Atomically persist generated strings and a rule-37 provenance sidecar."""
    from vilens.provenance import _utc_now

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    sidecar = path.with_suffix(".provenance.json")
    sidecar_temp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)
    payload = dict(provenance)
    payload["row_count"] = int(len(rows))
    payload["utc_end"] = _utc_now()
    payload["table_title"] = POSTHOC_TITLE
    sidecar_temp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    sidecar_temp.replace(sidecar)


def _classify_and_summarize(
    family: str,
    arm: str,
    rows: Sequence[Mapping[str, Any]],
    deltas: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build arm rates, French non-cognate rates, and continuous delta estimate."""
    ids = [str(row["concept_id"]) for row in rows]
    rates: list[dict[str, Any]] = []
    subsets = {"all": list(rows)}
    if arm.endswith("_fr"):
        subsets["non_cognate"] = [row for row in rows if not bool(row["fr_cognate_or_equal_en"])]
    for subset_name, subset in subsets.items():
        subset_ids = [str(row["concept_id"]) for row in subset]
        n = len(subset)
        for label in (*CLASS_ORDER, "zh_script_any"):
            english_arm = arm.endswith("_en") and label == "TARGET_L"
            flags = [
                bool(row["zh_script_any"]) if label == "zh_script_any"
                else (row["posthoc_class"] == "EN" if english_arm else row["posthoc_class"] == label)
                for row in subset
            ]
            count = int(sum(flags))
            rate = count / n if n else float("nan")
            if n:
                low, high, valid = _bootstrap_values(flags, subset_ids, cfg, f"posthoc_C|{family}|{arm}")[1:]
            else:
                low = high = float("nan")
                valid = 0
            rates.append({
                "family": family, "arm": arm, "subset": subset_name,
                "n": n, "class": label, "count": count, "rate": rate,
                "ci_low": low, "ci_high": high, "valid_draws": valid,
            })
    delta_by_id = {str(row["concept_id"]): float(row["delta"]) for row in deltas}
    delta_ids = [concept_id for concept_id in ids if concept_id in delta_by_id]
    delta_values = [delta_by_id[concept_id] for concept_id in delta_ids]
    mean, low, high, valid = _bootstrap_values(
        delta_values, delta_ids, cfg, f"posthoc_C|{family}|{arm}"
    )
    delta = {
        "family": family, "arm": arm, "n": len(delta_values),
        "mean_delta": mean, "ci_low": low, "ci_high": high, "valid_draws": valid,
    }
    return rates, delta


def _crosstab_rows(generated: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> pd.DataFrame:
    """Build the class audit cross-tab from in-memory per-item records."""
    a10_order = ("VI", "EN", "OTHER-LANG", "DAMAGE")
    rows: list[dict[str, Any]] = []
    for (family, arm), items in sorted(generated.items()):
        counts: dict[tuple[str, str], int] = {}
        for item in items:
            key = (str(item["posthoc_class"]), str(item["competence_class_a10"]))
            counts[key] = counts.get(key, 0) + 1
        for posthoc_class in CLASS_ORDER:
            for a10_class in a10_order:
                rows.append({
                    "table_title": POSTHOC_TITLE, "family": family, "arm": arm, "posthoc_class": posthoc_class,
                    "competence_class_a10": a10_class,
                    "count": counts.get((posthoc_class, a10_class), 0),
                })
    return pd.DataFrame.from_records(rows)


def _saved_arm_paths(
    results_root: Path, labels: Sequence[str], scoped: bool,
    cfg: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Return saved C arms, restricting to selected labels only for scoped summaries."""
    if scoped and _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale and cfg is not None:
        return [
            path for path in input_unit_paths(
                results_root / "posthoc_c", cfg, _ACTIVE_SCOPE.label, "family={family}__arm=*.jsonl"
            ) if "__c0" not in path.name
        ]
    return sorted(
        path for path in (results_root / "posthoc_c").glob("family=*__arm=*.jsonl")
        if "__c0" not in path.name
        and (not scoped or any(path.name.startswith(f"family={label}__arm=") for label in labels))
    )


def _check_a10_en_counts(raw_checks: Sequence[Mapping[str, Any]]) -> None:
    """Apply frozen absolute counts to originals; scale labels use the equality gate above."""
    expected_en = {"gemma": 266, "qwen": 250, "llama": 250}
    for row in raw_checks:
        family = str(row["family"])
        if family in expected_en and int(row["a10_en"]) != expected_en[family]:
            raise AssertionError(
                f"A10 EN count for {family} is {row['a10_en']}, expected {expected_en[family]}"
            )


def _resummarize(cfg: Mapping[str, Any]) -> int:
    """Recompute C summaries from saved generations without loading models or rewriting JSONL."""
    labels = (
        [_ACTIVE_SCOPE.family]
        if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale
        else [str(value) for value in cfg["pd"]["families"]]
        if _ACTIVE_SCOPE is not None
        else list(FAMILIES)
    )
    output = _reports_root() / "posthoc"
    reference_output = output
    results_root = _c_results_root(cfg)
    jsonl_paths = _saved_arm_paths(
        results_root, labels, scoped=_ACTIVE_SCOPE is not None, cfg=cfg
    )
    generated: dict[tuple[str, str], list[dict[str, Any]]] = {}
    target_forms = _target_forms()
    for path in jsonl_paths:
        rows = _read_jsonl(path)
        if not rows:
            raise ValueError(f"Empty saved arm JSONL: {path}")
        family, arm = str(rows[0]["family"]), str(rows[0]["arm"])
        if any(str(row["family"]) != family or str(row["arm"]) != arm for row in rows):
            raise ValueError(f"Mixed family/arm records in {path}")
        language = arm.rsplit("_", 1)[-1]
        if language not in LANGUAGES:
            raise ValueError(f"Cannot resolve language from saved arm {arm}")
        variant = "nospace" if language == "zh" else "released"
        for row in rows:
            concept_id = str(row["concept_id"])
            target_form = target_forms[(concept_id, language, variant)]
            row["posthoc_class"] = target_language_class(
                str(row["answer_text"]), {}, language,
                base_class=str(row["competence_class_a10"]), target_form=target_form,
            )
        key = (family, arm)
        if key in generated:
            raise ValueError(f"Duplicate saved arm JSONL for {key}")
        generated[key] = rows
    expected_arms = {
        (family, arm)
        for family in labels
        for arm in ("raw_en", "raw_fr", "raw_zh", "raw_id", "norm_matched_fr", "norm_matched_zh", "norm_matched_id")
    }
    if set(generated) != expected_arms:
        raise FileNotFoundError(
            f"Saved C arm set mismatch; missing={sorted(expected_arms - set(generated))}, "
            f"extra={sorted(set(generated) - expected_arms)}"
        )

    # Gates are checked before any report file is copied or overwritten.
    rates_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    for (family, arm), rows in sorted(generated.items()):
        continuous = [{"concept_id": str(row["concept_id"]), "delta": float(row["delta"])} for row in rows]
        rates, delta = _classify_and_summarize(family, arm, rows, continuous, cfg)
        rates_rows.extend(rates)
        delta_rows.append(delta)

    rates_frame = pd.read_csv(reference_output / "C_rates.csv")
    delta_frame = pd.read_csv(reference_output / "C_delta.csv")
    contrasts_frame = pd.read_csv(reference_output / "C_contrasts.csv")
    norms_frame = pd.read_csv(reference_output / "C_norms.csv")

    def verify_frame(
        saved: pd.DataFrame, recomputed: pd.DataFrame, keys: Sequence[str], values: Sequence[str], label: str
    ) -> None:
        saved_indexed = saved.set_index(list(keys)).sort_index()
        new_indexed = recomputed.set_index(list(keys)).sort_index()
        if not saved_indexed.index.equals(new_indexed.index):
            raise AssertionError(f"{label} row keys differ")
        for column in values:
            left = pd.to_numeric(saved_indexed[column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(new_indexed[column], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True):
                bad = np.flatnonzero(~np.isclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True))[:10]
                raise AssertionError(f"{label}.{column} differs at sorted rows {bad.tolist()}")

    verify_frame(
        delta_frame, pd.DataFrame.from_records(delta_rows), ("family", "arm"),
        ("n", "mean_delta", "ci_low", "ci_high", "valid_draws"), "C_delta",
    )

    layers = _peak_layers(labels)
    e8_rates = pd.read_csv(_reports_root() / "E8_rates.csv")
    raw_checks: list[dict[str, Any]] = []
    for family in labels:
        rows = generated[(family, "raw_en")]
        layer_values = {int(row["layer"]) for row in rows}
        if layer_values != {layers[family]}:
            raise AssertionError(f"{family}/raw_en JSONL layer {layer_values} differs from stored peak {layers[family]}")
        posthoc_en = sum(row["posthoc_class"] == "EN" for row in rows)
        a10_en = sum(row["competence_class_a10"] == "EN" for row in rows)
        e8 = e8_rates.loc[
            e8_rates["family"].astype(str).eq(family)
            & e8_rates["format"].astype(str).eq("translation")
            & e8_rates["setting"].astype(str).eq("k1")
            & pd.to_numeric(e8_rates["layer"], errors="coerce").eq(layers[family])
        ]
        if len(e8) != 1:
            raise AssertionError(f"Expected one E8 k1 row for {family}/layer={layers[family]}, found {len(e8)}")
        e8_en = int(e8.iloc[0]["en_count"])
        raw_checks.append({"family": family, "layer": layers[family], "posthoc_en": posthoc_en, "a10_en": a10_en, "e8_en": e8_en})
        if _ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale:
            if posthoc_en != a10_en:
                raise AssertionError(f"raw_en/A10 count mismatch for {family}: {raw_checks[-1]}")
            e8_path = _family_input_path(
                _c_results_root(cfg) / "ps", family,
                "family={family}__format=translation__kind=generation-k1__layer={layer}__pass=ps__source=primary.parquet"
                .replace("{layer}", str(layers[family])),
            )
            e8_frame = pq.read_table(e8_path, columns=["concept_id", "answer_text", "competence_class"]).to_pandas()
            e8_frame["concept_id"] = e8_frame["concept_id"].astype(str)
            if not e8_frame["concept_id"].is_unique:
                raise AssertionError(f"Duplicate stored E8 concept ids for {family}")
            e8_items = e8_frame.set_index("concept_id")
            c_items = {str(row["concept_id"]): row for row in rows}
            if set(e8_items.index) != set(c_items):
                raise AssertionError(
                    f"raw_en/E8 concept ids differ for {family}: "
                    f"missing={sorted(set(e8_items.index) - set(c_items))[:10]}, "
                    f"extra={sorted(set(c_items) - set(e8_items.index))[:10]}"
                )
            comparison_rows = []
            for concept_id in sorted(c_items):
                e8_item = e8_items.loc[concept_id]
                c_item = c_items[concept_id]
                e8_text = str(e8_item["answer_text"])
                c_text = str(c_item["answer_text"])
                e8_class = str(e8_item["competence_class"])
                c_a10_class = str(c_item["competence_class_a10"])
                comparison_rows.append({
                    "concept_id": concept_id, "e8_text": e8_text, "c_text": c_text,
                    "e8_class": e8_class, "c_a10_class": c_a10_class,
                    "string_equal": e8_text == c_text, "class_equal": e8_class == c_a10_class,
                })
            comparison_path = output / "C_raw_en_vs_E8.csv"
            _write_csv(pd.DataFrame.from_records(comparison_rows), comparison_path)
            LOGGER.info(
                "C scale raw_en gate counts for %s: posthoc=%d A10=%d E8=%d; item comparison=%s",
                family, posthoc_en, a10_en, e8_en, comparison_path,
            )
        elif not (posthoc_en == a10_en == e8_en):
            raise AssertionError(f"raw_en count mismatch for {family}: {raw_checks[-1]}")
    if not (_ACTIVE_SCOPE is not None and _ACTIVE_SCOPE.scale):
        _check_a10_en_counts(raw_checks)

    for (family, arm), rows in generated.items():
        if arm.endswith("_en"):
            continue
        offenders = [
            str(row["concept_id"]) for row in rows
            if row["posthoc_class"] != "TARGET_L"
            and row["posthoc_class"] != row["competence_class_a10"]
        ]
        if offenders:
            raise AssertionError(f"Non-en non-target classes differ from A10 for {family}/{arm}: {offenders[:20]}")

    contrast_rows: list[dict[str, Any]] = []
    for family in labels:
        en_rows = {str(row["concept_id"]): row for row in generated[(family, "raw_en")]}
        for (other_family, arm), target_items in sorted(generated.items()):
            if other_family != family or arm.endswith("_en"):
                continue
            target_rows = {str(row["concept_id"]): row for row in target_items}
            common = sorted(set(en_rows) & set(target_rows))
            differences = [
                float(target_rows[c]["posthoc_class"] == "TARGET_L")
                - float(en_rows[c]["posthoc_class"] == "EN")
                for c in common
            ]
            mean, low, high, valid = _bootstrap_values(
                differences, common, cfg, f"posthoc_C|{_rng_label(family)}|contrast|{arm}"
            )
            contrast_rows.append({
                "family": family, "arm": arm, "comparison": "TARGET_L minus EN-arm EN",
                "n": len(common), "contrast": mean, "ci_low": low, "ci_high": high, "valid_draws": valid,
            })
    new_contrasts = pd.DataFrame.from_records(contrast_rows)
    # The saved contrast table predates Amendment 2, so its English-arm values are
    # expected to differ. Independently reproduce every corrected row from the
    # immutable JSONL labels and the registered named bootstrap stream.
    if len(new_contrasts) != len(contrast_rows):
        raise AssertionError("Corrected C_contrasts row count changed during JSONL audit")
    for row in new_contrasts.itertuples(index=False):
        en_rows = {str(item["concept_id"]): item for item in generated[(str(row.family), "raw_en")]}
        arm_rows = {str(item["concept_id"]): item for item in generated[(str(row.family), str(row.arm))]}
        common = sorted(set(en_rows) & set(arm_rows))
        direct = [
            float(arm_rows[c]["posthoc_class"] == "TARGET_L")
            - float(en_rows[c]["posthoc_class"] == "EN")
            for c in common
        ]
        expected = _bootstrap_values(
            direct, common, cfg, f"posthoc_C|{_rng_label(str(row.family))}|contrast|{row.arm}"
        )
        observed = (float(row.contrast), float(row.ci_low), float(row.ci_high), int(row.valid_draws))
        if int(row.n) != len(common) or not np.allclose(
            observed, expected, rtol=0.0, atol=1e-12, equal_nan=True
        ):
            raise AssertionError(
                f"Corrected contrast failed direct JSONL reproduction: {row.family}/{row.arm}; "
                f"observed={observed}, expected={expected}, n={row.n}/{len(common)}"
            )

    # Norms are not stored in generated JSONL; verify them from the same frozen P-D fit residuals.
    norm_rows: list[dict[str, Any]] = []
    for family in labels:
        vectors, fit_counts = _direction_vectors(family, layers[family])
        vector_norms = {language: float(np.linalg.norm(vector)) for language, vector in vectors.items()}
        for language in LANGUAGES:
            norm_rows.append({
                "family": family, "language": language, "vector_norm": vector_norms[language],
                "ratio_to_en": vector_norms[language] / vector_norms["en"],
                "fit_count": fit_counts[language],
            })
    recomputed_norms = pd.DataFrame.from_records(norm_rows).set_index(["family", "language"]).sort_index()
    saved_norms = norms_frame.set_index(["family", "language"]).sort_index()
    if not saved_norms.index.equals(recomputed_norms.index):
        raise AssertionError("C_norms family/language rows differ from P-D residual reconstruction")
    for column, tolerance in (("vector_norm", 5e-4), ("ratio_to_en", 1e-6)):
        saved_values = pd.to_numeric(saved_norms[column], errors="coerce").to_numpy(dtype=float)
        rebuilt_values = pd.to_numeric(recomputed_norms[column], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(saved_values, rebuilt_values, rtol=0.0, atol=tolerance, equal_nan=True):
            bad = np.flatnonzero(~np.isclose(saved_values, rebuilt_values, rtol=0.0, atol=tolerance, equal_nan=True))[:10]
            raise AssertionError(
                f"C_norms.{column} differs from P-D residual reconstruction at sorted rows {bad.tolist()}"
            )
    if not np.array_equal(
        pd.to_numeric(saved_norms["fit_count"], errors="coerce").to_numpy(dtype=int),
        pd.to_numeric(recomputed_norms["fit_count"], errors="coerce").to_numpy(dtype=int),
    ):
        raise AssertionError("C_norms fit_count differs from P-D residual reconstruction")

    crosstab = _crosstab_rows(generated)
    rates_new = pd.DataFrame.from_records(rates_rows)

    # Preserve all pre-fix C CSVs before replacing derived tables. Refuse to overwrite an older archive.
    backup = output / "superseded_bug_C_en"
    if not (_ACTIVE_SCOPE and _ACTIVE_SCOPE.equiv):
        if backup.exists() and any(backup.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty superseded table archive: {backup}")
        backup.mkdir(parents=True, exist_ok=True)
        for old_path in sorted(output.glob("C_*.csv")):
            shutil.copy2(old_path, backup / old_path.name)
        old_report = output / "C_steer_control.md"
        if old_report.is_file():
            shutil.copy2(old_report, backup / old_report.name)

    _write_csv(rates_new, output / "C_rates.csv")
    if _ACTIVE_SCOPE and _ACTIVE_SCOPE.equiv:
        _write_csv(pd.DataFrame.from_records(delta_rows), output / "C_delta.csv")
        _write_csv(recomputed_norms.reset_index(), output / "C_norms.csv")
    _write_csv(new_contrasts, output / "C_contrasts.csv")
    _write_csv(crosstab, output / "C_class_crosstab.csv")
    lines = [
        f"# {POSTHOC_TITLE} — other-language steering control", "",
        "TARGET_L is conservative: synonyms/inflections are scored OTHER-LANG or DAMAGE, as for EN in E8.",
        "Amendment 2: English-arm classification bug fixed; superseded tables kept in reports/posthoc/superseded_bug_C_en/.", "",
        "C_delta.csv was verified from the saved JSONL; C_norms.csv was verified from stored P-D fit residuals.", "",
    ]
    for row in norms_frame.itertuples(index=False):
        lines.append(f"- {row.family}/{row.language}: ||u_L||/||u_en|| = {row.ratio_to_en:.6f}.")
    target_rows = rates_new.loc[rates_new["class"].astype(str).eq("TARGET_L")]
    for row in target_rows.itertuples(index=False):
        lines.append(
            f"- {row.family}/{row.arm}/{row.subset}: TARGET_L {row.rate:.6f} "
            f"[95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
        )
    zh_rows = rates_new.loc[
        rates_new["class"].astype(str).eq("zh_script_any") & rates_new["subset"].astype(str).eq("all")
    ]
    for row in zh_rows.itertuples(index=False):
        lines.append(
            f"- {row.family}/{row.arm}: zh_script_any {row.rate:.6f} "
            f"[95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
        )
    for row in delta_frame.itertuples(index=False):
        lines.append(f"- {row.family}/{row.arm}: mean continuous Δ {row.mean_delta:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}.")
    for row in new_contrasts.itertuples(index=False):
        lines.append(f"- {row.family}/{row.arm}: TARGET_L minus EN-arm EN = {row.contrast:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}.")
    (output / "C_steer_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("C resummarize PASS: raw en counts=%s; contrasts=%d; arms=%d", raw_checks, len(new_contrasts), len(generated))
    return 0


def _run_family(
    family: str,
    layer: int,
    records: Sequence[Mapping[str, Any]],
    concepts: Mapping[str, Mapping[str, Any]],
    target_forms: Mapping[tuple[str, str, str], str],
    cfg: dict[str, Any],
    run_git: Any,
    *,
    gate_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Run C0, then all seven arms and their continuous companions for one family."""
    active_label = cfg.get("_active_model_label")
    if active_label in cfg.get("scale", {}).get("models", {}) and not locks.scale_e8_allowed(cfg, str(active_label)):
        raise RuntimeError(f"Scale C generation is locked until {active_label} Checkpoint-H and S_eval are committed")
    loaded = models.load(cfg, family, device="cuda")
    vectors, fit_counts = _direction_vectors(family, layer)
    norms = {language: float(np.linalg.norm(vector)) for language, vector in vectors.items()}
    if not norms["en"] or any(value <= 0 for value in norms.values()):
        raise ValueError(f"Degenerate C steering vector for {family}: {norms}")
    raw_vectors = {language: vector for language, vector in vectors.items()}
    matched_vectors = {
        language: np.asarray(vector * (norms["en"] / norms[language]), dtype=np.float32)
        for language, vector in vectors.items() if language != "en"
    }
    c0_rows: list[dict[str, Any]] = []
    # Keep original E8 batch composition for the first 20 checked items (the second
    # configured batch is generated with its full context, then only rows 17–20 checked).
    batch_size = int(cfg["steering"]["batch_size"][family])
    gate_records = list(records[:20])
    context_records = list(records[: min(len(records), math.ceil(20 / batch_size) * batch_size)])
    generated_context = []
    for start in range(0, len(context_records), batch_size):
        batch = context_records[start : start + batch_size]
        generated_context.extend(steer.greedy_generate_batch(
            loaded, [str(row["prompt"]) for row in batch],
            max_new_tokens=int(cfg["steering"]["gen_max_new_tokens"]),
            stop_strings=cfg["steering"]["stop_strings"],
            vector=raw_vectors["en"], layer=layer, k=1.0,
        ))
    from job_ps_steer import _generation_rows
    generated_gate = generated_context[: len(gate_records)]
    classes_gate = _generation_rows(
        loaded, "primary", "translation", gate_records, generated_gate, concepts,
        layer=layer, setting="k1", k_value=1.0,
    )
    e8_path = _family_input_path(
        _c_results_root(cfg) / "ps", family,
        f"family={{family}}__format=translation__kind=generation-k1__layer={layer}__pass=ps__source=primary.parquet",
    )
    stored = pq.read_table(e8_path, columns=["concept_id", "answer_text", "competence_class"]).to_pandas().set_index("concept_id")
    for record, generated, scored in zip(gate_records, generated_gate, classes_gate, strict=True):
        concept_id = str(record["concept_id"])
        if concept_id not in stored.index:
            c0_rows.append({"family": family, "concept_id": concept_id, "status": "MISSING_STORED", "generated": generated["answer_text"], "stored": "", "generated_class": scored["competence_class"], "stored_class": ""})
            continue
        saved = stored.loc[concept_id]
        string_match = str(generated["answer_text"]) == str(saved["answer_text"])
        class_match = str(scored["competence_class"]) == str(saved["competence_class"])
        c0_rows.append({
            "family": family, "concept_id": concept_id,
            "status": "MATCH" if string_match and class_match else "MISMATCH",
            "generated": str(generated["answer_text"]), "stored": str(saved["answer_text"]),
            "generated_class": str(scored["competence_class"]), "stored_class": str(saved["competence_class"]),
            "string_match": string_match, "class_match": class_match,
        })
    c0_pass = len(c0_rows) == 20 and all(row["status"] == "MATCH" for row in c0_rows)
    gate_path = _c_results_root(cfg) / "posthoc_c" / f"family={family}__arm=raw_en__c0.jsonl"
    gate_generated_rows = [
        {"table_title": POSTHOC_TITLE, "family": family, "arm": "raw_en", "concept_id": str(record["concept_id"]), "answer_text": str(generated["answer_text"]), "competence_class": str(scored["competence_class"]), "trial_gate_only": True}
        for record, generated, scored in zip(gate_records, generated_gate, classes_gate, strict=True)
    ]
    _write_arm_jsonl(
        gate_generated_rows, gate_path,
        _arm_provenance(loaded, cfg, run_git, family, "raw_en_c0", layer, len(gate_generated_rows)),
    )
    if not c0_pass:
        LOGGER.error("C0 FAILED for %s; full C stopped", family)
        return c0_rows, [], [], [], [], False
    if gate_only:
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
        return c0_rows, [], [], [], [], True

    arms: dict[str, tuple[str, np.ndarray]] = {f"raw_{lang}": (lang, raw_vectors[lang]) for lang in LANGUAGES}
    for language in ("fr", "zh", "id"):
        arms[f"norm_matched_{language}"] = (language, matched_vectors[language])
    all_rates: list[dict[str, Any]] = []
    all_deltas: list[dict[str, Any]] = []
    all_generated: dict[str, list[dict[str, Any]]] = {}
    for arm, (language, vector) in arms.items():
        arm_path = _c_results_root(cfg) / "posthoc_c" / f"family={family}__arm={arm}.jsonl"
        provenance = _arm_provenance(loaded, cfg, run_git, family, arm, layer, len(records))
        if _arm_is_complete(arm_path, provenance, cfg):
            arm_rows = _read_jsonl(arm_path)
        else:
            arm_rows = _generate_arm(loaded, family, records, concepts, target_forms, vector, layer, arm, cfg)
            continuous = _target_delta_first_batch(
                loaded, family, records, concepts, language, target_forms,
                layer=layer, vector=vector, batch_size=batch_size,
            )
            continuous_by_id = {str(row["concept_id"]): row for row in continuous}
            for row in arm_rows:
                row["table_title"] = POSTHOC_TITLE
                companion = continuous_by_id[str(row["concept_id"])]
                row["target_logprob"] = float(companion["target_logprob"])
                row["vi_logprob"] = float(companion["vi_logprob"])
                row["delta"] = float(companion["delta"])
            _write_arm_jsonl(arm_rows, arm_path, provenance)
        continuous = [
            {"concept_id": str(row["concept_id"]), "delta": float(row["delta"])}
            for row in arm_rows
        ]
        for row in arm_rows:
            row["table_title"] = POSTHOC_TITLE
        all_generated[arm] = arm_rows
        rates, delta = _classify_and_summarize(family, arm, arm_rows, continuous, cfg)
        all_rates.extend(rates)
        all_deltas.append(delta)
    norms_rows = [
        {"family": family, "language": language, "vector_norm": norms[language], "ratio_to_en": norms[language] / norms["en"], "fit_count": fit_counts[language]}
        for language in LANGUAGES
    ]
    # Paired contrasts use concept-aligned binary outcomes and a shared bootstrap sample.
    contrasts: list[dict[str, Any]] = []
    en_rows = {str(row["concept_id"]): row for row in all_generated["raw_en"]}
    for arm, (language, _vector) in arms.items():
        if language == "en":
            continue
        target_rows = {str(row["concept_id"]): row for row in all_generated[arm]}
        common_ids = sorted(set(en_rows) & set(target_rows))
        diffs = [
            float(target_rows[concept_id]["posthoc_class"] == "TARGET_L")
            - float(en_rows[concept_id]["posthoc_class"] == "EN")
            for concept_id in common_ids
        ]
        mean, low, high, valid = _bootstrap_values(
            diffs, common_ids, cfg, f"posthoc_C|{family}|contrast|{arm}"
        )
        contrasts.append({
            "family": family, "arm": arm, "comparison": "TARGET_L minus EN-arm EN",
            "n": len(common_ids), "contrast": mean, "ci_low": low,
            "ci_high": high, "valid_draws": valid,
        })
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return c0_rows, all_rates, all_deltas, contrasts, norms_rows, True


def _main(argv: Sequence[str] | None = None) -> int:
    """Run C preflight, exact trial gate, and other-language steering arms."""
    parser = argparse.ArgumentParser(description=POSTHOC_TITLE)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resummarize", action="store_true", help="recompute C summaries from saved JSONL; load no models")
    parser.add_argument("--model", help="one original family or registered scale model label; summary mode only")
    parser.add_argument("--equiv", action="store_true", help="write an original-family equivalence summary under the isolated _equiv root")
    parser.add_argument("--equiv-fwd", action="store_true", help="isolate original-family C generation under _equiv_fwd")
    args = parser.parse_args(argv)
    if args.resummarize and args.preflight_only:
        parser.error("--resummarize and --preflight-only are mutually exclusive")
    cfg = load_config(args.config)
    global LOGGER
    LOGGER = _logger()
    global _ACTIVE_SCOPE, _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg
    if args.resummarize:
        try:
            scopes = apply_analysis_selection(cfg, args.model, repo=REPO, equiv=args.equiv)
        except ValueError as exc:
            parser.error(str(exc))
        _ACTIVE_SCOPE = scopes[0] if args.model is not None else None
    elif args.model is not None or args.equiv or args.equiv_fwd:
        if args.equiv_fwd and args.model not in {"gemma", "qwen", "llama"}:
            parser.error("--equiv-fwd requires an original family label")
        cfg, active_family = configure_forward_scope(cfg, args.model, equiv_fwd=args.equiv_fwd, repo=REPO)
        if active_family is not None:
            global FAMILIES
            FAMILIES = (active_family,)
            from vilens.scale_analysis import AnalysisScope
            from vilens.config import scale_paths
            is_scale = args.model in cfg.get("scale", {}).get("models", {})
            base = REPO / scale_paths(cfg, args.model)["results"] if is_scale else REPO / "results/scale/_equiv_fwd" / args.model if args.equiv_fwd else None
            report_base = REPO / scale_paths(cfg, args.model)["reports"] if is_scale else REPO / "reports/scale/_equiv_fwd" / args.model if args.equiv_fwd else None
            _ACTIVE_SCOPE = AnalysisScope(
                label=args.model, family=active_family, rng_key=active_family if is_scale else args.model,
                results_root=base, reports_root=report_base, equiv=args.equiv_fwd, scale=is_scale,
            )
    started = time.monotonic()
    if args.resummarize:
        try:
            return _resummarize(cfg)
        except Exception:
            LOGGER.exception("C resummarize failed; existing outputs were not intentionally changed before gates")
            return 5
    try:
        records, concepts = _selected_records(cfg)
        active_label = cfg.get("_active_model_label")
        if active_label in cfg.get("scale", {}).get("models", {}):
            competent = len(records[FAMILIES[0]])
            if competent < 100:
                report_path = _reports_root() / "C_not_estimable.json"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps({"model_label": active_label, "status": "NOT ESTIMABLE", "n": competent, "minimum": 100}, indent=2) + "\n",
                    encoding="utf-8",
                )
                LOGGER.info("C NOT ESTIMABLE: competent concepts=%d; minimum=100; no generation", competent)
                return 0
        if not _preflight(cfg, gpu=not args.preflight_only, records=records):
            LOGGER.error("C preflight failed; no model weights loaded")
            return 2
        if args.preflight_only:
            LOGGER.info("C preflight-only complete; no model weights loaded")
            return 0
        target_forms = _target_forms()
        layers = _peak_layers()
        from vilens.provenance import capture_run_git
        run_git = capture_run_git(REPO, cfg)
        c0_all: list[dict[str, Any]] = []
        rate_all: list[dict[str, Any]] = []
        delta_all: list[dict[str, Any]] = []
        contrast_all: list[dict[str, Any]] = []
        norm_all: list[dict[str, Any]] = []
        # All family gates must pass before any full arm is generated.
        for family in FAMILIES:
            try:
                torch.cuda.reset_peak_memory_stats()
                c0, _, _, _, _, passed = _run_family(
                    family, layers[family], records[family], concepts, target_forms, cfg, run_git,
                    gate_only=True,
                )
                c0_all.extend(c0)
                output = _reports_root() / "posthoc"
                _write_csv(pd.DataFrame.from_records(c0_all), output / "C_trial_gate.csv")
                if not passed:
                    return 3
            except Exception:
                LOGGER.exception("C0 family %s failed", family)
                return 4
        for family in FAMILIES:
            try:
                torch.cuda.reset_peak_memory_stats()
                _c0, rates, deltas, contrasts, norms, passed = _run_family(
                    family, layers[family], records[family], concepts, target_forms, cfg, run_git
                )
                if not passed:
                    return 3
                rate_all.extend(rates)
                delta_all.extend(deltas)
                contrast_all.extend(contrasts)
                norm_all.extend(norms)
                LOGGER.info(
                    "C family=%s layer=%d rows=%d peak_gpu_gib=%.3f",
                    family, layers[family], len(records[family]),
                    torch.cuda.max_memory_allocated() / 1024**3,
                )
            except Exception:
                LOGGER.exception("C family %s failed", family)
                return 4
        output = _reports_root() / "posthoc"
        rates_frame = pd.DataFrame.from_records(rate_all)
        delta_frame = pd.DataFrame.from_records(delta_all)
        contrasts_frame = pd.DataFrame.from_records(contrast_all)
        norms_frame = pd.DataFrame.from_records(norm_all)
        _write_csv(rates_frame, output / "C_rates.csv")
        _write_csv(delta_frame, output / "C_delta.csv")
        _write_csv(contrasts_frame, output / "C_contrasts.csv")
        _write_csv(norms_frame, output / "C_norms.csv")
        lines = [
            f"# {POSTHOC_TITLE} — other-language steering control", "",
            "TARGET_L is conservative: synonyms/inflections are scored OTHER-LANG or DAMAGE, as for EN in E8.", "",
        ]
        for row in norms_frame.itertuples(index=False):
            lines.append(f"- {row.family}/{row.language}: ||u_L||/||u_en|| = {row.ratio_to_en:.6f}.")
        target_rows = rates_frame.loc[rates_frame["class"].astype(str).eq("TARGET_L")]
        for row in target_rows.itertuples(index=False):
            lines.append(
                f"- {row.family}/{row.arm}/{row.subset}: TARGET_L {row.rate:.6f} "
                f"[95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
            )
        zh_script_rows = rates_frame.loc[
            rates_frame["class"].astype(str).eq("zh_script_any")
            & rates_frame["subset"].astype(str).eq("all")
        ]
        for row in zh_script_rows.itertuples(index=False):
            lines.append(
                f"- {row.family}/{row.arm}: zh_script_any {row.rate:.6f} "
                f"[95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}."
            )
        for row in delta_frame.itertuples(index=False):
            lines.append(f"- {row.family}/{row.arm}: mean continuous Δ {row.mean_delta:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}.")
        for row in contrasts_frame.itertuples(index=False):
            lines.append(f"- {row.family}/{row.arm}: TARGET_L minus EN-arm EN = {row.contrast:.6f} [95% CI {row.ci_low:.6f}, {row.ci_high:.6f}], n={row.n}.")
        (output / "C_steer_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        LOGGER.info("C complete wall_seconds=%.3f peak_gpu_gib=%.3f", time.monotonic() - started, torch.cuda.max_memory_allocated() / 1024**3)
        return 0
    except Exception:
        LOGGER.exception("C preflight/run failed")
        LOGGER.error("%s", traceback.format_exc())
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
