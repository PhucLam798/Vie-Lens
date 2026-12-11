"""R5 raw-score batch and row-alignment diagnostics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .io import LENS_COLUMNS


ROW_KEYS_WITHOUT_TOKEN = [column for column in LENS_COLUMNS[:-1] if column != "token_id"]
_STABLE_CANDIDATE_KEYS = ("concept_id", "tok_idx", "is_content", "layer", "metric")


def _typed_key(value: Any) -> str:
    """Serialize a scalar key without collapsing values of different Python types."""
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, (bool, np.bool_)):
        return f"bool:{bool(value)}"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.floating)):
        return f"float:{float(value)!r}"
    if isinstance(value, str):
        return f"str:{value}"
    return f"{type(value).__name__}:{value!r}"


def align_diagnostic_rows(
    actual: pd.DataFrame,
    stored: pd.DataFrame,
    *,
    mode: str,
    shifted_control: bool = False,
) -> pd.DataFrame:
    """Match rows by identity except token id and expose token-id mismatches."""
    left = actual.copy().reset_index(drop=True)
    right = stored.copy().reset_index(drop=True)
    if shifted_control:
        right["tok_idx"] = pd.to_numeric(right["tok_idx"], errors="raise") - 1
    temp_keys = [f"__r5_key_{index}" for index in range(len(ROW_KEYS_WITHOUT_TOKEN))]
    for column, temp_key in zip(ROW_KEYS_WITHOUT_TOKEN, temp_keys, strict=True):
        left[temp_key] = left[column].map(_typed_key)
        right[temp_key] = right[column].map(_typed_key)
    merged = left.merge(
        right,
        on=temp_keys,
        how="left",
        suffixes=("_actual", "_stored"),
        indicator=True,
        validate="one_to_one",
    )
    # Keep the actual-side row keys under their standard names for grouping and CSV use.
    for column in ROW_KEYS_WITHOUT_TOKEN:
        merged[column] = merged[f"{column}_actual"]
    merged["mode"] = mode
    merged["row_match"] = merged["_merge"].eq("both")
    merged["token_id_match"] = (
        merged["row_match"]
        & merged["token_id_actual"].eq(merged["token_id_stored"])
    )
    merged["abs_delta"] = np.where(
        merged["row_match"],
        np.abs(merged["value_actual"] - merged["value_stored"]),
        np.nan,
    )
    mismatch_names: list[str] = []
    mismatch_examples: list[dict[str, Any]] = []
    if not merged["row_match"].all():
        candidate_index: dict[tuple[str, ...], list[int]] = {}
        for stored_index, stored_row in right.iterrows():
            candidate_key = tuple(_typed_key(stored_row[column]) for column in _STABLE_CANDIDATE_KEYS)
            candidate_index.setdefault(candidate_key, []).append(int(stored_index))
        for actual_index in merged.index[~merged["row_match"]]:
            actual_row = left.loc[actual_index]
            candidate_key = tuple(_typed_key(actual_row[column]) for column in _STABLE_CANDIDATE_KEYS)
            candidates = candidate_index.get(candidate_key, [])
            best_differences: list[str] | None = None
            best_stored: pd.Series | None = None
            for stored_index in candidates:
                stored_row = right.loc[stored_index]
                differences = [
                    column
                    for column in ROW_KEYS_WITHOUT_TOKEN
                    if _typed_key(actual_row[column]) != _typed_key(stored_row[column])
                ]
                if best_differences is None or len(differences) < len(best_differences):
                    best_differences = differences
                    best_stored = stored_row
            if best_differences:
                mismatch_names.extend(best_differences)
                mismatch_examples.append(
                    {
                        "actual_row": int(actual_index),
                        "key_columns_differ": best_differences,
                        "actual": {column: repr(actual_row[column]) for column in best_differences},
                        "stored": {
                            column: repr(best_stored[column]) if best_stored is not None else "<no candidate>"
                            for column in best_differences
                        },
                    }
                )
            else:
                mismatch_names.append("unresolved row key")
                mismatch_examples.append(
                    {
                        "actual_row": int(actual_index),
                        "key_columns_differ": ["unresolved row key"],
                        "actual": {column: repr(actual_row[column]) for column in ROW_KEYS_WITHOUT_TOKEN},
                        "stored": {},
                    }
                )
    merged["mismatch_key_columns"] = ""
    for example in mismatch_examples:
        merged.loc[example["actual_row"], "mismatch_key_columns"] = ";".join(example["key_columns_differ"])
    merged.attrs["mismatch_key_columns"] = sorted(set(mismatch_names))
    merged.attrs["unmatched_examples"] = mismatch_examples[:5]
    return merged


def delta_summary(frame: pd.DataFrame, *, group_column: str | None = None) -> dict[str, Any]:
    """Summarize explicit row and token matching plus absolute score deltas."""
    matched = frame.loc[frame["row_match"]]
    values = matched["abs_delta"].dropna().to_numpy(dtype=np.float64)
    result: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "n_matched": int(len(matched)),
        "row_match_rate": float(len(matched) / len(frame)) if len(frame) else float("nan"),
        "token_id_match_rate": (
            float(matched["token_id_match"].mean()) if len(matched) else float("nan")
        ),
        "median_abs_delta": float(np.quantile(values, 0.50)) if len(values) else float("nan"),
        "p95_abs_delta": float(np.quantile(values, 0.95)) if len(values) else float("nan"),
        "p99_abs_delta": float(np.quantile(values, 0.99)) if len(values) else float("nan"),
        "max_abs_delta": float(values.max()) if len(values) else float("nan"),
    }
    if group_column is not None:
        result["max_abs_delta_by_group"] = {
            str(key): float(value)
            for key, value in matched.groupby(group_column, dropna=False)["abs_delta"].max().items()
        }
    return result


def grouped_delta_summaries(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    """Return full score summaries for each present role or target variant."""
    result: dict[str, dict[str, Any]] = {}
    if frame.empty:
        return result
    for value, group in frame.groupby(column, dropna=False, sort=True):
        label = "<NA>" if pd.isna(value) else str(value)
        result[label] = delta_summary(group)
    return result


def sequence_signature(
    specs: Sequence[tuple[int, Any, str, str, Any]],
) -> list[tuple[Any, ...]]:
    """Stable identity for auditing P-L and R5 batch membership and ordering."""
    return [
        (
            str(item.record.get("format", "")),
            str(item.record.get("condition", "diac")),
            str(item.record.get("fewshot_set", "")),
            str(item.record.get("pl_shard", "")),
            str(item.concept_id),
            str(item.target_lang),
            str(item.target_variant),
            str(role),
            str(ref_id),
            tuple(int(token) for token in encoding.joint_ids),
            tuple(int(token) for token in encoding.target_ids),
        )
        for _index, item, role, ref_id, encoding in specs
    ]


def layer_band(layer: int, n_layers: int) -> str:
    """Group layers as embedding, early, middle, and final for the diagnostic summary."""
    if layer == 0:
        return "embedding"
    if layer == n_layers:
        return "final"
    if layer <= n_layers // 3:
        return "early"
    if layer <= (2 * n_layers) // 3:
        return "middle"
    return "final"
