"""Small statistical and classification helpers for POSTHOC-ABC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

POSTHOC_TITLE = "POST-HOC (exploratory; not a Checkpoint H verdict)"
LANGUAGES = ("vi", "en", "zh", "fr", "id")
AGGREGATIONS = ("s", "s1", "s_plus", "sequence_sum")


def lens_rule_flags(maxima: Mapping[str, float]) -> tuple[bool, bool]:
    """Return the frozen LENS-side H1/H2 rule flags from five rise maxima."""
    from .analysis.rise import decision_rule_quantities

    quantities = decision_rule_quantities(maxima)
    return bool(quantities["h1_rise_holds"]), bool(quantities["h2_band_holds"])


def direction_geometry(directions: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return the cosine matrix for the supplied centered language directions."""
    languages = tuple(directions)
    matrix = np.stack([np.asarray(directions[language], dtype=np.float64) for language in languages])
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms <= 0):
        raise ValueError("direction geometry is undefined for a zero vector")
    normalized = matrix / norms[:, None]
    return normalized @ normalized.T


def category_design(
    categories: Sequence[str], covariate: np.ndarray, *, reference: str = "1"
) -> tuple[np.ndarray, list[str]]:
    """Return intercept, token-category contrasts, and Zipf covariate."""
    values = np.asarray(categories, dtype=object)
    z = np.asarray(covariate, dtype=np.float64)
    if values.ndim != 1 or z.shape != values.shape:
        raise ValueError("categories and covariate must be aligned vectors")
    levels = sorted({str(value) for value in values})
    if not levels:
        raise ValueError("category design requires at least one observed category")
    # With no one-token items, use the first observed category, as formula-based
    # treatment coding does when its nominal first level is absent.
    if reference not in levels:
        reference = levels[0]
    columns = [np.ones(values.size, dtype=np.float64)]
    names = ["intercept"]
    for level in levels:
        if level == reference:
            continue
        columns.append(np.asarray([str(value) == level for value in values], dtype=np.float64))
        names.append(f"ntok_cat[{level}]")
    columns.append(z)
    names.append("zipf_en")
    return np.column_stack(columns), names


def pooled_language_design(
    languages: Sequence[str],
    categories: Sequence[str] | None,
    covariate: np.ndarray,
    *,
    reference_language: str = "en",
    reference_category: str = "1",
) -> tuple[np.ndarray, list[str]]:
    """Return treatment-coded language and optional token-category contrasts."""
    lang = np.asarray(languages, dtype=object)
    z = np.asarray(covariate, dtype=np.float64)
    if lang.ndim != 1 or z.shape != lang.shape:
        raise ValueError("languages and covariate must be aligned vectors")
    levels = sorted({str(value) for value in lang})
    if reference_language not in levels:
        raise ValueError(f"reference language {reference_language!r} is absent")
    columns = [np.ones(lang.size, dtype=np.float64)]
    names = ["intercept"]
    for level in levels:
        if level != reference_language:
            columns.append(np.asarray([str(value) == level for value in lang], dtype=np.float64))
            names.append(f"lang[{level}]")
    if categories is not None:
        cats = np.asarray(categories, dtype=object)
        if cats.shape != lang.shape:
            raise ValueError("categories and languages must be aligned vectors")
        cat_levels = sorted({str(value) for value in cats})
        if not cat_levels:
            raise ValueError("category design requires at least one observed category")
        if reference_category not in cat_levels:
            reference_category = cat_levels[0]
        for level in cat_levels:
            if level != reference_category:
                columns.append(np.asarray([str(value) == level for value in cats], dtype=np.float64))
                names.append(f"ntok_cat[{level}]")
    columns.append(z)
    names.append("zipf_en")
    return np.column_stack(columns), names


def cluster_bootstrap_ols(
    design: np.ndarray,
    outcome: np.ndarray,
    clusters: Sequence[str],
    *,
    resamples: int,
    seed: int,
    key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit OLS and concept-cluster bootstrap coefficient draws."""
    from .derived import stream

    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    ids = np.asarray(clusters, dtype=object)
    if x.ndim != 2 or y.shape != (len(x),) or ids.shape != y.shape:
        raise ValueError("OLS arrays are not row-aligned")
    unique = sorted({str(value) for value in ids})
    if not unique or resamples <= 0:
        raise ValueError("OLS bootstrap requires clusters and positive draws")
    index = {value: position for position, value in enumerate(unique)}
    cluster_index = np.asarray([index[str(value)] for value in ids], dtype=np.int64)
    point = np.linalg.lstsq(x, y, rcond=None)[0]
    rng = stream(int(seed), str(key))
    sampled = rng.integers(0, len(unique), size=(int(resamples), len(unique)), endpoint=False)
    draws = np.full((int(resamples), x.shape[1]), np.nan, dtype=np.float64)
    for draw_no, sample in enumerate(sampled):
        frequencies = np.bincount(sample, minlength=len(unique))
        weights = frequencies[cluster_index].astype(np.float64, copy=False)
        active = weights > 0
        weighted_x = x[active] * np.sqrt(weights[active, None])
        weighted_y = y[active] * np.sqrt(weights[active])
        draws[draw_no] = np.linalg.lstsq(weighted_x, weighted_y, rcond=None)[0]
    return point, draws


def percentile_ci(values: Sequence[float] | np.ndarray) -> tuple[float, float, int]:
    """Return finite two-sided 95% percentile limits and valid draw count."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan"), float("nan"), 0
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low), float(high), int(finite.size)


def target_language_class(
    answer: str,
    concept: Mapping[str, Any],
    language: str,
    *,
    base_class: str,
    target_form: str,
) -> str:
    """Insert single-form TARGET_L after A10 Vietnamese precedence."""
    if base_class == "VI":
        return "VI"
    if language == "en":
        return base_class
    from .score import matches

    if target_form.strip() and matches(answer, target_form):
        return "TARGET_L"
    if base_class == "EN":
        return "EN"
    if base_class == "OTHER-LANG":
        return "OTHER-LANG"
    return "DAMAGE"


def has_cjk_unified_ideograph(text: str) -> bool:
    """Return whether text contains a CJK Unified Ideograph code point."""
    return any(
        0x3400 <= ord(char) <= 0x4DBF
        or 0x4E00 <= ord(char) <= 0x9FFF
        or 0x20000 <= ord(char) <= 0x2A6DF
        or 0x2A700 <= ord(char) <= 0x2B73F
        or 0x2B740 <= ord(char) <= 0x2B81F
        or 0x2B820 <= ord(char) <= 0x2CEAF
        or 0x2CEB0 <= ord(char) <= 0x2EBEF
        or 0x2EBF0 <= ord(char) <= 0x2EE5F
        or 0x30000 <= ord(char) <= 0x3134F
        or 0x31350 <= ord(char) <= 0x323AF
    for char in text)
