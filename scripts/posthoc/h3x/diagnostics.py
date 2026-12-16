"""Pure helpers for the post-hoc H3X cognate diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


COGNATE_CLASSES = ("EXACT", "OVERLAP", "NONE", "NO_HAN")
FROZEN_E6_DZH = {
    "gemma": {"estimate": -0.0377752821647459, "ci_low": -0.0475678153507898, "ci_high": -0.0272009126225887},
    "qwen": {"estimate": -0.0103255175520915, "ci_low": -0.0126786712142546, "ci_high": -0.0080612072546271},
    "llama": {"estimate": 0.0076093341924023, "ci_low": 0.0042128379811695, "ci_high": 0.0108412209675329},
}


def classify_cognate(han: str | None, han_simplified: str | None, zh_target: str | None) -> str:
    """Classify a verified Han spelling against the primary simplified zh target."""
    if not isinstance(han, str) or not han.strip():
        return "NO_HAN"
    if not isinstance(han_simplified, str) or not han_simplified.strip():
        return "NO_HAN"
    if not isinstance(zh_target, str) or not zh_target.strip():
        return "NO_HAN"
    if han_simplified == zh_target:
        return "EXACT"
    return "OVERLAP" if set(han_simplified) & set(zh_target) else "NONE"


def cognate_subset_ids(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, set[str]]:
    """Return concept IDs for the two registered post-hoc sino subsets."""
    exact: set[str] = set()
    none_overlap: set[str] = set()
    for row in rows:
        concept_id = str(row["concept_id"])
        stratum = str(row.get("stratum", ""))
        cognate_class = str(row.get("class", ""))
        if stratum == "sino" and cognate_class == "EXACT":
            exact.add(concept_id)
        if stratum == "sino" and cognate_class in {"NONE", "OVERLAP"}:
            none_overlap.add(concept_id)
    return {"sino-EXACT": exact, "sino-NONE+OVERLAP": none_overlap}


def dzh_reproduction_gate(
    computed: Mapping[str, Mapping[str, float]],
    frozen: Mapping[str, Mapping[str, float]],
    *,
    tolerance: float = 1e-6,
) -> tuple[bool, list[dict[str, object]]]:
    """Compare pooled E6 D_zh point and CI fields against the frozen report."""
    rows: list[dict[str, object]] = []
    passed = True
    for model in ("gemma", "qwen", "llama"):
        for field in ("estimate", "ci_low", "ci_high"):
            observed = float(computed[model][field])
            reference = float(frozen[model][field])
            delta = abs(observed - reference)
            okay = delta <= tolerance
            passed &= okay
            rows.append({
                "model": model,
                "field": field,
                "computed": observed,
                "frozen": reference,
                "abs_delta": delta,
                "tolerance": float(tolerance),
                "status": "PASS" if okay else "FAIL",
            })
    return passed, rows


def baseline_reference_gate(corrected_rows, reference_rows, *, tolerance: float = 1e-6):
    """Compare concept-mean corrected LA_zh to post-hoc A's frozen curve rows."""
    import pandas as pd

    zh_reference = reference_rows.loc[
        reference_rows["target_lang"].astype(str).eq("zh")
    ].copy()
    if zh_reference.empty:
        return "UNAVAILABLE", []
    rows = []
    for model in ("gemma", "qwen", "llama"):
        selected = corrected_rows[model].copy()
        selected = selected.loc[
            selected["metric"].astype(str).eq("LA")
            & selected["target_lang"].astype(str).eq("zh")
        ]
        means = selected.groupby(["format", "layer"], as_index=False)["value"].mean()
        reference = zh_reference.loc[zh_reference["family"].astype(str).eq(model)]
        joined = means.merge(
            reference[["format", "layer", "LA_corrected"]],
            on=["format", "layer"], how="outer", validate="one_to_one", indicator=True,
        )
        for row in joined.to_dict("records"):
            both = row["_merge"] == "both"
            observed = float(row["value"]) if both else float("nan")
            expected = float(row["LA_corrected"]) if both else float("nan")
            delta = abs(observed - expected) if both else float("inf")
            layer_value = row["layer"]
            rows.append({
                "model": model, "format": str(row["format"]),
                "layer": int(layer_value) if pd.notna(layer_value) else "",
                "mean_corrected": observed, "reference_corrected": expected, "abs_delta": delta,
                "status": "PASS" if both and delta <= tolerance else "FAIL",
            })
    return ("PASS" if rows and all(row["status"] == "PASS" for row in rows) else "FAIL"), rows


def baseline_la_test_gate(la_by_model, reference_rows, *, tolerance: float = 1e-6):
    """Check stored concept-mean LA_zh against post-hoc A's uncorrected curve rows."""
    import pandas as pd

    zh_reference = reference_rows.loc[
        reference_rows["target_lang"].astype(str).eq("zh")
    ].copy()
    if zh_reference.empty:
        return "UNAVAILABLE", []
    zh_reference["layer"] = pd.to_numeric(zh_reference["layer"], errors="raise").astype(int)
    rows = []
    for model in ("gemma", "qwen", "llama"):
        selected = la_by_model[model].loc[
            la_by_model[model]["metric"].astype(str).eq("LA")
            & la_by_model[model]["target_lang"].astype(str).eq("zh")
            & la_by_model[model]["format"].astype(str).isin(("repetition", "translation"))
        ].copy()
        selected["layer"] = pd.to_numeric(selected["layer"], errors="raise").astype(int)
        means = selected.groupby(["format", "layer"], as_index=False)["value"].mean()
        reference = zh_reference.loc[zh_reference["family"].astype(str).eq(model)]
        joined = means.merge(
            reference[["format", "layer", "LA_test"]],
            on=["format", "layer"], how="outer", validate="one_to_one", indicator=True,
        )
        for row in joined.to_dict("records"):
            both = row["_merge"] == "both"
            observed = float(row["value"]) if both else float("nan")
            expected = float(row["LA_test"]) if both else float("nan")
            delta = abs(observed - expected) if both else float("inf")
            layer = row["layer"]
            rows.append({
                "model": model,
                "format": str(row["format"]),
                "layer": int(layer) if pd.notna(layer) else "",
                "mean_stored_LA_zh": observed,
                "A_LA_test": expected,
                "abs_delta": delta,
                "tolerance": float(tolerance),
                "status": "PASS" if both and delta <= tolerance else "FAIL",
            })
    return ("PASS" if rows and all(row["status"] == "PASS" for row in rows) else "FAIL"), rows


def corrected_dzh_by_construction(raw_rows):
    """Label raw D_zh rows as baseline-corrected under exact curve-level cancellation."""
    return [
        {
            **row,
            "correction": "A_vibase_curve_cancelled",
            "baseline_relation": "corrected D_zh equals raw D_zh by construction",
            "status": "COMPUTED_BY_CONSTRUCTION",
        }
        for row in raw_rows
    ]


def apply_zh_layer_baseline(la_rows, baseline_rows):
    """Subtract the post-hoc A Vietnamese-baseline mean by format and layer."""
    import pandas as pd

    selected = la_rows.loc[
        la_rows["metric"].astype(str).eq("LA")
        & la_rows["target_lang"].astype(str).eq("zh")
    ].copy()
    baseline = baseline_rows.loc[
        baseline_rows["target_lang"].astype(str).eq("zh"),
        ["format", "layer", "LA_vibase"],
    ].copy()
    result = selected.merge(
        baseline, on=["format", "layer"], how="left", validate="many_to_one"
    )
    if result["LA_vibase"].isna().any():
        raise ValueError("A baseline is missing a format/layer used by LA_zh")
    result["value"] = pd.to_numeric(result["value"], errors="raise") - pd.to_numeric(
        result["LA_vibase"], errors="raise"
    )
    return result.drop(columns=["LA_vibase"])
