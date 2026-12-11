# Post-hoc analyses A/B/C

POST-HOC (exploratory; not a Checkpoint H verdict). Decided 2026-10-22 after Checkpoint H and E6–E9. Frozen verdicts and primary outputs remain unchanged.

## Common scope

Use the cf729 cognate-free item set, condition `diac`, few-shot set 1, and the repetition and translation formats; exclude cloze. For Chinese readout use the primary no-space variant. Every output file and table title must include “POST-HOC (exploratory; not a Checkpoint H verdict)”. All calculations use the frozen primary methods and existing functions where specified. The analyses are exploratory and do not amend or replace frozen verdicts.

Read these configuration keys from `configs/experiments.yaml`: `seed`; `models.study_set` and the selected model specifications under `models`; `pd.families`, `pd.matched_formats`, and `pd.results_dir`; `pl.primary.condition`, `pl.primary.fewshot_set`, `pl.primary.files`, `pl.correct_readouts`, `pl.batch_size`, `pl.gen_max_new_tokens`, and `pl.results_dir`; `e1.early_depth_max`; `analysis.window`, `analysis.gate_min_correct`, `analysis.bootstrap_resamples`, `analysis.bootstrap_key_template`, and `analysis.la_random_key_template`; `steering.k_grid`, `steering.gen_max_new_tokens`, `steering.stop_strings`, `steering.max_items`, `steering.batch_size`, `steering.bootstrap_resamples`, and `steering.results_dir`; and `manifests.e8_max_items`. Read H1/H2 and LA thresholds and the registered middle-depth window from `docs/analysis_spec.md` and the governing `docs/prereg/PREREG.md`. The post-hoc bootstrap counts and named stream templates below are frozen in this specification.

## A — LA calibration

For each model × format, use exactly the layer set that passed the Checkpoint H gate for the primary `max LA_en`. Use the primary LA formula and implementation.

### A0 — Gate

Recompute primary `LA_en(ℓ)` for the test queries. It must equal the stored primary LA curves within absolute tolerance `1e-5` at every layer. If any layer mismatches, write the mismatch table and stop A; B may continue.

### A1 — Direction geometry

For each layer, save the 5×5 cosine matrix of the centered directions `v_L`. Report `cos(v_vi, v_en)` beside the equal-angle reference `−1/(K−1) = −0.25`.

### A2 — Held-out Vietnamese baseline

Apply the identical `LA_L` formula, with the same `μ`, `v`, `c_native`, and `c_random`, to held-out Vietnamese validate-split prompts as queries, matched by format. For each `L ∈ {en, zh, fr, id}` and layer, report `LA_L_test(ℓ)`, `LA_L_vibase(ℓ)`, and corrected `LA_L(ℓ) = LA_L_test(ℓ) − LA_L_vibase(ℓ)`. Report the same observed and corrected quantities for `D_en = LA_en − (LA_fr + LA_id)/2`.

### A3 — Direction-refit uncertainty

Use `B = 200` draws with named stream `posthoc_A3|<model>|<format>`. In each draw, resample fit-split prompts with replacement within each language class for the matched format; refit `μ_L`, `μ̄`, `v_L`, and `c_native`, keeping the held-out validate set fixed and `c_random` fixed as in the primary analysis; jointly resample test concepts; and recompute max-over-layers `LA_en` with the Checkpoint H layer set and max rule, plus its corrected version. Report percentile 95% CIs beside the primary query-only CI.

### A4 — Descriptive comparison

For each model × format, report whether observed and corrected `max LA_en` clear the frozen H1 LA threshold. Label this comparison “descriptive; not a verdict”.

Write `reports/posthoc/A_geometry.csv`, `A_vibase_curves.csv`, `A_summary.csv`, and `A_la_calibration.md`. The Markdown report is factual and contains only numbers present in those CSVs.

## B — Token-count analysis

Use the existing `src/vilens/analysis/scores.py` definitions for `s`, `s1`, `s_plus`, and `sequence_sum`; do not reimplement them. `s_plus` is defined only for items with at least two content tokens; report its `n`.

### B0 — Gate

Recompute aggregation `s`: `M_L` for all five languages, `h1_q`, `h1_ratio`, `control_mean`, and `h2_band_ratio`. Compare with `E2-E5_rules.csv` within `1e-6`. If any comparison fails, stop B and report the mismatch.

### B1 — Rule table

For each model × format × aggregation, report concept-bootstrap CIs, with B and seed stream as primary, for the five-language `M_L`, `h1_q`, `h1_ratio`, `control_mean`, and `h2_band_ratio`. Apply the frozen lens-side H1/H2 criteria, then form the combined rule outcome using unchanged primary LA values. Include `lens_H1_pass`, `lens_H2_pass`, `combined_outcome_posthoc`, and `frozen_primary_outcome`. Reuse values already present in `E2-E5_rules.csv` and cite the source row; compute only missing values.

### B2 — Item-level token-count regression

For each aggregation, define `y(c,L)` as the mean over the registered middle-depth window (Holm family (a), read from config) of the item-level early-baseline-subtracted rise, using the primary `r_L` definition before averaging over concepts. Define `ntok(c,L)` as the content-token count for the model tokenizer and readout variant; categorize it as `{1, 2, 3, 4+}`.

For each language `L ∈ {en, zh, fr, id}` and descriptively for `vi`, fit `OLS y ~ ntok_cat + zipf_en`. On pooled `en, fr, id, zh` observations, fit model 1 `OLS y ~ C(lang, ref=en) + zipf_en` and model 2 `OLS y ~ C(lang, ref=en) + ntok_cat + zipf_en`. Report language coefficients from both models and their change. Use complete cases for `zipf_en` and report `n`. Compute concept-cluster bootstrap CIs with B = 1,000 and stream `posthoc_B2|<model>|<format>|<agg>`.

### B3 — Token-matched comparison

For each pair `(en, fr)`, `(en, id)`, and `(en, zh)`, retain concepts with equal English and comparison-language token counts. Stratify by `k = 1, 2, 3+`. For each stratum report `Q_k = mean(y_en − y_L)`, concept-bootstrap CI, and `n`; skip inference when `n < 30` and report `n`. Also report the n-weighted pooled `Q` across strata with CI. Run for all four aggregations.

Write `reports/posthoc/B_rules.csv`, `B_regression.csv`, `B_matched.csv`, and `B_token_count.md`. The Markdown report is factual and contains only numbers present in those CSVs.

## C — Other-language steering control

Use the same E8 translation-format items from `derived/e8_order.jsonl`, up to 300 per family, with no item or layer reselection. For each family use the stored E8 k=1 EN-rate peak layer from `reports/E8_rates.csv`, print it, and stop if it differs from Gemma 18, Qwen 24, or Llama 14. Keep E8 primary injection positions, greedy decoding, stopping strings and length, dtype, batch size, padding, and seeds.

Set `u_L = μ_L − μ_vi` from translation fit-split directions for `L ∈ {en, fr, zh, id}`. Run seven arms per family on up to 300 items: raw `k=1·u_L` for all four languages (English is replay); and norm-matched `k=1·u_L·‖u_en‖/‖u_L‖` for French, Chinese, and Indonesian. For every arm also compute the E8 continuous companion at the same position: log probability of the first content token of the L form minus that of the Vietnamese form.

### C0 — Trial gate

Run the English raw arm on the first 20 items per family. Generated strings and classes must exactly match stored E8 outputs for those items, the same layer, and k=1. On any mismatch, stop Job 2, save a mismatch table, and report; do not run the full control.

Reuse the A10/E8 classifier for `VI`, `EN`, `OTHER-LANG`, and `DAMAGE`. Add `TARGET_L`, using the same normalization and word-boundary prefix match against the concept's L form and alternatives; for Chinese use the no-space form. Apply precedence `VI > TARGET_L > EN > OTHER-LANG > DAMAGE`; in the English arm, `TARGET_L` is `EN`.

For French, flag items whose French form equals the English form or that are cognate-flagged. Report French rates for all items and the non-cognate subset.

For each family × arm report `n` and counts/rates for `VI`, `TARGET_L`, `EN`, `OTHER-LANG`, and `DAMAGE`, each with a concept-bootstrap 95% CI (B = 1,000; stream `posthoc_C|<family>|<arm>`); mean continuous Δ with CI; and the descriptive contrast of `TARGET_L` rate for French/Chinese/Indonesian arms (raw and norm-matched) minus the English-arm `EN` rate, with paired-bootstrap CI over the same items. Also report `‖u_L‖/‖u_en‖` per family.

Write `reports/posthoc/C_rates.csv`, `C_delta.csv`, `C_contrasts.csv`, `C_norms.csv`, `C_trial_gate.csv`, and `C_steer_control.md`. Save generated strings under `results/posthoc_c/`. The Markdown report is factual and contains only numbers present in those CSVs.

## Amendment 1 (2026-10-22, before any computation)

This human amendment resolves the input and classifier details below. It was recorded before analysis code or computation.

### A — Direction source and exactness gate

Rebuild `μ_L`, `μ̄`, `v_L`, `c_native`, and `c_random` for each family × format × layer from the stored matched P-D residuals under `results/pd/`, using the existing functions in `src/vilens/analysis/la.py` and the primary LA stage's exact fit/validate split, position/pooling, seeds, and random-direction stream. Import those functions; do not reimplement them. If the primary LA stage only exposes direction construction inside a larger function, a thin wrapper may call those same internals. Resolve test-query residuals exactly as the primary LA stage does through P-L's unit plan under OPS-22; report every path and residual shape in the preflight output. If a required test-query residual is unavailable, stop A only.

A0 requires the rebuilt primary `LA_en(ℓ)` to equal both `results/analysis/primary/family=<family>/la.parquet` and `reports/E2-E5_la_curves.csv` within absolute tolerance `1e-5` at every layer. On failure, write the mismatch table and stop A; B and C continue. For A2, the held-out Vietnamese baseline queries are the Vietnamese rows of the matched-format P-D validate split.

### C — Target forms and Chinese script descriptor

`TARGET_L` matches only the concept's form in `derived/target_forms.jsonl`: `fr/released`, `id/released`, and `zh/nospace`, with no alternatives. Apply A10's normalization and word-boundary prefix matching; English is likewise scored from its single primary form without alternatives. Vietnamese classification remains A10's `vi` plus `vi_alts`. Add `zh_script_any` as a descriptive binary column, not a class: it is true when the generated answer contains any CJK Unified Ideograph. Report its rate per arm alongside `TARGET_zh`.

The report `C_steer_control.md` must state: “TARGET_L is conservative: synonyms/inflections are scored OTHER-LANG or DAMAGE, as for EN in E8.”

## Amendment 2 (2026-10-22): C English-arm classification bug fix

target_language_class returned EN for every non-VI item in the English arm. The English arm must use the A10 class unchanged (VI/EN/OTHER-LANG/DAMAGE); TARGET_L for en ≡ A10 EN. Generated strings are unchanged; only derived classes, rates and contrasts are recomputed.
