# Vie-Lens — locked decisions (append-only)

Entries are append-only. Each has an ID, a UTC date, the decision, and who decided. Items under "Pending" are **not** decisions (AGENTS.md rule 27).

## Operational

### OPS-1 — 2026-09-29 — HF token source for jobs (decided by: human)
Jobs read `HF_TOKEN` from `keys/hf.txt` in this repo. `submit_job.sh` was changed from `/datastore/luannt/crossEMO/keys/hf.txt` to `"$PROJECT_DIR/keys/hf.txt"` in T01R3. Jobs run offline, so the token is only a precondition checked by `submit_job.sh`.

### OPS-2 — 2026-09-29 — Job environment (decided by: human)
`submit_job.sh` builds no environment. It activates the shared venv `/datastore/luannt/.cache/sb` and only checks that `requirements.txt` exists. `requirements.txt` therefore pins exactly what is installed in that venv. Changing an installed version still needs approval (AGENTS.md rule 9).

### OPS-3 — 2026-09-29 — Scope of the pytest gate (decided by: human)
AGENTS.md rule 45 applies to commits that change code or configuration (`src/`, `scripts/`, `job_*.py`, `tests/`, `configs/`, `requirements.txt`, `pytest.ini`). Documentation-, report- and manifest-only commits are exempt.

### OPS-4 — 2026-09-29 — pytest added to the shared venv (decided by: human)
`pytest` is installed into `/datastore/luannt/.cache/sb` via `requirements.txt`. The install must only add packages; no already-installed version may change.

### OPS-5 — 2026-09-29 — Tokenizer audits while D10 is open (decided by: human)
While `models.study_set` is `null`, X0 may load the tokenizers and `config.json` (never weights) of both candidate sets (`models.registered`, `models.base`) from the shared cache with `local_files_only=True`, on the login node. Tokenizer-only work may read test prompts: the rule-29 lock governs model forward passes and is enforced in `vilens.prompts.records_for_model`, which tokenizer audits do not call.

### OPS-6 — 2026-09-29 — Snapshot completeness criterion (decided by: human)
An index's `metadata.total_size` is not used as a completeness gate: upstream indexes can disagree with their own shards (Qwen3-4B-Base @ 906bfd4b: index 8,045,591,552 vs shards 8,044,982,000, which equal the Hub's LFS sizes). A snapshot is complete when every weight file resolves to a non-`.incomplete` blob named by its 64-hex sha256, and each safetensors file's size equals 8 + header length + the largest tensor end offset in its header, with every tensor the index assigns to that shard present in the header. Only headers are read; tensor data is never read.

### OPS-7 — 2026-09-29 — E1 lens-validity criterion (decided by: human)
The model computes its logits in bf16, whereas the analysis lens is fp32, so the two cannot agree to 1e-3 (T04a on tiny models: about 2e-3). E1 therefore gates on the **model-dtype lens path**: the model's own final norm and unembedding applied to the hooked block-N output must reproduce the model logits with max |Δ log-prob| < 1e-3 (expected exact) and 100% top-1 agreement. For the fp32 analysis lens, the max |Δ log-prob| and top-1 agreement against the model logits are reported, not gated. This supersedes the wording of E1 check 2 in `docs/experiments.md` and of AGENTS.md rule 36.

### OPS-8 — 2026-09-30 — Location of pre-registration v1.4 (decided by: human)
Pre-registration v1.4 (the analysis amendment A1–A12 with D1–D12, the effective analysis specification, and the pre-written abstracts) is committed in this repository under `docs/prereg/` and frozen by the git tag `prereg-v1.4` of this repository, created by the human. v1.1–v1.3 remain in the preparation repo at `data-v1.3.1`. `prereg.analysis_tag: prereg-v1.4` (set by the human) refers to this repository's tag. v1.4 adds two specifications not listed in the D1–D12 entries: the A10 scoring rule for translation prompts whose Russian source is shared across concepts (a match to any concept in the source group counts as Vietnamese; such items are flagged), and the OPS-7 E1 gate.

### OPS-9 — 2026-09-30 — E1 residual gate evaluation; A10 orthographic equivalence (decided by: human)
1. The E1 residual-decomposition gate (relative error < 1e-4) is evaluated two ways, and both must pass: (a) on the bf16 model, recomputing `(h_{ℓ−1} + a_ℓ) + m_ℓ` in the model dtype and in the model's summation order; (b) on a float32-weights run (`dtype_override=float32`), summing in float32. Reason: E1 job 1504 compared bf16 block outputs with an fp32 re-summation of bf16 parts, which has a floor of about 0.005 from two bf16 roundings, whatever the hook placement. E0 (job 1484) computed (a) and got exactly 0.
2. A10 answer matching applies the v1.2 Vietnamese orthographic equivalence (`vi_orth_key` from the preparation repo: modern tone placement for open oa/oe/uy rimes; final y→i after the listed onsets) to both the answer and every Vietnamese form, for the VI class only. Reason: v1.2 treats these spelling variants as equivalent. Decided before any test-item output was scored (only directions-split answers exist, from job 1504).

### OPS-10 — 2026-09-30 — FLORES+ rebuild route (decided by: human)
1. `data/build/01_download.py --only flores` cannot run in the pinned preparation clone: its `SOURCES.md` lists the ten FLORES+ parquet files, which are absent (gated, never committed), so `run_flores` stops with `FrozenSourceError`, and a successful run would rewrite the clone's tracked `SOURCES.md`. Instead, `scripts/x0_flores.py` downloads the `dev` split of vie_Latn, eng_Latn, cmn_Hans, fra_Latn and ind_Latn with the same call (`datasets.load_dataset(repo, language, split="dev", revision=5fec6c13f9e5a4db2f745d4ec0d7c9721ddc4f06, token=HF_TOKEN)`), maps and validates it with the preparation repo's own `map_flores_source_table` and `validate_flores_alignment` (imported unmodified from the pinned clone), and writes `data/external/flores_plus/dev_<code>.parquet`. The preparation repo's `build_flores_directions.py` then runs unchanged. The gate is the SHA-256 of `directions_flores.jsonl` (rule 24); the parquet hashes against `SOURCES.md` are reported only, because they depend on the pyarrow writer version.
2. For this login-node download only, `HF_HUB_CACHE=/datastore/luannt/.cache/huggingface/hub` and `HF_DATASETS_CACHE=/datastore/luannt/.cache/huggingface/datasets`, so that no data enters the shared model cache (rule 23). All other rule-3 variables are unchanged, and model loading still uses the shared cache.

### OPS-11 — 2026-09-30 — Provenance capture and resume key; E1 rerun (decided by: human)
1. A run captures its git state once, at process start (before preflight): `git_commit`, `git_dirty`, and `code_tree` = the git object ids at that commit of `src`, `configs`, `derived` and every `job_*.py`, with `code_tree_sha256` = SHA-256 of that mapping serialized as sorted JSON. Every sidecar of the run records these captured values; nothing reads `HEAD` again during the run. Reason: E1 job 1512 sidecars recorded two commits for one run, because a docs-only commit landed while the job ran (T08b, E1-V03).
2. The resume match (rule 18) compares `code_tree_sha256` in place of `git_commit`; all other matched fields are unchanged. A docs-only commit therefore does not invalidate completed units, while any change to the code, configs or derived manifests still does. `git_commit` stays recorded for audit.
3. A sidecar records every model load that contributed to its unit (`model_loads`: model id, revision, dtype, `dtype_override`).
4. E1 is rerun once with these fixes into `results/e1_r2/`. Job 1512's outputs stay in `results/e1/` as superseded, and the rerun must reproduce their gate values.

### OPS-12 — 2026-09-30 — P-D inputs and stored activations (decided by: human)
1. Matched directions: all 1,320 `directions_matched` records (the D12 exclusion lapses with `test_items_unlocked: true`, as v1.4 D12 states). `locks.pretag_filter` implements this: it excludes the D12 records only while the lock is closed (`analysis_tag` null or `test_items_unlocked` false). T10 attempt 1 found that it excluded them unconditionally; this was fixed in T10 attempt 2 and did not affect E0/E1, which ran with the lock closed. Prompt-only forward, byte-exact prompt, tokenizer-default special tokens, no template. Stored: block outputs `h_ℓ`, ℓ = 0..N, at the last prompt token (the final `:`), float32.
2. FLORES+: all 4,985 records of `directions_flores.jsonl` (997 ids × 5 languages, fit and validate). Input is the `sentence` string byte-exact, with tokenizer-default special tokens, no template, no added text and no truncation. Stored per record, float32: (a) `h_ℓ` at the last sentence token; (b) the mean of `h_ℓ` over the sentence tokens, excluding tokenizer-added special tokens (BOS) and padding, accumulated in float32.
3. Units: one per (family, source, format) for matched (`repetition`, `translation`) and one per (family, `flores`). Arrays go to `.npy` (written atomically before the parquet); the parquet index holds ids and counts only: `row`, `concept_id` or `sentence_id`, `lang`, `format`, `split`, `n_tokens`, `n_special`. Never sentence text.
4. Batching: `inference.batch_size[family]`, records in stable key order (matched: `(format, lang, concept_id)`; FLORES: `(lang, sentence_id)`), right padding with an attention mask; the positions read are taken from the mask, never from padded positions.
5. A non-finite value in any stored array fails the unit (it is not written) and the job exits non-zero after the summary.

### OPS-13 — 2026-10-01 — P-L primary item set, units and trial (decided by: human)
1. Primary P-L (condition diac, few-shot set 1) covers every record of `repetition_diac_set1` (1,658), `translation_diac_set1` (1,647) and `cloze_diac_set1` (41) per family: 3,346 prompts.
2. Readouts per prompt, each teacher-forced after the unchanged prompt: correct targets vi, en, fr, id (released), zh (nospace, primary; A3), zh (released, R8), vi (nodiac, A12), plus ru (released) on translation prompts only. Distractors (A1): the concept's row in `derived/distractors.jsonl` for each of its 7 combos (vi, en, fr, id, zh-released, zh-nospace, vi-nodiac); the zh-released distractor is scored so that R8 can use Δ. M1-extension records have no distractors (the manifest pool is the 1,535 main concepts) and get correct targets only; they are used in E2/E3 only (rule 31, as clarified in T11): the P-L item index and generations tables carry the `m1_extension` flag (lens rows keep the rule-38 columns and join to it by `concept_id`), so later analyses can filter them. The ru target string is `target_string(concept, "ru", "released")` (= " " + ru), computed with the same function as `derived/target_forms.jsonl`, which has no ru rows.
3. Sequences per family: repetition 1,535 × 14 + 123 × 7 = 22,351; translation 1,524 × 15 + 123 × 8 = 23,844; cloze 34 × 14 + 7 × 7 = 525; total 46,720 (plan §4.2 gave 45,145 for 6 distractors and did not count the extension without distractors).
4. Also per prompt: A4b along-path rows (vi correct sequence; the first content token of the en, zh-nospace, fr, id forms of the concept and of its distractors, where present); answer-position top-20 per layer; `h_ℓ`, attention and MLP outputs at the last prompt token (float32); greedy answer (max 8 new tokens, truncated at "\n" or " -"). The A10 classes are computed in analysis, not in the job.
5. Units: one per (family, pass `pl`, condition, fewshot_set, format, shard), with shards of `pl.shard_prompts` prompts in stable record order; resume is decided before any model call (OPS-11).
6. Before any test item runs, one trial job on the directions split (the 50 E0 concepts' vi records, both formats; distractors from `derived/e0_distractors.jsonl`, where present) checks the full machinery, rerun reproducibility, equivalence with E0 and throughput, on profile `large`.

### OPS-15 — 2026-10-05 — Shared model cache moved (decided by: human)
The shared Hugging Face model cache moved from `/shared/h200node01/models` to `/datastore/shared/models`. `HF_HUB_CACHE`, `env_guard`, `submit_job.sh`, the config and AGENTS.md rules 2, 3, 4 and 20 now name the new path; the old path is rejected. The pinned revisions are unchanged and were verified complete at the new path before any further run. Jobs up to and including P-L primary (jobs 1591 and 1624) and P-D (job 1562) read the models from the old path; their provenance is unchanged.

### OPS-14 — 2026-10-02 — E2–E5 analysis choices and Checkpoint H (decided by: human)
Decided after reviewing `docs/analysis_spec.md` (T13a, `db5ee40`) and the A6 gate on P-D (non-test) data, before any test-item result was read.
1. Layers: every `max_ℓ` is over block outputs ℓ = 1..N (PREREG Effective §5.2); ℓ = 0 is excluded.
2. H2 band: `M_L = max_ℓ rise_L` for L ∈ {vi, en, zh, fr, id}. The band holds iff `min_L M_L > 0` and `max_L M_L / min_L M_L ≤ 1.5`.
3. H1 rise criterion: `Q_H1 = M_en − 2·mean(M_fr, M_id)`; it holds iff `Q_H1 ≥ 0`. The ratio `M_en / mean(M_fr, M_id)` is reported when its denominator is > 0.
4. LA: `h̃ = h − μ̄` (μ̄ = mean of the five fit-split class means, per family × format × layer); `v_L = μ_L − μ̄`. `LA_L(c,ℓ) = (cos(h̃, v_L) − c_rand(ℓ)) / (c_nat,L(ℓ) − c_rand(ℓ))`, and `LA_L(ℓ)` is its mean over query concepts. `c_nat,L(ℓ)` = mean cosine over the validate prompts of language L. `c_rand(ℓ)` = mean cosine of the centered Vietnamese query activations with 1,000 seeded unit Gaussian directions, drawn independently per layer with stream key `la_random|<family>|<format>|<layer>` under the `derived/seeds.json` scheme. If `c_nat,L(ℓ) − c_rand(ℓ) ≤ 0` for any L, LA at that layer is undefined, and the layer is flagged and treated as a failed layer.
5. LA query prompts: all main test prompts of the matching format (repetition 1,535; translation 1,524). Cloze is descriptive and uses the repetition directions.
6. Gate and failed layers: a validate prompt is correct iff `argmax_L cos(h̃, v_L)` over the five languages is its language; a layer passes iff ≥ 124 of 130. Failed (and undefined) layers are excluded from every `max_ℓ LA`, from the `D_en` scalar and from the `D_zh` window, and are flagged. The maximum over all layers is reported as a sensitivity, with a statement of whether including the failed layers would change any rule outcome. Only if no layer passes for a family × format is LA "not evaluable" there; its H1/H2 outcome is then "inconclusive".
7. `D_en`: the curve with pointwise CIs; the scalar is the mean over passing layers with 0.25 ≤ ℓ/N ≤ 0.75.
8. `L_concept` (frozen, A2): `p_L(ℓ) = exp(mean_c s(c,L,ℓ))`; anchor `p_vi(N)`; readouts {vi, en, zh, fr, id}; thresholds 0.10 (primary), 0.05 and 0.20.
9. Verdicts: the rules are applied per format (repetition, translation; cloze excluded). A model supports H1 (or H2) only if both formats meet that rule; otherwise it is "inconclusive", with the per-format pattern stated (protocol §7.5).
10. Holm family (a): the T13a proposal (test of `M_L > 0`) is degenerate, because `rise_L` averages exactly 0 over `ℓ_early`, so `M_L ≥ 0` in every draw. Instead, per format and per model × L ∈ {vi, en, zh, fr, id}: `W_L` = mean of `rise_L(ℓ)` over blocks with 0.25 ≤ ℓ/N ≤ 0.75 (the A11 window); H0: `W_L ≤ 0`; `p = (1 + #{b : W_L^(b) ≤ 0}) / (1 + B)`; Holm over the 15 tests within each format. `M_L` remains the decision-rule quantity, reported with its CI.
11. Bootstrap: B = 1,000, 95% percentile CIs. One concept-index draw per (item set, model, format), key `bootstrap|<item_set>|<model>|<format>` under the `derived/seeds.json` scheme, shared by all languages and quantities on that item set. Item sets:
    - `cf729`: cognate-free; 729 repetition / 721 translation;
    - `main`: main concepts with a prompt in that format; 1,535 / 1,524;
    - `m1_main`: M1-eligible main;
    - `m1_all`: M1-eligible main + extension; descriptive.

    Only test (query) concepts are resampled: the fitted directions, μ̄, `c_nat` and `c_rand` stay fixed, and reports state that the CIs exclude direction-estimation uncertainty. A statistic undefined in a draw (for example, no crossing) is reported with its valid-draw count, and its CI is taken over the valid draws.
12. Landmarks: primary on `cf729` (the rise-rule items); `main` is the R9 sensitivity. On ties, take the earliest layer. If no layer after `L_peak` has `rise_vi > rise_pivot`, `L_cross` = NA ("no crossing") and pivot width = NA. Pivot width uses `L_concept` at 0.10.
13. C1 (descriptive; no rule, no Holm), per model × format (cloze descriptive):
    - **Instrument effect:** `L_concept^M2 − L_concept^M1` (in blocks and in ℓ/N) on `m1_main`. `L_concept^M1` uses `p_L^M1(ℓ) = mean_c P_M1(c,L,ℓ)` with anchor `p_vi^M1(N)` and the same thresholds.
    - **Selection effect:** `L_concept^M2(m1_main) − L_concept^M2(main)`, paired on the `main` draw: the subset is the drawn concepts that are M1-eligible.
    - **Extension:** the same instrument comparison on `m1_all`, reported as a separate descriptive line. No rise-based landmark is computed on extension items, which have no distractors (OPS-13).
14. E2 token sets: epfl-dlab `process_tokens`. Every non-empty character prefix of the target, bare and with the tokenizer's word-start marker (`▁` Gemma; `Ġ` Llama, Qwen), deduplicated. For zh (and ru, descriptive) add the token of the first UTF-8 byte of the first character, resolved through the tokenizer's own vocabulary: SentencePiece byte fallback `<0xHH>` for Gemma, the byte-level BPE byte-to-unicode symbol for Llama and Qwen. If it is absent, nothing is added and the item is counted. M1 readouts are {vi, en, zh no-space source form, fr, id}; `P_M1` is the summed fp32 full-vocabulary softmax at the answer position.
15. FLORES transfer pooling: `last` primary; `mean` reported.
16. H3 `D_zh` (E6, after Checkpoint H): mean over passing layers with 0.25 ≤ ℓ/N ≤ 0.75; stratified concept bootstrap.
17. A4: rule outcomes and `L_cross` are also computed with `s¹`. If the verdict or `L_cross` differs between `s` and `s¹`, both are reported.
18. Checkpoint H: the agent writes `reports/adjudication_draft.md`. The human finalises it as `reports/adjudication.md` and commits it (rule 30).

### OPS-16 — 2026-10-10 — Post-freeze engineering fixes; no computed number changed (decided by: human)
After the frozen analysis commit `42c973c`: (1) E2 job 1831 failed its trial check before any primary unit because a token set was empty; root cause a: Llama and Qwen byte-level BPE vocabulary entries use byte-to-Unicode symbols, so raw Unicode target prefixes did not match. The fix maps UTF-8 prefix bytes through the tokenizer's byte-to-Unicode table for Llama and Qwen; SentencePiece matching remains unchanged. This implements OPS-14-14 as written. Every trial and primary M1 item now has a non-empty token set. (2) The first-family Part C run (`--stages core`) ran 91 h 14 m and was killed (signal 15) with no output; no number from it was seen. The hot paths were rewritten (column-projected reads, vectorized reductions, array-based bootstrap with the frozen keys and draw sequence). On synthetic and trial (non-test) data, the 32-file equivalence table passed for every output of the new code against the `42c973c` output (float |Δ| ≤ 1e-9, max observed |Δ| = 0). No formula, item set, threshold, seed or bootstrap draw changed. Logs of job 1831 and of the killed run are kept.

The storage repair addressed a page-cache stall in `libarrow.so.2500` with a byte-identical direct-I/O copy matching the RECORD SHA-256 `1Ihf3ep1meib_i94XkMIt3Va3YTlfpo_9PPlASQcopI`; no package change was made.

The primary-shape benchmark (T13c 2.5) was stopped by the human because it loaded the shared login node; the primary analysis instead runs as a Slurm job through job_analyze_core.py, a wrapper that changes no computation.

### OPS-17 — 2026-10-11 — E2 consistency gate redefined (decided by: human)
E2 job 2632 failed its trial check (max |Δ| 0.2535 > 1e-4) before any primary unit. Cause: E2 reads the residual stored from P-L's prompt-only forward (batch 32), while P-L lens_logprob comes from each teacher-forced prompt+target forward (batch 64); bf16 batch-shape differences give trial |Δ| median ≈ 0.018, p95 ≈ 0.091, max 0.25. Token ids, layer indexing and the lens code were verified identical. The exact gate is now against P-L answer_topk from the same prompt-only forward (|Δ| ≤ 1e-4); the cross-forward comparison is a sanity gate (|Δ| ≤ 1.0) whose distribution is reported. No analysis formula, item set, threshold or seed changed; E2 had produced no test output.

### OPS-18 — 2026-10-11 — E2 gate tolerances (decided by: human)
E2 job 2666 failed its trial gates: Qwen Gate A max |Δ| = 2.9e-4 at log-prob −89.21 (layer 0; relative 3.2e-6, fp32 reduction order; Llama max 9.2e-5), and Qwen Gate B max 1.20 (median 0.027, p99 0.29; bf16 cross-forward noise). Gate A now uses atol 1e-4 + rtol 1e-5 (isclose). Gate B is report-only, because Gate A already verifies prompt-row and layer alignment exactly. No analysis formula, item set, threshold or seed changed; E2 had produced no test output.

### OPS-19 — 2026-10-11 — E2 Gate A redefined as absolute tolerance with a discrimination control (decided by: human)
E2 job 2709 failed trial Gate A (OPS-18 isclose) on 106 of 70,000 Gemma matches (max |Δ| 7.3e-4; −6.17694 vs −6.17661 at layer 2). fp32 differences scale with logit magnitude, not |log-prob|; observed maxima were Llama 9.2e-5, Qwen 2.9e-4, Gemma 7.3e-4. Gate A now passes iff max |Δ| ≤ 1e-2. Its power is verified on trial data by a negative control (prompt rows cyclically shifted by one, layers ≥ 1), which must give a median |Δ| ≥ 0.1. Gate B stays report-only. No analysis formula, item set, threshold or seed changed; E2 had produced no test output.

### OPS-20 — 2026-10-11 — E2 primary unit lookup for cloze (decided by: human)
E2 job 2715 passed all trial gates and wrote Llama primary repetition and translation (46,980 rows), then failed because it looked for cloze P-L units under the wrong file name (cloze has no few-shot set; P-L names it fewshot_set=none). E2 now resolves units with P-L's own unit plan, and its preflight checks that every expected unit exists. Job 2715's partial outputs are preserved in results/analysis/m1/primary_job2715_partial/; the rerun's Llama repetition and translation values must equal them (max |Δ| ≤ 1e-6). No analysis formula, item set, threshold or seed changed.

### OPS-21 — 2026-10-12 — Analysis freeze guard and job thread caps (decided by: human)
Analysis job 2779 stopped in 16 s, before reading any data, because the Part C guard compared the HEAD commit subject with the Part A freeze commit. Later recorded fix commits (OPS-16 to OPS-20) and docs commits made that check fail. The guard now requires the frozen commit 42c973c to be an ancestor of HEAD and the code tree to be clean, and it records both the frozen and the executed commit. job_analyze_core.py fixes all numeric-library thread caps at 2, as in the OPS-16 equivalence runs. No analysis formula, item set, threshold or seed changed.

### OPS-22 — 2026-10-12 — Analysis input lookup via the P-L unit plan; whole-run input check (decided by: human)
Analysis job 2782 failed after 40 s in llama/core: no Vietnamese P-L residual queries were found for primary repetition, because the primary residual index stores an empty `lang` field even though its source prompts are Vietnamese, while the LA query filter required `lang == "vi"`. All analysis inputs now resolve through P-L's own unit plan, and a check_inputs stage verifies every input and the reference counts for all families and stages before any job runs. No analysis formula, item set, threshold or seed changed; no statistic had been computed.

### OPS-23 — 2026-10-12 — C1 stage fix (decided by: human)
Analysis job 2783 completed core and competence for all families at f47cdd1, with all reference facts MATCH, then failed at llama/c1 with NameError (`concept_layer` undefined; this missing import was present before the OPS-16 rewrite). C1 was not covered by the OPS-16 equivalence runs; Checkpoint H was not represented in the 32-file equivalence table. The fix imports `concept_layer` from `vilens.analysis.landmarks`; the primary C1 calculation is unchanged. C1 ran end to end on stored trial P-L and E2 outputs (36 rows per family), and the Checkpoint-H rule-table builder completed on trial core summaries (6 rule rows and 3 family rows). The full Checkpoint-H collector is primary-only, and frozen code does not support either stage on trial, so no frozen trial-output comparison was available. Core and competence outputs from job 2783 are kept; no function used by core or competence changed. No analysis formula, item set, threshold or seed changed.

### OPS-24 — 2026-10-12 — Checkpoint H stage fix (decided by: human)
Analysis job 2788 completed C1 for all families, then failed in checkpoint_h with KeyError 'metric' (`rise.parquet`; its selection predicate returned a boolean Series while `_filtered_parquet_rows` expects a filtered table). The fix returns filtered rise rows, adds the missing import for the existing Holm adjuster, and reads E2 Gate A fields using the OPS-19 summary schema; no computed quantity changes. The full stage was tested end to end on a fixture with the production output schemas and on trial data. Checkpoint H uses concept bootstrapping and NumPy means/percentiles, so the primary run must use a Slurm job. Core, competence and C1 outputs are kept. No analysis formula, item set, threshold or seed changed.

### OPS-25 — 2026-10-13 — Checkpoint H tables without figures (decided by: human)
Job 3017 wrote the Checkpoint H tables, then failed while drawing figures because matplotlib is not installed in the shared venv. Figures are now a separate stage, run after a human-approved install. checkpoint_h also reports the OPS-14 item 6 all-layer LA sensitivity and the argmax layer, with gate status, for every maximum. No computed quantity, formula, item set, threshold or seed changed.

### OPS-26 — 2026-10-13 — Checkpoint H adjudication (decided by: human)
Verdicts (OPS-14-9; cf729, s; s¹ identical): Qwen3-4B-Base, gemma-3-4b-pt and Llama-3.2-3B are all inconclusive (gemma-3-4b-pt: repetition inconclusive, translation H1). Abstract Version C is selected. Brackets B1–B4 are filled from reports/adjudication_draft.md (commit 537acbc). All text outside the brackets is kept verbatim, including "The switch to Vietnamese output occurs late"; the B4 fill states that under s only Llama 3.2 repetition has a crossing, and reports the s¹ crossings (OPS-14-17). B5–B7 stay "[pending E8]"/"[pending E6]" in reports/adjudication.md permanently and are filled only in the paper, because rule 30 freezes that file before E6–E8. Written before any E6, E7 or E8 analysis.

### OPS-27 — 2026-10-13 — E8 steering specification (decided by: human)
Fills the points A7 leaves open. Decided after Checkpoint H (ecc7886) and before any E8 run.
1. Random control: per family × layer, one vector g ~ N(0, I_d) drawn from stream `steer_random|<family>|<layer>` (seed 20260925), rescaled to ‖u_ℓ‖ and applied at k = 1 only; all items at that layer use the same vector. Settings per layer: k ∈ {0.5, 1, 2} and random (4 settings).
2. Steering vector: u_ℓ = μ_en^ℓ − μ_vi^ℓ, the class means of fp32 block outputs at the last prompt token over the P-D translation-format fit-split prompts (repetition-format fit split for the repetition arm). k·u_ℓ, cast to the model dtype, is added to block ℓ's output (ℓ = 1..N) at the last prompt position and at every generated or teacher-forced target position, and nowhere else.
3. Generation: greedy; stop at "\n", " -" or 8 new tokens; answers scored with the A10 scorer (vi_alts and shared-Russian-source rules). Batched generation is allowed only if, on the trial, an unhooked batched run reproduces unbatched greedy output exactly.
4. Continuous companion: Δ = log P(first content token of the en target) − log P(first content token of the vi target), from the fp32 log-softmax of the model's own output logits at the answer position under steering. When the first target token is whitespace-only, the target is teacher-forced up to its first content token, with steering at those positions.
5. Flip rate(ℓ, setting) = share of items classed EN. Flip peak = argmax over ℓ of the k = 1 flip rate (earliest layer on ties), reported in blocks and ℓ/N with a bootstrap 95% CI over concepts (B = 1,000; key `bootstrap|e8|<family>|translation`; valid-draw count reported). The coincidence test with L_cross is reported as "not applicable": L_cross is NA in every translation cell under s and s¹ (OPS-26).
6. DAMAGE and OTHER-LANG rates are reported next to the flip rate for every layer × setting. Descriptive only: no cutoff and no exclusion. Only EN counts as a flip.
7. Repetition arm (secondary): the same selected concepts' repetition set-1 prompts, repetition-format u_ℓ, the same 4 settings; Δ only, no generation.
8. Unsteered baseline: one greedy generation and Δ per item without any hook, for reference.
9. Trial before any test item: directions-split validate prompts with a vi target (translation and repetition), all layers, 4 settings plus baseline, profile normal. Gates: hooked k = 0 output identical to unhooked output; random-vector norm equal to ‖u_ℓ‖; expected rows; finite values. Throughput and peak memory are measured, and the primary run is projected.
10. Items: competent translation set-1 main concepts (A10 class VI), selected by `e8_select` with `derived/e8_order.jsonl`; n = 300 per family. Outputs: long-format parquet under results/ps/ (trial: results/ps_trial/) with provenance sidecars, and reports/E8.md. Stop at the E8 checkpoint.

### OPS-28 — 2026-10-13 — E6 (H3, exploratory) specification (decided by: human)
Fills the points PREREG v1.4 (A8, A11, §7.1–7.4) and OPS-14 leave open for E6. Decided after the E8 checkpoint and before any E6 quantity was computed or any stratum-grouped outcome was read.
1. Items. D_zh: main test concepts with stratum sino (481) or nonsino (706); ambiguous, other_loan, M1-extension and cloze records are excluded. §7.1 model and matching: the complete-case subset (sino 469, nonsino 688).
2. Per-concept §7.1 response: r(c,L,ℓ,f) = Δ(c,L,ℓ,f) − mean_{ℓ'∈ℓ_early} Δ(c,L,ℓ',f), with Δ the A1 matched-distractor contrast on metric s (zh no-space target, A3), ℓ_early = blocks with ℓ/N ≤ 0.15 excluding ℓ = 0, computed within format f. Its mean over concepts equals rise_L(ℓ). L ∈ {vi, en, zh, fr, id}; layers ℓ = 1..N; depth = ℓ/N. The A6 gate does not apply to this lens quantity.
3. §7.1 fit, per family, repetition and translation pooled: fixed part `C(language, Treatment('en')) * cr(depth, df=5) + C(stratum, Treatment('nonsino')) * C(language, Treatment('en')) + C(task_format) + zipf_en + n_tokens + n_syllables + concreteness`; random intercept per concept (groups = concept); REML; statsmodels 0.15 MixedLM. task_format enters as a fixed effect from the start: with two levels its variance cannot be estimated, and a crossed random effect requires a single-group fit that is infeasible at ~400k rows; this applies the §7.1 singular fallback up front. n_tokens = the number of content tokens (is_content) of the scored correct target for that family × format × language × concept, from the P-L lens rows.
4. H3 model instrument (Holm family (b)): the coefficient of stratum[sino]:language[zh], i.e. (sino − nonsino difference in rise_zh) − (the same difference in rise_en). The zh-specific stratum effect (β_sino + β_sino:zh) is reported descriptively.
5. D_zh: for each format, the mean over passing layers with 0.25 ≤ ℓ/N ≤ 0.75 (OPS-14-6, -16) of [mean over sino concepts of LA_zh − mean over nonsino concepts of LA_zh]. The model-level D_zh used by the H3 rule and Holm (b) is the equal-weight mean of the repetition and translation values; format values are descriptive.
6. Inference: concept bootstrap, B = 1,000, stratified by stratum, 95% percentile CIs. Keys: `bootstrap|h3|<model>|pooled` (D_zh items) and `bootstrap|h3cc|<model>|pooled` (§7.1 complete cases); each is one draw per model, shared by both formats. A concept drawn k times enters as k distinct groups. Each bootstrap §7.1 refit is warm-started from the full-sample fit; non-converged draws are counted and excluded (valid-draw count reported). Holm (b) p-values are two-sided bootstrap: p = min(1, 2·(1 + min(#{θ_b ≤ 0}, #{θ_b ≥ 0})) / (1 + B)). Holm runs over the 6 tests (3 models × 2 instruments). The MixedLM Wald CI of the term is reported beside the bootstrap CI.
7. H3 rule (unchanged): Qwen D_zh > 0 with CI excluding 0; Gemma and Llama CIs include 0. All E6 results are labelled exploratory.
8. Matched subsample: one set for all models, built from covariates only and committed (concept ids only) before any E6 outcome is read. Covariates: zipf_en, n_syllables, concreteness, and the mean of ntok_gemma_vi, ntok_qwen_vi, ntok_llama_vi, standardized by their pooled SD over the complete-case sino + nonsino set. Each sino concept, in seeded random order (stream `e6_match` under the derived/seeds.json scheme, seed 20260925), is matched to the nearest unmatched nonsino concept by Euclidean distance on the standardized covariates, and is accepted only if every covariate differs by ≤ 0.2 SD. No replacement. Balance is reported as SMDs only.
9. Matched estimates: both instruments are recomputed on the matched set, resampling pairs (key `bootstrap|h3m|<model>|pooled`, B = 1,000). Each estimate is classed '+' (CI > 0), '−' (CI < 0) or '0'. H3 is "unresolved" if, for any model, either instrument's class differs between the full and matched sets.
10. Sensitivities (descriptive; no Holm), on:
    - zipf_vi, and separately zipf_zh, in place of zipf_en (§7.1 only);
    - nonsino replaced by native_strict concepts with stratum ≠ sino;
    - each v1.2 subset (bt_pass_strict_v1, external_attested, all three NLLB flags, min_surface_dist ≥ 0.60);
    - R11 (the six card-flagged concept_ids excluded).
    D_zh gets its bootstrap CI; the §7.1 term gets its Wald CI only.
11. Compute: scripts/analyze_e6.py, run through the Slurm wrapper job_analyze_e6.py (profile normal; parallel workers ≤ the slice's CPUs; resume-safe bootstrap chunks). A synthetic-data timing job precedes the primary run. If the projected primary wall time exceeds 48 h, stop and ask. Outputs go to results/analysis/primary/e6/ and reports/E6.md, with summary CSVs.

### OPS-29 — 2026-10-14 — E6 MixedLM fit validity and fallback (decided by: human)
Decided after synthetic timing job 3280 (warm-started refits converged 17/20 Gemma, 19/20 Qwen, 8/20 Llama on synthetic data) and before any E6 outcome was read. No estimand, item set, formula, threshold, key or seed changes.
1. A §7.1 fit is valid iff the optimizer reports convergence, every fixed-effect estimate is finite, and the stratum[sino]:language[zh] estimate and its standard error are finite. A random-intercept variance estimated at the boundary (0) is valid; such fits are counted and reported separately.
2. Each fit (full sample, bootstrap draw, matched set, sensitivity) tries, in order: warm-started lbfgs; cold-started lbfgs; bfgs; powell. Each try uses `maxiter` from the config. The first valid fit is kept; the method used is recorded per fit. Warm starts use the full-sample fit of the same set.
3. If a full-sample fit (full, matched or sensitivity set) is not valid after all tries, that cell is reported "not estimable", and no bootstrap is run for it.
4. Valid-draw gate: each family × set (full, matched) §7.1 bootstrap needs ≥ 950 valid of 1,000 draws. Below that, the job still completes and writes every result; the report flags the cell, and the human decides before Holm (b) is interpreted. Bootstrap CIs and p-values use the valid draws, with their count reported.
5. Synthetic validation before the primary run: the synthetic generator plants a concept random intercept and a concept × language component, with the SDs stated in the config. In a 100-draw warm-started bootstrap per family, ≥ 99 draws must be valid.

### OPS-30 — 2026-10-14 — E6 synthetic recovery check before the primary run (decided by: human)
Job 3302 passed the OPS-29 validity gate, but the concept random-intercept variance was estimated at the boundary in 100/100 Qwen and about half of the Gemma and Llama synthetic refits, although a concept SD of 1.0 was planted. Before any E6 outcome is read, one synthetic recovery run per family (production shapes; OPS-29 SDs; a planted stratum[sino]:language[zh] coefficient of +0.5; other planted fixed effects stated in the config) must show:
1. the full fit is valid (OPS-29-1);
2. the fit's group count equals the number of synthetic concepts, and every group has 5 × N × 2 rows;
3. the estimated concept random-intercept SD lies within [0.5, 1.5] × the planted concept SD;
4. the planted stratum[sino]:language[zh] coefficient is recovered within 3 Wald SEs, with |estimate − 0.5| < 0.1.
If any check fails for any family, the primary run is not requested; the failure is reported and the human decides. No estimand, item set, formula, threshold, key or seed changes.

### OPS-31 — 2026-10-14 — E6 MixedLM boundary handling (decided by: human)
Recovery job 3326: Qwen's full synthetic fit was valid under OPS-29-1 but estimated the concept random-intercept SD as 0 (planted 1.0; Gemma 1.09 and Llama 1.10 recovered). In job 3302, boundary estimates also occurred in about half of the Gemma and Llama refits. An optimizer that reports convergence at the variance boundary may have stopped falsely; the maximum-likelihood estimate is the valid fit with the highest REML log-likelihood. This amends OPS-29-2 only. No estimand, item set, formula, threshold, key or seed changes.
1. Moment start. The concept-variance start value is the one-way ANOVA (method-of-moments) estimate computed on residuals from an OLS fit of the same fixed part: max(1e-4, between-concept variance of concept-mean residuals − residual variance / rows per concept). Method `lbfgs_mom` = lbfgs from this start, with the OLS fixed effects as start. The chain becomes: lbfgs (warm, where a warm start exists) → lbfgs_mom → lbfgs_cold → bfgs → powell.
2. Boundary rule. If the first valid fit has the concept variance at the boundary, every remaining method in the chain is also run, and the valid fit with the highest REML log-likelihood is kept (ties within 1e-6: the earlier method). Each kept fit records its log-likelihood, its method, whether the boundary rule ran, and the log-likelihood of the first valid fit.
3. OPS-30 is re-run with a bootstrap part. Per family, the full recovery fit plus 20 warm-started refits, each under 1–2 above. The OPS-30 checks 1–4 apply to the full fit, and at least 19 of 20 refits must be valid with a concept SD within [0.5, 1.5] × planted. The primary run is requested only if all three families pass.

### OPS-32 — 2026-10-14 — E6 primary provenance fix (decided by: human)
Primary job 3360 failed after 55 s, at the first D_zh chunk save, because the provenance code-tree capture did not include the E6 entrypoint (scripts/analyze_e6.py). Under rule 28 this was an engineering failure: capture_run_git recorded the src/configs/derived trees and top-level job scripts but omitted nested scripts/*.py, while the E6 chunk store supplied scripts/analyze_e6.py as its entrypoint. The fix (commit b408869) changes no computed quantity, formula, item set, threshold, key or seed. Job 3360's logs are kept, and they contain no E6 statistic (Part A3). The preflight now constructs a provenance record for every E6 unit type, and an end-to-end synthetic smoke test exercises every primary stage and writer. The primary run is resubmitted once, after the human's approval.

### OPS-33 — 2026-10-14 — E6 §7.1 row grid with formats missing per concept (decided by: human)
Primary job 3423 completed D_zh, then stopped at the §7.1 row-grid check (Gemma observed 391,850, expected 393,380). 9 complete-case concepts (0 sino, 9 nonsino) have no translation prompt (no Russian form), so they have repetition rows only. Decision, the literal reading of OPS-28-1 and §7.1: these concepts stay in the §7.1 model with the rows they have. "Complete case" refers to the covariates, and the model pools the rows that exist. The expected grid is Σ_format (complete-case concepts with a prompt in that format) × 5 languages × N layers. MixedLM groups may hold 5 × N or 5 × N × 2 rows. Bootstrap draws resample concepts with all of their rows. No estimand, formula, threshold, key or seed changes. Also recorded here: commit b408869 fixed a duplicate `pair_id` merge in the matched-set D_zh path, found by the OPS-32 smoke test before that path had ever run on primary data; no reported number was produced by the old code.

### OPS-34 — 2026-10-16 — E6 closeout checks (decided by: human)
Decided after primary E6 job 3527 completed. The E6 results stay as that job produced them; these checks confirm them or stop for the human.
1. Estimability. Per family, the §7.1 fixed-effect design (the full set, the matched set and each sensitivity set; covariates only, no outcome) is checked for rank. The null-space columns are reported. For the stratum[sino]:language[zh] term and for β_sino + β_sino:zh, estimability is checked: the contrast vector must be orthogonal to the design null space, within 1e-8 relative. If either is not estimable in any fit, that estimate is reported "not identified", and the human decides before E6 is closed.
2. Moment start. OPS-31-1 could not run on the full data, because the OPS-33 groups are unequal. A generalized one-way ANOVA start for unequal group sizes (σ²_b = (MSB − MSW)/n₀, with n₀ = (N − Σnᵢ²/N)/(k − 1), floored at 1e-4) is fitted with lbfgs on every full-sample fit of job 3527 (full, matched and the 24 sensitivity fits). Its REML log-likelihood is compared with the kept fit's. If no valid moment-start fit exceeds a kept log-likelihood by more than 1e-6, job 3527 stands as the OPS-31 maximum. Otherwise the affected fits are listed and the human decides; bootstrap refits are not re-run.
3. The CI of β_sino + β_sino:zh is computed from the stored bootstrap parameter draws of job 3527 where they exist. Where they do not, the Wald CI is reported, labelled as such.
4. reports/E6.md gains one factual line per family: the ratio of the bootstrap CI width to the Wald CI width for the §7.1 term. It also states that the sensitivity rows (OPS-28-10) carry Wald CIs only.

### OPS-35 — 2026-10-16 — E6 closeout memory fix (decided by: human)
Closeout job 3884 was OOM-killed after 45 s on the normal slice, before any OPS-34 check produced output. Cause: closeout began the Gemma full-fit rank check with full_matrices=True on a tall design, allocating an unused n×n U factor, while all eight sensitivity frames were also materialized and retained. The fix (commit e07c630) computes rank, null space and estimability from XᵀX (or an economy factorization) and runs the closeout fits one at a time; it changes no computed quantity, formula, threshold, key or seed. Job 3884's logs are kept.

### OPS-36 — 2026-10-16 — E6 moment-start review rule (decided by: human)
Closeout job 3891 (OPS-34): both H3 contrasts are estimable in all 30 fits (rank 35/40; the 5 null directions are the intercept and the four language main effects against the sums of their natural-spline basis columns, a property of patsy cr()). OPS-34-2 triggered for two Qwen fits: a valid generalized moment-start fit had a higher REML log-likelihood than the kept fit (full set +2.81; sensitivity min_surface_dist_ge_060 +0.58). Decided before the moment-fit estimates are computed: both moment fits are re-run and their stratum[sino]:language[zh] estimate and Wald 95% CI are reported. Job 3527 stays primary, and E6 closes, if the full-set moment-fit estimate lies inside job 3527's Qwen bootstrap 95% CI [−0.4815, 0.3964]. Otherwise the Qwen full-set bootstrap is re-run once with the moment start available, after human approval. The sensitivity moment-fit values are reported beside job 3527's. D_zh and the H3 rule outcome do not depend on these fits.

### OPS-37 — E7 component attribution specification (human decision, 2026-10-16; recorded before any E7 statistic is computed)
E7 is exploratory and descriptive: no hypothesis test, no Holm family.
1. Cells: six decision cells (3 base models × {repetition, translation}); formats reported separately, never pooled; cloze excluded.
2. Prompts/items: the registered P-L prompts (condition diac, few-shot set 1), last prompt token. Primary item set = the cognate-free main set used for the E4 primary (729 repetition / 721 translation); all main items = sensitivity. M1 extension rows excluded.
3. Directions: A6 language directions v_L,ℓ = μ_L,ℓ − (mean of the five fit-split class means vi, en, zh, fr, id), from the frozen P-D fit split, format-matched, fp32, rebuilt with the same code path as E5. Contrast direction d_ℓ = μ_vi,ℓ − μ_en,ℓ (= −u_ℓ, the E8 vector). Both are unit-normalized per layer (v̂_vi, d̂). Block b's update is projected onto the directions at residual layer b (the layer it writes).
4. Indexing: residual index 0 = embedding output; block b ∈ 1..N writes residual b. A band [a, c] in residual-layer units means blocks a..c.
5. Band: (i) if L_cross (primary landmark row: primary score s, primary item set, point estimate) is non-NA: blocks [min(L_peak, L_cross − 2), L_cross]; if L_peak is NA or > L_cross, use [L_cross − 2, L_cross]. (ii) If L_cross is NA: top-quartile slope band. On the concept-mean Δ_vi curve (primary metric, primary item set, same format), slope_b = m(b) − m(b−1) for b = 1..N; the band is the ⌈N/4⌉ blocks with the largest slope, ties broken toward the deeper block. It need not be contiguous (report its contiguous hull descriptively). The 3-block minimum applies only to (i). (iii) The slope band is also computed for every cell, including any L_cross cell, as a uniform sensitivity. Bands are fixed before the bootstrap and not re-derived per draw. Band summaries use only A6 gate-passing residual layers (≥124/130); excluded blocks are listed.
6. Quantities: per prompt and block, p_c,b = ⟨update_c,b, ê⟩ for c ∈ {attn, mlp} and ê ∈ {v̂_vi, d̂}, where update_c,b is the exact vector the block adds to the residual stream (for Gemma 3, after post_attention_layernorm / post_feedforward_layernorm). P_c,b = concept mean. Band sums S_c = Σ_{b∈band} P_c,b. Attention share = |S_attn| / (|S_attn| + |S_mlp|), with the signs of S_attn and S_mlp reported; NA if the denominator < 1e-8. The same share is reported per block. Projections are in residual-stream units (not comparable across models); the share is the cross-model quantity. Mean ‖update_c,b‖ is reported descriptively.
7. Heads: a new GPU attribution pass (P-A) on the same prompts. Head h's contribution = the o_proj columns of head h applied to z_h (the o_proj input slice). For Gemma 3, multiply by the post-attention norm gain (1 + w) / rms(total attention output), so the head contributions sum exactly to the post-norm update. Each is projected onto v̂_vi and d̂. Ranking: concept-mean projection onto d̂, within band blocks (primary), per cell; report the top-10 positive and top-10 negative heads. Full-depth per-head values are kept for a heatmap (descriptive). Gemma: rank separately within local (sliding-window) and global layers; layer types are read from the pinned model config and recorded in metadata.
8. Ablation (optional item in experiments.md): deferred and not run under OPS-37. Any later ablation needs a new OPS entry and is labelled exploratory.
9. Uncertainty: concept bootstrap, B = 1000, 95% percentile CIs, key `bootstrap|e7|<model>|<format>` derived with the existing key/seed scheme. CIs are given for S_attn, S_mlp, the share, per-block P and per-head means; per head, also the top-10 inclusion frequency. No Holm.
10. Validity checks (any failure → stop and report):
    (a) Σ_h head contributions vs the attention update: median relative error ≤ 1e-2, p99 ≤ 5e-2;
    (b) attn + mlp updates vs resid_b − resid_{b−1} from the same pass: same tolerances;
    (c) P-A last-token residuals vs the stored P-L residuals: median relative error ≤ 1e-2 (report the maximum);
    (d) d_ℓ vs −(stored E8 vector): max abs difference ≤ 1e-5 × max|d_ℓ|;
    (e) concept overlap between the P-D fit split and the E7 rows = 0 (report the count and the D12 note).
11. Outputs: reports/E7.md, reports/E7_layers.csv, reports/E7_band.csv, reports/E7_heads.csv, all labelled exploratory; no item text in committed files (rule 48).

### OPS-38 — E7 validity check 10(b) redefined; P-A dtype fix; directions-split smoke check (human decision, 2026-10-16)

Prompted by the T17 audit (reports/T17.md), which used stored P-L arrays as an engineering proxy. Recorded before any P-A capture and before any E7 statistic.
1. Check 10(b) of OPS-37 is replaced by the model-order identity used in E1 (rule 36). For each prompt and block b: recon_b = (resid_{b−1} + attn_b) + mlp_b, where each addition is done in the model dtype (bf16), in the model's own order, on the exact captured tensors (for Gemma 3, the post-norm outputs). The error is ‖resid_b − recon_b‖₂ / max(‖resid_b‖₂, 1e-12), computed in float64 after the bf16 additions. Gate: the maximum over prompts × blocks is < 1e-4. Reason: the OPS-37 update-relative definition measures bf16 rounding of the residual add relative to small updates (T17 proxy, Gemma: median ≈ 0.0126, p99 ≈ 0.077), not capture errors. The model-order identity is exact (E1-4: 0.0 for all three models) and detects any wrong or partial capture.
2. The OPS-37 10(b) quantity (fp32 re-sum, denominator ‖resid_b − resid_{b−1}‖₂) is kept as a reported, ungated diagnostic: median, p99 and maximum per cell, and the per-block median, reported in reports/E7.md.
3. Checks 10(a), 10(c), 10(d) and 10(e), and all their tolerances, are unchanged.
4. Engineering fix (no number changes; rule 28): every bf16 tensor in the P-A path is cast to float32 before conversion to NumPy.
5. Before P-A, one smoke job runs the P-A capture code with the study weights on directions-split prompts only (never split == "test"): 32 prompts per family × format, chosen deterministically. It checks 10(a), 10(b) as in item 1, and 10(d). It also runs a 10(c) analogue: P-A last-token residuals against the stored P-D residuals for the same prompts, with the same gate (median ≤ 1e-2; maximum reported). Its outputs go to results/pa_smoke/ and are never used in any analysis. P-A is submitted only after the smoke job passes. If the smoke job fails a check, the run stops and the human decides.

OPS-39 — E7 P-A replays the P-L last-token capture batches; exact-replay check 10(c′) (human decision, 2026-10-16). Prompted by T18d (directions split only, job 3963). Replaying the exact P-D batches reproduced the stored P-D residuals with zero error in all six cells. Batches of 4 or 1 gave relative errors up to about 4% at depth, depending on whether a prompt was padded. Recorded before any P-A capture on test items.
1. P-A forms its forward batches exactly as the P-L last-token prompt capture did (jobs 1591/1624): per family × format × shard, the de-duplicated prompt records in P-L's stable order, consecutive batches of 32, right-padded, eager attention, bf16 weights, on a 2g.35gb slice (profile normal). Rows outside the E7 row set (M1 extension rows) are run as batch members and discarded; nothing is stored for them.
2. Check 10(c) of OPS-37 stays. A new gated check 10(c′) is added: the maximum relative error between P-A and stored P-L last-token residuals, over all E7 prompts × residual layers 0..N, is ≤ 1e-6. The directions-split smoke uses the same replay code against the stored P-D batches, with the same gate.
3. The OPS-37 trial becomes the first P-L capture batch of each cell, restricted to its E7 rows (the count is reported); every gated check applies to it.
4. Everything else in OPS-37 and OPS-38 is unchanged. E7 attributions are thereby computed on the same activations as E2–E5.

OPS-40 — R1 few-shot robustness specification (human decision, 2026-10-17; recorded before any R1 capture or statistic). R1 is descriptive robustness: no Holm family, no new decision rule; the primary verdicts remain those of Checkpoint H (OPS-26).
1. Capture: the P-L code path with only the few-shot set changed. Sets 2, 3, 4, 5, 6, processed in that order; condition diac; formats repetition and translation; cognate-free items (729 / 721); the five primary readouts (vi, en, fr, id released; zh nospace), each with its matched distractor (10 sequences per prompt); no path readouts and no greedy generation; separate resume-safe units per set under results/pl_r1.
2. Fallback: sets 2–6 are run (projected ≈ 15 GPU-hours within one 72 h job). The predeclared fallback to sets 2–3 applies only if sets 4–6 cannot be completed; the reason is then reported.
3. Statistics per model × format × set, using the frozen E3/E4 analysis code with only `fewshot_set` changed: the Checkpoint H table quantities (max LA_en with its layer, Q_H1, H1 ratio, H2 band ratio) and the E3 landmarks (L_peak, L_concept_10, L_cross), with concept-bootstrap 95% percentile CIs, B = 1000, keys `bootstrap|r1|<model>|<format>|set<k>` from the existing key/seed scheme. Primary metric s; s¹ as in the primary analysis.
4. Reporting: each quantity per set beside the set-1 value; the H1/H2 rule outcome per set, and the count of sets 2–6 whose outcome equals set 1's. Outputs reports/R1.md and reports/R1_*.csv.

OPS-41 — R2 FLORES vs matched directions specification (human decision, 2026-10-17; recorded before any R2 statistic). Descriptive robustness: no Holm family, no decision rule; primary results unchanged.
1. FLORES-fit directions: the A6 construction (class mean minus the mean of the five class means, per layer, fp32, unit-normalized), fitted on the FLORES fit split (798 IDs × 5 languages) from the stored P-D FLORES arrays. Last-token pooling is primary (OPS-14); mean pooling is a sensitivity. One direction set per model (FLORES is not format-specific), applied to both formats. Layers 1..N; ℓ = 0 is excluded.
2. Comparisons with the existing format-matched P-D fit directions, per model × format × layer:
   (a) the cosine between FLORES-fit and matched-fit v̂_L for each of the five languages, and for the contrast d̂ = v̂-direction of μ_vi − μ_en;
   (b) classification of the E5 matched validate rows (26 concepts × 5 languages = 130 per format) with the FLORES-fit directions, reporting the count correct and the ≥ 124/130 criterion beside the matched-fit result. It gates nothing downstream;
   (c) max LA_en (value, layer, concept-bootstrap 95% CI, B = 1000, key `bootstrap|r2|<model>|<format>|<pooling>`) on the primary item set, recomputed with FLORES-fit directions through the frozen LA code path, beside the primary value. Layers flagged by the primary A6 gate are flagged here too.
3. Outputs reports/R2.md and reports/R2_*.csv; no FLORES text (rule 48).

OPS-42 — amendment of OPS-40-1: R1 keeps greedy generation (human decision, 2026-10-17; recorded before any R1 capture). OPS-40-1 said "no greedy generation". The P-L code path (src/vilens/passes.py, run_pl) generates greedily for every prompt, as in the primary P-L pass. To keep R1 on the unchanged P-L code path, the R1 capture keeps the greedy answers, with the primary settings (do_sample false; gen_max_new_tokens as configured for primary). The answers are used only for a descriptive A10 competence rate per model × format × set, reported in reports/R1.md beside set 1. They enter no OPS-40-3 statistic. Everything else in OPS-40 is unchanged.

OPS-43 — E7 band rule amendment (human decision, 2026-10-18; recorded before any E7 statistic is computed; the bands depend only on the frozen E2–E5 landmarks and Δ curves). The T22b band preflight showed: (1) a code defect: in rule-(ii) cells the primary band was empty instead of being the slope band; (2) under OPS-37-5(ii) as written, the top-quartile slope band can contain the earliest blocks (Gemma repetition blocks 1–3, Gemma translation block 1; Llama repetition block 3 in its sensitivity band), where lens readouts are not interpretable (AGENTS §16), and gate exclusions can remove most of a band (Gemma translation: 6 of 9 blocks).
1. The slope band of OPS-37-5(ii) and (iii) is chosen among ELIGIBLE blocks only: blocks b > max(ℓ_early) for the model (ℓ_early from OPS-14 / docs/analysis_spec.md:44 / configs/experiments.yaml:115–116: Llama 1–4, Gemma 1–5, Qwen 1–5) whose residual layer passes the A6 gate (≥ 124/130) in that format. The band is the ⌈N/4⌉ eligible blocks with the largest slope_b = m(b) − m(b−1) on the concept-mean Δ_vi curve (primary metric, primary item set, same format), ties broken toward the deeper block. If fewer than ⌈N/4⌉ blocks are eligible, all eligible blocks are used and this is reported.
2. Rule-(ii) cells use this slope band as their primary band. Rule (i) is unchanged (Llama repetition: blocks from L_cross and L_peak; gate exclusions listed).
3. Sensitivity: the OPS-37-5 slope band as originally written (ranked over all blocks 1..N, gate-failing blocks removed afterwards) is computed and reported for every cell, labelled "OPS-37 as written".
4. Everything else in OPS-37, OPS-38 and OPS-39 is unchanged.

OPS-44 — R-battery E4 sensitivities (human decision, 2026-10-19; recorded before any computation). Descriptive robustness: no Holm family, no new decision rule; the Checkpoint H verdicts remain primary.
1. For each variant, recompute per model × format (repetition, translation), with the frozen E3/E4/E5 code and only the stated change, the Checkpoint H quantities (max LA_en with its layer, Q_H1, H1 ratio, H2 band ratio), the H1/H2 rule outcome under s and s¹, and the landmarks (L_peak, L_concept_10, L_cross):
   R4 — raw score s in place of Δ (no distractor subtraction), cf729;
   R6 — each registered v1.2 subset (item filter), cf729 ∩ subset;
   R7 — the A10 competent subset (VI-class items), cf729 ∩ competent;
   R9 — all main items (main instead of cf729);
   R10 — the registered along-path readout, cf729 (only if fully fixed by the text; see B1);
   R11 — cf729 minus the six card-flagged targets.
2. Concept bootstrap, B = 1000, 95% percentile CIs, keys `bootstrap|r<k>|<model>|<format>|<variant>`.
3. Output reports/R_battery_e4.md and reports/R_battery_e4.csv: each variant beside the primary (set-1, cf729) value, plus per variant the count of cells whose outcome equals the primary outcome. Update reports/R_battery.md statuses accordingly.

OPS-45 — E9 diacritic-stripped input specification (human decision, 2026-10-19; recorded before any E9 capture). Descriptive; no Holm family, no decision rule.
1. Capture: the P-L code path with condition nodiac and few-shot set 1 (no set-6 check). Items: the non-collapsed main concepts with stripped-form collisions excluded, as registered (repetition 1,231; translation 1,221; cloze 29, descriptive); no M1 extension rows. Readouts: the five primary readouts, with the Vietnamese target in its nodiac form, plus en, fr, id (released) and zh (nospace), each with its matched distractor from derived/distractors.jsonl (the vi-nodiac combo for vi). No path readouts. Greedy generation as in primary (A10, descriptive). Residuals stored as in P-L. Separate resume-safe units under results/pl_e9.
2. Analysis (a later job, after the capture): per model × format, on the concepts present in both conditions, the Checkpoint H quantities and landmarks for nodiac beside diac recomputed on the same paired concepts; paired concept-bootstrap 95% CIs of the nodiac − diac differences for Q_H1, the H1 ratio, the H2 band ratio and max LA_en (B = 1000, key `bootstrap|e9|<model>|<format>`); A10 per condition. Primary item scope: paired non-collapsed main concepts; sensitivity: their intersection with cf729. Read alongside A12.

OPS-46 — R10 along-path readout reported descriptively (human decision, 2026-10-19; recorded before any R10 computation). The registered A4b readout (v1.4_amendment.md:68–72) is position-specific and "not a decision-rule input"; the text does not fix an aggregation into the E3/E4 concept-by-layer score. R10 is therefore descriptive, with no rule outcome, Holm family or decision rule:
1. Data: the stored P-L along-path rows (primary, diac, set 1, cf729).
2. For each model × format, each L ∈ {en, zh (nospace), fr, id} and each teacher-forced Vietnamese target position t (t = 1 … the concept's own number of Vietnamese content tokens; a position is absent for shorter concepts; the number of concepts at each t is reported), compute the concept-mean along-path Δ_L(t, ℓ) = lens log-prob of the first content token of the L form − that of its A1 distractor, per layer ℓ = 1..N, with concept-bootstrap 95% CIs (B = 1000, key `bootstrap|r10|<model>|<format>|<L>|t<t>`).
3. Report per model × format × L × t: max over ℓ of the concept-mean Δ_L with its layer and CI, beside the primary answer-position value of the same quantity.
4. Outputs: reports/R10.md and reports/R10.csv (descriptive); update reports/R_battery.md (R10 DONE, descriptive).

OPS-47 — R5 tuned lens not run (human decision, 2026-10-20). The registered R5 check (docs/experiments.md R5 row; PREREG R5; D8: tuned lens for Llama on a language-balanced 5-language corpus, fixed before training, no test items) is skipped. The training corpus, its manifest, the training procedure and the compute profile were never specified, and the remaining project time is assigned to figures and writing. R5 is reported as a declared deviation in the paper's limitations and deviations appendix. No other analysis changes.

### OPS-48 — 2026-10-20 — Final dataset release v1.0 (human decision)
The HF dataset tarudesu/viLens-concepts receives a final release tagged v1.0 that contains the inputs the repository code reads to reproduce the study, excluding restricted content (concreteness values, MUSE/in_muse, FLORES text), with REBUILD.md giving the rebuild route for those. Data files are byte-identical to v1.3.1 (8a2d99c), which remains available and is the revision used by every reported result. The upload uses the write token in keys/hf-w.txt, approved per action by the human. No analysis or reported number changes.

REL1 remote-ref verification: the Hugging Face v1.3.1 tag currently resolves to 7126305e15557db70173967d945b744d6f5ec22d, while main and the study configuration pin resolve to 8a2d99cadfc898222deed27a1f8f123692072d5c. The main and tag file trees have identical Git blob IDs.

OPS-49 — HF dataset replaced as a new v1.0 (human decision, 2026-10-21). tarudesu/viLens-concepts was replaced by a single-commit v1.0 release (history squashed; tags v1.2, v1.3, v1.3.1 deleted; tag v1.0 created at a8d9ca1a75cd9944da6a3364a679094913859210). The released data files are byte-identical to revision 8a2d99c used by every reported result; a private mirror of the pre-release history is kept at /datastore/luannt/backups/viLens-concepts_hf_pre_v1.0_20261020T172333Z.git. configs/experiments.yaml data.hf_revision is repointed from 8a2d99c to a8d9ca1a75cd9944da6a3364a679094913859210 so the code downloads a resolvable revision. No reported number changes.

## Analysis decisions (recorded 2026-09-29; decided by: human — "accept all" on the planner's recommendations in docs/experiments.md §10)

These adopt the v1.4 proposals in `docs/experiments.md` §3 (draft 2.1). The amendment text goes into the preparation repo's `PROTOCOL_AMENDMENTS.md` at X1 and is tagged `prereg-v1.4`. Until that tag exists and the human opens the locks, test items stay locked (rule 29).

### D1 — Matched-distractor Δ replaces per-language z (A1)
Δ(c,L,ℓ) = s(c,L,ℓ) − s(d|c,L,ℓ), in nats. rise_L(ℓ) = mean_c Δ(c,L,ℓ) − mean_c mean_{ℓ'∈ℓ_early} Δ(c,L,ℓ'). The H1/H2 rules apply to max_ℓ rise_L. The v1.1 z-statistic is appendix-only. One distractor per (model family, concept, readout language, target variant): another main-test concept with the same number of content tokens for L in that family, a different first content token, and the nearest `zipf_en`; exact ties are broken by a seeded draw (seed 20260925). Distractors are teacher-forced after c's prompt. Pool and tie-break details are fixed in the T03b manifest spec and frozen in `derived/` before any run.

### D2 — `L_concept` anchored to the Vietnamese answer (A2)
The first ℓ at which p_L(ℓ) ≥ 0.10 · p_vi(N) for any readout language L, with p = exp(s) on concept-mean curves. 5% and 20% are sensitivities.

### D3 — Chinese target without the leading space is primary (A3)
The released with-space form is a sensitivity. Latin-script targets keep their space. X0c-a showed 0 prefix violations for the no-space form in all six tokenizers.

### D4 — H1/H2 rules on the cognate-free subset (A5)
729 main-test concepts (sha256 of the sorted id list `f1e7a6b5a0c197b1769215224503ee33a8f2e216943ae0d8088d55219042a58f`): en–fr and en–id surface distance ≥ 0.45 **and** five distinct first content tokens under all three tokenizers. All items are sensitivity R9; H3 uses the full strata.

### D5 — H3 frequency covariate (A8)
`zipf_en` is primary; `zipf_vi` and `zipf_zh` are sensitivities. Matching uses `zipf_en`.

### D6 — Steering design (A7), as specified
Translation-format set-1 main items; up to 300 competent concepts per model, seeded and stratum-proportional; u_ℓ = μ_en − μ_vi (translation directions, fit split); injection at block output at the last prompt position and at generated positions; k ∈ {0.5, 1, 2}; a random same-norm direction as control; greedy generation, stopping at `\n`, `" -"` or 8 tokens; outcome classes VI / EN / OTHER-LANG / DAMAGE; the continuous log P(en) − log P(vi); coincidence with `L_cross` at ±0.10 depth with the CI of the difference including 0, reported in blocks and depth. The E8 sampling rule is frozen in `derived/` (T03b).

### D7 — Compute platform
Resolved: the lab server with Slurm (AGENTS.md).

### D8 — Tuned lens (R5)
Llama, trained on a balanced five-language sample. The corpus and training details are fixed in the R5 task before training.

### D9 — Holm families (A11)
Family (a) = 15 one-sided tests; family (b) = 3 models × 2 instruments = 6.

### D10 — Study checkpoints: same-size base models (primary)
`google/gemma-3-4b-pt` @ `cc012e0a6d0787b4adcc0fa2c4da74402494554d`, `Qwen/Qwen3-4B-Base` @ `906bfd4b4dc7f14ee4320094d8b41684abff8539`, `meta-llama/Llama-3.2-3B` @ `13afe5124825b4f3751f836b40dafda64c1ed062`. `models.study_set: base` is set by the human. Their tokenizers are identical to the registered models' tokenizers on every study string (X0c-a, C31), so all frozen token columns stay valid. The registered instruct models are an optional secondary replication after the primary analysis.

### D11 — Mixed-model tool (§7.1)
statsmodels 0.15 `MixedLM`, because R/lme4 is absent on the server. The model spec is as in A11.

### D12 — Directions prompts identical to test prompts
The 5 directions records (format translation, lang vi) whose prompts are byte-identical to `translation_diac_set1` test prompts are sent to **no model before `prereg-v1.4`** (config `data.pretag_excluded_directions`, enforced in `vilens.locks`). After the tag, P-D uses the frozen fit split unchanged and the overlap is reported. The fit/validate pair with an identical prompt (repetition zh: `92286b25eb72` fit, `d014c4a6e97c` validate) is kept and footnoted in the A6 gate report.

### Specification items adopted with v1.4
A4, A4b, A6, A9, A10, A11 and A12, as written in `docs/experiments.md` §3 (A7 = D6).

## Pending (not decided — do not act on these)
- Slurm profile per step (named in each task).
- Competence scoring for shared Russian sources: specified in v1.4 A10 (see OPS-8).
- X1 (human): create the tag `prereg-v1.4` on the T06 commit; after E1 passes, set `prereg.test_items_unlocked: true`.

### OPS-50 — Post-hoc exploratory analyses A/B/C

Decided by: human. Date: 2026-10-22. Post-hoc exploratory analyses A (LA calibration), B (token-count analysis), and C (other-language steering control) are conducted after Checkpoint H and E6–E9. Frozen verdicts and primary outputs remain unchanged. Specification: `docs/posthoc_spec.md`.

### OPS-51 — POSTHOC-ABC input amendment 1

Decided by: human. Date: 2026-10-22. Before any post-hoc computation, amend `docs/posthoc_spec.md` as “Amendment 1 (2026-10-22, before any computation)”: rebuild A's directions and baselines from stored P-D residuals using the existing LA functions, resolve A test-query residuals through the primary P-L unit plan, define A2's Vietnamese baseline from the P-D validate rows, and update A0 to compare rebuilt LA against both primary stored sources. For C, classify TARGET_L against the single registered target form with no alternatives, retain Vietnamese alternatives under A10, and report the descriptive `zh_script_any` rate. This does not change frozen verdicts or primary outputs.

### OPS-52 — POSTHOC-ABC Amendment 2: English-arm classification bug fix

Decided by: human. Date: 2026-10-22. Record the C English-arm classification correction in `docs/posthoc_spec.md` under “Amendment 2 (2026-10-22): C English-arm classification bug fix”: use the A10 class unchanged for English-arm items; `TARGET_L` for English is equivalent to A10 EN. Generated strings remain unchanged; recompute only derived classes, rates, and contrasts.

### OPS-53 — OPS-47 reversed: R5 tuned-lens robustness check

Decided by: human. Date: 2026-10-22. OPS-47 reversed: R5 (D8) is run as specified in docs/r5_spec.md. Decided after Checkpoint H, E6–E9 and post-hoc A/B/C; specification fixed before any packing or training. Corpus = Wikipedia 20231101 (wikimedia/wikipedia @ b04c8d1ceb2f5cd4588862100d08de323dccfbaa) for all five languages, via the pre-specified fallback (no FineWeb English train shard found). Frozen verdicts unchanged; R5 is reported as a registered robustness check run late.

The Job 1 time limit is requested as 72:00:00 before submission; the in-job five-step trial selects only `tokens_per_step` under the existing 36-hour projection rule. Checkpoints are written every 25 steps, retaining the latest two. If Job 1 times out or crashes, resubmission with `--resume` requires fresh human approval. If the 72-hour Job 1 remains pending for more than two hours, report it without changing the request.

### OPS-54 — R5 attempt 1 invalid; rerun registered procedure (decided by: human, 2026-10-26)

R5 attempt 1 (Job 5300) is invalid: translators labelled 1–27 were trained/evaluated on block outputs 2–28 (off-by-one); training gradients were correctly averaged over non-BOS positions across 128 equal-size sequences, but the CSV summed 128 sequence means without dividing by 128 (layer-1 step-250 log 440.739 vs per-token mean ≈3.443). Its T1 failure (at label 27 = block 28) and the resulting Adam fallback are void; the one-time fallback remains unspent. Attempt 2 reruns the full registered procedure (SGD → T1 → fallback only if T1 genuinely fails → scoring/R0) with the same specification. Found before any tuned-lens scoring or analysis.

### OPS-55 — R5 attempt 2 reuses independent attempt-1 SGD layers (decided by: human, 2026-10-26)

Attempt 2 reuses the attempt-1 SGD translators for blocks 2–27 (correctly trained, mislabelled) and trains block 1 under identical settings; equivalence rests on per-layer independence, verified by test `test_training_translators_are_independent_across_layers`. Attempt-1 labels 1–26 map to attempt-2 labels 2–27; old label 27 (block 28) is discarded. Attempt-2 runs corrected T1 and then scoring/R0. A genuine T1 failure requires a separate approved full 27-layer Adam job; the one-time fallback remains available.
### OPS-56 — 2026-10-27 — E8 rate confidence intervals (descriptive; decided by: human)
Recorded before any interval is computed. For every rate in reports/E8_rates.csv (the three original base models; each layer × setting × outcome class, and the unsteered baseline where present), a Wilson score 95% interval is computed from the per-item classifications stored by the primary E8 run (results/ps/), with n = the number of scored items in that cell. The recomputed point rates must equal reports/E8_rates.csv exactly; any difference stops the computation. Rows at the k = 1 flip-peak layer (OPS-27-5) are flagged "selected peak": their interval does not account for the selection of that layer. Descriptive only: no decision rule, no Holm family; no frozen output, verdict or E8 number changes. Outputs: reports/E8_rate_ci.csv and reports/E8_rate_ci.md. The v1.5 scale extension registers the same summary for its models.

### OPS-57 — 2026-10-27 — v1.5 scale extension registered (decided by: human)
Pre-registration v1.5 (`docs/prereg/v1.5_scale_extension.md`) registers six further checkpoints of the three study families (gemma-3-12b-pt, Qwen3-8B-Base, Llama-3.1-8B; gemma-3-1b-pt, Qwen3-1.7B-Base, Llama-3.2-1B) at the revisions and caches listed in its §1, the steps they run, the extension criteria S0–S5 and the interpretation rule. It is frozen by the git tag `prereg-v1.5-scale`, created before any forward pass of these models. Thresholds of S2–S5 were chosen after seeing the three original models, as the registration declares. The original verdicts (OPS-26), the Version C abstract obligation and all v1.4 outputs are unchanged. The user model cache `/datastore/luannt/shared/models` holds the three small checkpoints (AGENTS.md rules 2, 4, 20, 21).

### OPS-58 — 2026-10-28 — v1.5: Holm family for the scale models; Gemma 12B compute profile (decided by: human)
Recorded before any scale-model forward pass and before any scale result exists.
1. Holm family (a) (OPS-14-10) for the v1.5 scale models is formed per size tier, mirroring the original three-model family: the large tier (gemma12b, qwen8b, llama8b) and the small tier (gemma1b, qwen1p7b, llama1b) each form one family of 3 models × 5 readout languages = 15 tests per format, computed once all models of that tier that passed E1 have core outputs. If a tier model is excluded at E1, its family has 5 fewer tests, and this is stated. Scale-model tests are never pooled with the original models' family.
2. Holm-adjusted values are reported only; they are not an input to the Checkpoint H verdict (OPS-14-9) or to criteria S0–S5 (verified in SCALE-S3b-fix B1). Each scale model's Checkpoint H rule table and S0–S4 evaluation table may therefore be produced and committed before its tier's Holm table; the tier Holm table is added when complete.
3. gemma-3-12b-pt runs its GPU steps on the `full` profile (7g.141gb) instead of the planned `large`; this changes the GPU slice only, not any computation, batch rule or input. Each submission is still approved by the human.

### OPS-59 — 2026-10-29 — v1.5 equivalence-gate comparison rules (decided by: human)
Recorded after the first complete equivalence run on the ORIGINAL models (job 7003) and before any scale-model forward pass or scale result. Registration §7 requires the generalised code to reproduce the original summary outputs exactly. Job 7003 reproduced 50 of 63 compared files exactly, including every Checkpoint H, E2–E5 rule, landmark and Holm table, the R2 tables, the post-hoc C tables and the E8 rate and rate-CI tables. The remaining differences were (a) a provenance column recording the producing run (`code_tree_sha256` in E2-E5_e2_units.csv), (b) source-row pointers in B_rules.csv caused by a pre-filtered input, and (c) floating-point differences of at most 9.4e-8 in post-hoc A (A_summary.csv, A_vibase_curves.csv), 1.2e-10 in the E5 gate's c_random, and 3.6e-15 in E8_delta.csv CI bounds. The gate is applied as follows:
1. Columns that identify the producing run rather than a computed quantity (`code_tree_sha256`, `git_commit`, dirty flags, timestamps, job ids, host names) are excluded from the comparison and listed in the gate report.
2. All other columns of all files must be exactly equal, including source-row pointers (the equivalence run reads the same input layout as the original), with one exception: numeric cells in A_summary.csv, A_vibase_curves.csv, E5_gate.csv and E8_delta.csv pass if |Δ| ≤ 1e-6, provided every non-numeric column and every flag, class, pass/fail and outcome column of those files is exactly equal.
3. The exception is used only after a rerun with the original runs' thread settings has been tried; the gate report lists every cell that needed it, with its |Δ|.
4. Nothing else in the registration changes. No scale result exists when this rule is recorded.

### OPS-60 — 2026-10-29 — v1.5: E1 for the 8B models on `full` (decided by: human)
Recorded before any scale-model forward pass. E1's residual gate includes a float32-weights run (OPS-9, item 1b), which needs about 4 bytes per parameter: about 32.8 GB for Qwen3-8B-Base and 32.1 GB for Llama-3.1-8B before activations (twice their bf16 safetensors sizes in SCALE-S2PREP), above 80% of the `normal` slice. E1 for qwen8b and llama8b therefore runs on `full`, in the same job as gemma12b (OPS-58 item 3). This changes the GPU slice only; batch sizes, inputs, gates and computations are unchanged. Their other steps keep the planned `normal` profile unless a measured need arises.

### OPS-61 — 2026-10-29 — v1.5: E1 profile availability race (decided by: human)
Before any scale-model forward pass, run the same ordered large-tier E1 audit once on `full` and once on `large`, each with a 3-hour limit, when both profile slots are available. The `large` duplicate is an explicit profile deviation from OPS-60 for this E1 availability race only; inputs, batch sizes, gates and computations remain unchanged. Isolate each job's units and summary under `results/scale/<label>/e1/runs/<job_id>/`. Keep the first of these two new jobs to reach RUNNING and cancel only the other duplicate after reporting both job IDs. Never cancel or otherwise touch job 6637. The human accepts the projected Gemma 12B fp32 peak of about 66.8 GiB (above 80% of the `large` slice) for this duplicate; if E1 fails or the job has a runtime error, preserve and report it without changing gates or resubmitting.

### OPS-62 — 2026-10-30 — v1.5: small-model E1 before the large-model E1 (decided by: human)
Recorded before any scale-model forward pass. Registration §1 states that the large models run first. The large-model E1 jobs (7282 on `large`, 7283 on `full`; OPS-61) are pending for lack of resources while the `small` slice is free. E1 for the three small models (directions split only; no test item) therefore runs now on `small`; its projected float32-weights peaks (about 4.0 GB gemma-3-1b-pt, 6.9 GB Qwen3-1.7B-Base, 4.9 GB Llama-3.2-1B, twice their bf16 safetensors sizes, plus activations) are below 80% of the slice. No other small-model step runs before the corresponding large-model step unless a later OPS item says so. Every registered model is still reported in full; no criterion, threshold, item set or analysis changes, and the small models remain descriptive (§5).

### OPS-63 — 2026-10-30 — v1.5: small-model steps may run alongside the large-model step (decided by: human)
OPS-62 ran the small-model E1 before the large-model E1. From P-D onward, a small-model step may run on `small` once every large-model job of the same step has been submitted, instead of waiting for those jobs to finish. The code for every step is frozen at the commit the large-model jobs use; any code change still requires its own OPS item and applies to all models of that step. The small models remain descriptive (registration §5). No criterion, threshold, item set or analysis changes.

### OPS-64 — 2026-10-31 — v1.5: gemma-3-12b-pt may run on `large` (decided by: human)
OPS-58 assigned the gemma-3-12b-pt GPU steps to `full`. From P-L onward, a gemma-3-12b-pt job may instead run on `large` (MIG 3g.71gb) when its projected peak GPU memory, taken from measured stage peaks with a 30% margin, is below 80% of that slice (56.8 GB); otherwise it runs on `full`. Job 7810 (P-D on `full`) is unaffected. The profile is recorded in every provenance sidecar. No computation, batch size, item set, criterion or analysis changes.

### OPS-65 — 2026-10-31 — v1.5: E0-equivalence check not applicable to scale-model P-L trials (decided by: human)
The P-L trial compares its outputs with stored E0 pilot outputs for the same checkpoint. No E0 pilot is registered for the v1.5 scale checkpoints, an original checkpoint's E0 table is not a valid reference for a different checkpoint (job 7846 failed on this key mismatch), and the E0 and P-L paths call the same functions, so an in-job reference would compare the code with itself. For scale labels this check is therefore reported as NOT APPLICABLE. Code-path equivalence of the generalised code rests on the equivalence gate (job 7037), the original-model forward replication (job 7145) and each scale model's E1-2 lens-versus-logits check. Every other trial check (in-process determinism, fresh-unit determinism, row counts, resume) is unchanged. Original labels are unaffected. No criterion, threshold, item set or analysis changes.

### OPS-66 — 2026-10-31 — v1.5: OPS-63 ordering when a large-model job is still queued (decided by: human)
OPS-63 lets a small-model step run once every large-model job of the same step has been submitted. When a large model's job for that step cannot yet be submitted because its prerequisite job (for example its P-L trial) is still queued, that model no longer blocks the small models: the small-model step may run once every large-model job of that step that can be submitted has been submitted. The remaining large-model job is submitted as soon as its prerequisite passes. As OPS-63 states, any code change still requires its own OPS item and applies to every model of the step. No criterion, threshold, item set or analysis changes.

### OPS-67 — 2026-10-31 — v1.5: scale routing and tier grouping for the analysis entrypoints (decided by: human)
The SCALE-S3 equivalence gate (job 7037) exercised the analysis steps (E2 M1, E2–E5 core, A10, C1, Checkpoint H, post-hoc A and B, R2, E5 gate) only for the original labels. For the scale labels, the E2 M1 input resolver still pointed at the original P-L results and the grouped Checkpoint H/Holm, R2 and E5-gate entrypoints accepted only the original three labels (SCALE-S6a). These entrypoints now route scale labels to results/scale/<label>/ and accept a registered size tier (large or small) as the group, with Holm per tier as OPS-58 states. Only paths and group membership change. Before any scale analysis output existed, the changed code reproduced the original models' grouped outputs under the OPS-59 comparison rules. No formula, statistic, threshold, item set, Holm family definition or aggregation changes.

### OPS-68 — JSON run metadata in the OPS-67 equivalence comparison (human, 2026-11-02)
Recorded after comparator job 8579 and before any scale-model analysis output or any scale S0–S5 result. The
OPS-67 comparator also compares the per-family `core_summary.json` files, which the OPS-59 gate (job 7037) did not
compare. The complete leaf diff (`reports/scale/_equiv_ops67_r4/core_summary_diff.csv`) shows 33 differing leaves
over the three original families, all run metadata: `executed_commit` (3), `wall_time_seconds` and
`peak_rss_bytes` (6), and `outputs[*]` path strings (24) that differ only by the equivalence scratch root. Every
computed value, row count and the frozen analysis commit are equal. The comparison is applied as follows:
1. In JSON tables, `executed_commit` is a producing-run identifier under OPS-59 item 1 (as `git_commit`) and is
   excluded.
2. `wall_time_seconds` and `peak_rss_bytes` measure the run rather than a computed quantity and are excluded in the
   same way.
3. Path strings are not excluded: they are compared exactly after substituting the registered original → scratch
   root mapping; any other path difference fails.
4. Every other JSON leaf must be exactly equal. The gate report lists every excluded and every root-mapped leaf.
5. Nothing else in the registration, OPS-59 or the analysis code changes. No scale result exists when this rule is
   recorded.

### OPS-69 — scale-label input routing uses the registered family key (human, 2026-11-02)
Recorded after the OPS-67 original-model equivalence PASS (comparator job 8616) and before any scale-model analysis output or any scale S0–S5 result. The P-D and P-L writers stored each scale model's outputs under `results/scale/<label>/` with file names and row keys that use the model's registered family key (for example `family=gemma` for gemma12b), while the OPS-67 analysis resolvers expected the label (`family=gemma12b`); the first scale E2 M1 preflight stopped on this (SCALE-S6i). For the original models label and family coincide, so the OPS-67 equivalence could not detect it. The rule:
1. For a scale label, analysis resolvers and row selectors locate and select its inputs under `results/scale/<label>/` by the registered `models.scale.<label>.family` value; outputs stay under the label's (or tier's) roots.
2. For the original models the mapping is the identity.
3. No formula, statistic, threshold, item set, seed, RNG key string, aggregation or computed value changes. The validated P-D and P-L files are not renamed, copied or rewritten.
4. The change is proven by a complete original-model equivalence rerun under OPS-59 and OPS-68 before any scale analysis output.

### OPS-70 — family-keyed behaviour for scale labels (human, 2026-11-02)
Recorded after the OPS-69 equivalence PASS (comparator job 8853) and before any scale-model analysis output or any
scale S0–S5 result. Scale E2 M1 job 8890 failed with `Unknown tokenizer family: qwen8b`
(`src/vilens/analysis/m1.py:17`): sites where the registered family selects behaviour received the scale label.
OPS-69 covered input paths and row selectors only. The rule:
1. Every site listed in `reports/scale/family_key_audit.csv` (tokenizer-family logic, derived-manifest lookups,
   keyed RNG stream strings, family-keyed configuration) receives the registered `models.scale.<label>.family` for a
   scale label, as registration §1 (identical tokenizers; frozen manifests apply unchanged) and §2 (keyed streams use
   the family's key string) require.
2. For the original models the mapping is the identity. Output roots and output labels stay per label.
3. No formula, statistic, threshold, item set, seed, RNG key string or computed definition changes.
4. The change is proven by a complete original-model equivalence rerun under OPS-59 and OPS-68 before any scale
   analysis output; a no-weights logic dry run of every listed site for every scale label is part of each stage's
   preflight from now on.

### OPS-71 — sites missed by OPS-69 (human, 2026-11-03)
Recorded after the OPS-70 equivalence PASS (job 9103) and the scale E2 M1 outputs, and before any scale tier-stage
output or any scale S0–S5 result. The small-tier runner (job 9203) stopped at the E5-gate preflight of
`scripts/a6_directions.py`, which builds P-D input names with the scale label (`family=gemma1b`) while the stored files
use the registered family (`family=gemma`). The OPS-69 site list had not included this resolver. The rule:
1. OPS-69 applies unchanged to every site marked WRONG in `reports/scale/path_key_sweep.csv`; nothing else changes.
2. For the original models the mapping is the identity; no formula, statistic, threshold, item set, seed, RNG key
   string, aggregation or computed value changes.
3. A static test fails if any input-path construction for P-D or P-L in the analysis code bypasses the OPS-69 helper.
4. The change is proven by a complete original-model equivalence rerun under OPS-59 and OPS-68 before any scale
   tier-stage output. The completed scale E2 M1 outputs are unaffected if the M1 code path is unchanged (Part B3).

### OPS-72 — scale-only code paths: undefined names and label-keyed analysis inputs (human, 2026-11-04)
Recorded after scale LARGE-tier runner job 9648 failed in grouped Checkpoint H (`NameError: name 'cfg' is not defined`,
`scripts/analyze_core.py:3304`, a branch reached only for scale labels) and before any scale Checkpoint H, S0–S4 or
S5 result. The rule:
1. Every undefined name listed in `reports/scale/undefined_names.csv` is bound to the value the surrounding code
   already uses (for `_collect_e2_summary`, the caller's configuration object); no new logic.
2. Scale-label reads of analysis outputs (core/competence tables, M1 outputs) use the scale label and its label root;
   reads of P-D/P-L inputs keep the registered family (OPS-69, OPS-71). This covers the sites recorded as
   `DEFERRED_S7_LABEL` (`job_ps_steer.py:90`, `:226`; `job_posthoc_c.py:166`).
3. For the original models every path and value is unchanged; no formula, statistic, threshold, item set, seed, RNG
   key string, aggregation or computed value changes.
4. A static test fails if any analysis module references an undefined global name. The change is proven by a complete
   original-model equivalence rerun under OPS-59 and OPS-68 before any scale tier-stage output.
5. The LARGE tier is rerun fresh after job 9648's outputs are archived; its core/competence/C1 outputs are compared
   with 9648's for exact equality and the result is reported.

### OPS-73 — scale tier stages read analysis outputs from, and write only to, label/tier roots (human, 2026-11-04)
Recorded after LARGE-tier runner job 9681 failed in R2 (`Primary A6 gate does not cover 1..N for gemma12b/repetition`,
`scripts/analyze_core.py:587` via `scripts/analyze_r2.py:380`) and grouped Checkpoint H wrote its provenance sidecar
into the original results tree (jobs 9648, 9681), before any scale R2, S0–S4 or S5 result. The rule:
1. Every site marked WRONG in `reports/scale/output_root_sweep.csv` reads analysis outputs from, and writes outputs and
   sidecars to, the scale label or tier root (OPS-72 item 2 extended to writes).
2. For the original models every path and value is unchanged; no formula, statistic, threshold, item set, seed, RNG
   key string, aggregation or computed value changes.
3. The tier runner fails a stage if any file newer than the stage's start appears outside `results/scale/`,
   `reports/scale/` or `logs/`.
4. The two stray sidecars are moved from the original tree into `results/scale/_archive/stray_sidecars/` (hash manifest).
5. The change is proven by a complete original-model equivalence rerun under OPS-59 and OPS-68; the LARGE tier is then
   rerun fresh after job 9681's outputs are archived.

### OPS-74 — E8 and post-hoc C readers use registered family keys (human, 2026-11-05)
Scale E8 and post-hoc C analysis outputs remain under each model label's registered root, while input filenames and
stored table keys use the registered family key. Readers resolve family-keyed E8 and C units through the OPS-69
resolver. Original-model paths remain unchanged because their label and family keys are identical. If both label-keyed
and family-keyed files exist under one root, the reader fails rather than choosing between them. Bootstrap and RNG keys
remain family strings; no model-generation writer, formula, statistic, threshold, item set or aggregation changes. The
reader change is checked by the OPS-59/68 original-model equivalence harness before scale C outputs.

### OPS-76 — post-hoc C peak-layer iteration follows the active model scope (human, 2026-11-06)
When `_peak_layers()` is called without an explicit label set, it uses the runtime `FAMILIES` narrowed by the active
single-label run. This keeps the C preflight and generation gate within that model's registered family; the original
three-family run remains unchanged. No C output, formula, statistic, threshold, RNG key, or aggregation changes.

### OPS-75 — S5 reads the stored post-hoc C confidence intervals (human, 2026-11-05)
The S5 evaluator reads the committed C_rates and C_contrasts tables and applies v1.5 registration §4: HOLDS iff the
norm-matched French TARGET-rate lower 95% bound is at least 0.50 and the paired TARGET_L-minus-EN-arm-EN contrast
lower 95% bound is at least -0.20; n below 100 or missing inputs yield NOT EVALUABLE. It computes no statistic and
does not write or replace any S0-S4 lock or tier table. Before scale C outputs, the original-model results must match
the committed S5 facts in docs/scale_s2_facts.md exactly.

### OPS-77 — C0 stored E8 lookup follows the active scale label (human, 2026-11-07)
In `job_posthoc_c.py:73–75`, `_c_results_root()` consulted `current_scope(cfg)`, but the C entrypoint's scale path uses
`configure_forward_scope()` and records its label root in `_ACTIVE_SCOPE` without installing `_analysis_scope` in
`cfg`. The helper therefore fell back to `results/ps/` for a scale run while C0 records and reports were label-scoped.
The 7 llama8b C0 IDs absent from the original family selection were consequently reported `MISSING_STORED`, although
all 20 exist in the label's stored E8 output. Resolve the C input root from `_ACTIVE_SCOPE` first, retain
`current_scope(cfg)` for summary callers, and add the `c0_stored_coverage` preflight check.

The lookup change is isolated to scale input-root resolution. Original runs still resolve to `results/`, with the
same family key, layer, arm, k, selected IDs, stored rows and computations. Original-file C0 IDs and lookup paths are
compared before/after in SCALE-S7j F2b. OPS-59/68 equivalence exercises the three original full C arms but not their
C0 gate: Amendment 1 excludes C0 from equivalence, so F2b explicitly verifies that the original C0 lists and paths
remain identical.

OPS-78 (2026-11-09; human amendment approved before any scale-label C target-language rate, contrast or S5 value was viewed by the human or the planner): raw_en gate for scale labels. The C arms generate with the configured family batch size (docs/posthoc_spec.md:9,63; job_posthoc_c.py:397–407), as for the three original models. E8 k1 generation uses the batch mode selected by its batch-equivalence check (OPS-27; job_ps_steer.py:633–635), which selected unbatched generation for gemma (299/300), qwen (298/300), llama (298/300), gemma12b (297/300), qwen8b (298/300), llama8b (298/300), qwen1p7b (296/300) and llama1b (298/300). The C raw_en arm therefore need not reproduce E8 string-for-string; for the original models it matched gemma 298/300, qwen 298/300, llama 300/300 strings with equal EN counts (SCALE-S7k D2). For scale labels, the job_posthoc_c.py resummarize gate requires the raw_en posthoc EN count to equal its A10 EN count (the Amendment 2 classification check); the C0 20/20 generation gate is unchanged; the raw_en vs E8 EN counts and item-level differences are reported descriptively per label in reports/scale/<label>/posthoc/C_raw_en_vs_E8.csv and are not a gate. Original-model behaviour is unchanged. No threshold, statistic, item set, arm, layer rule or S5 criterion changes. Seen before approval: llama8b raw_en EN 264/300 vs E8 265/300 and the single differing item (95cd05b59d6e), SCALE-S7k.

OPS-79 — Public code release v1.1 and private full archive (human decision, 2026-12-08). The public repo PhucLam798/Vie-Lens receives release v1.1 (branch release-v1.1, tag v1.1): code, configs, frozen derived inputs, specs, pre-registrations including v1.5, tests and the reproduction guide; no results, logs or restricted data; pushed by the human. The complete project state minus keys, restricted inputs (rule 48), caches, weights and re-downloadable public copies is archived in the PRIVATE Hugging Face dataset tarudesu/viLens-full, which is never made public. No analysis or reported number changes.

