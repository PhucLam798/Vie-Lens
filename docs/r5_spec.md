# R5 tuned lens (registered check D8; run after OPS-47 reversal, after Checkpoint H)

## A. Corpus and packing

- Corpus source: `wikimedia/wikipedia` @ `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, config `20231101.<lang>` for `vi`, `en`, `zh`, `fr`, `id`. This is the pre-specified all-language fallback because no FineWeb `sample-10BT` train parquet was found. The four available FineWeb-2 configs are not used.
- Source manifest: `/datastore/luannt/cache/datasets/r5_corpus_manifest.json`; committed copy: `reports/r5/r5_corpus_manifest.json`. Parquet files are under `/datastore/luannt/cache/datasets/wikimedia/wikipedia/20231101.<lang>/` and are the first lexicographic train shard listed for each config. Verify each file's byte size and SHA-256 against the manifest before reading; mismatch stops Job 1.
- Read the `text` column in parquet row order, from row 0 through that language's manifest `cutoff_row` inclusive. NFC-normalise; retain text with at least 200 characters. Do not read beyond the manifest cutoff.
- Before splitting, skip a document containing any exact substring from either exclusion set: (1) a non-empty line of at least 20 characters from any `prompt` record in `data/external/viLens-concepts/prompts/`, including study, test, few-shot and directions prompts; (2) any FLORES sentence used by the repository, sourced from `data/external/directions_flores.jsonl` and the five configured `data/external/flores_plus/dev_<code>.parquet` files. Record skip counts by reason and language. Do not write excluded source strings into reports or manifests.
- Per language, assign the first eligible documents in order to held-out until 262,144 Llama tokens are reached; following documents go to train until 13,107,200 Llama tokens are reached. Documents cannot occur in both splits. Count inserted Llama BOS tokens toward these budgets. If either split is short at the manifest cutoff, fail C0; do not read further without human approval.
- Tokenize each document with the frozen Llama tokenizer's BOS convention. Concatenate token IDs per language and split, chunk into length-1,024 sequences, and drop any final remainder. Expected per language: 256 held-out sequences and 12,800 train sequences. Save `uint32` arrays with shape `[n_seq, 1024]` to `/datastore/luannt/cache/datasets/r5_packed/llama/<lang>/{train,heldout}.npy`. Write `packed_manifest.json` with the exact title, input file size/hash, cutoff row, eligible document index ranges for each split, skipped document counts, token totals, sequence counts and each array's SHA-256; copy it to `reports/r5/packed_manifest.json`.
- Tokenizer: `meta-llama/Llama-3.2-3B` @ `13afe5124825b4f3751f836b40dafda64c1ed062`, loaded offline from `/datastore/shared/models`.
- Config keys: `r5.title`, `r5.model`, `r5.corpus`, `r5.packing`.

## B. Tuned-lens objective

- Capture the same block outputs as the raw lens in `src/vilens/lens.py` / P-L hooks, for layers ℓ = 1..N−1 with N = 28. Do not use Hugging Face `output_hidden_states`; layer N is identity at the model output.
- For each layer, use a trainable fp32 translator `h' = h + A_ℓ h + b_ℓ`, with `A_ℓ = 0`, `b_ℓ = 0` initially. This makes the initial tuned lens exactly the raw lens.
- Use the raw-lens frozen final RMSNorm and unembedding in fp32. Keep the Llama weights frozen and run its forward in bf16, matching P-L.
- For each sequence, let `p_N` be detached fp32 `log_softmax` of final model logits. Minimize the sum over layers of mean `KL(p_N || q_ℓ)` over non-BOS positions. Backpropagate each independent layer loss separately to bound memory.
- Config keys: `r5.lens`.

## C. Optimisation and training gate

- Seed: `20260925`. Named streams: `r5|shuffle` for within-language sequence order and `r5|init` for translator initialization.
- Run 250 optimizer steps. Default `tokens_per_step = 2^18 = 262,144`, or 256 length-1,024 sequences. If the five-step trial projects a full run over 36 hours, use `tokens_per_step = 2^17 = 131,072`, or 128 sequences, for the 250-step run. Record the selected value and projection.
- Language cycle (fixed):
  - Global sequence index i = 0, 1, 2, … across the whole run (not reset per step); language of sequence i = ["vi","en","zh","fr","id"][i mod 5]. Within a step, languages differ by at most one sequence, and every 5 steps the totals are exactly equal.
  - Within each language, sequences are drawn in the seeded shuffled order (stream "r5|shuffle"), without replacement:
    - at 2^18 tokens/step, 250 steps = 64,000 sequences = exactly 12,800 per language, i.e. one epoch;
    - at 2^17, the first 6,400 per language in that order are used.
  - Micro-batches take consecutive sequences in this global order.
- Gradient accumulation spans micro-batches that fit the `normal` slice. SGD: Nesterov momentum 0.9, initial learning rate 1.0, weight decay `1e-3`, linear decay to 0 over 250 steps, no warmup. Clip gradient norm to 1.0 per translator.
- After a five-step in-job trial, project the full-run wall time. If it is over 36 hours, use `tokens_per_step = 2^17` for the full training run; otherwise use `2^18`. The Slurm time limit is requested as 72:00:00 because it must be set before the in-job trial can produce a projection; the trial only selects `tokens_per_step`. If the job remains pending for more than two hours, report it without changing the request. If it times out or crashes, stop and ask before resubmitting with `--resume`.
- Every 25 completed optimizer steps, checkpoint translators, optimizer and scheduler states, RNG states, and the global sequence index under `results/r5/llama/ckpt/`; retain only the latest two checkpoints. `--resume` restores the latest valid checkpoint and continues deterministically. Test that a resumed tiny-model run reproduces the uninterrupted run's step-50 loss.
- One fallback only: if loss becomes NaN/inf or gate T1 fails, restart from scratch using Adam with learning rate `1e-3`, betas `(0.9, 0.999)`, and no weight decay; all other settings stay fixed. Report both attempts. If T1 still fails, stop before scoring.
- Save translators to `results/r5/llama/translators.pt` and a provenance sidecar with config hash, git commit, packed-manifest SHA-256, optimizer, steps and tokens seen. Save `reports/r5/R5_train_log.csv` with step, per-layer loss, learning rate and tokens. Both output title metadata and report table titles use the exact R5 title above.
- Config keys: `r5.optimization`, `r5.training`, `r5.fallback`, `r5.gates.t1`.

## D. Gate T1 (held-out)

- For every language and layer 1..27, calculate mean `KL(p_N || raw)` and `KL(p_N || tuned)` on held-out sequences. Bootstrap sequences with B = 1,000 and stream `r5|T1`; report 95% percentile CIs.
- T1 passes only if tuned mean KL is strictly less than raw mean KL at every language × layer. Write the T1 CSV and gate reason before exiting. A second failure after the one-time Adam fallback stops the job.
- Config keys: `r5.gates.t1`.

## E. Paired scoring and gate R0

- Re-run the Llama P-L primary teacher-forced scoring plan for repetition and translation, diacritic condition, few-shot set 1, including main and M1-extension items as in P-L. Preserve prompts, targets, distractors, variants, unit plan, batch composition and batch size. In one model forward, write both `lens="raw"` and `lens="tuned"` token log-probs in the P-L long schema plus a `lens` column under `results/r5/llama/`.
- R0 raw comparison: compare `lens="raw"` with stored P-L token log-probs. PASS when max absolute difference is ≤ `1e-4`. If > `1e-4` and ≤ `1e-2` (OPS-19 tolerance), report the value and continue; > `1e-2` stops the job. On a trial batch, zero translators and require tuned == raw exactly. Write the R0 CSV and gate reason before exiting.
- Config keys: `r5.scoring`, `r5.gates.r0`.

## F. Analysis and execution plan

- CPU analysis reuses `content_token_scores`, `matched_distractor_deltas`, `concept_rise_curves`, `maxima_by_language`, `decision_rule_quantities`, landmark functions, `_outcome_for_format`, and the existing post-hoc B regression/matched code. Do not reimplement them.
- On cf729, for lens `{raw,tuned}` × format `{repetition,translation}` × aggregation `{s,s1,s_plus,sequence_sum}`, report five-language `M_L`, `h1_q`, `h1_ratio`, `control_mean`, `h2_band_ratio`, lens-side H1/H2 flags, combined outcome using unchanged primary LA, and frozen primary outcome. Use concept bootstrap B = 1,000 with the corresponding registered streams suffixed by `|r5`.
- Report raw/tuned `L_concept` at 5%, 10%, and 20%, `L_peak`, `L_cross`, and rise curves per language × layer. Report paired tuned−raw contrasts for `h1_q`, `h1_ratio`, and each `M_L`, using identical concept bootstrap draws.
- Pre-registered reading for aggregation `s`, separately by format: “English dominance shrinks” iff the 95% CI of paired tuned−raw `h1_q` is entirely below zero; “grows” iff entirely above zero; otherwise “persists”. Report `s1` and `sequence_sum` as secondary. Also report tuned-only post-hoc B2 pooled models 1/2 and B3 matched comparisons.
- Every new output and table title includes exactly: `R5 tuned lens (registered check D8; run after OPS-47 reversal, after Checkpoint H)`. Frozen outputs, verdicts and analysis code paths remain unchanged; raw lens remains bit-identical. R5 is reported as a late registered robustness check.
- Job 1 is one `normal` Slurm job with a requested time limit of 72:00:00, stages in strict order: (a) verify source manifest and file hashes, pack, write C0 CSV and gate; (b) five-step trial, apply the 36-hour throughput rule, train, write T1 CSV and gate, including at most one Adam restart; (c) score, write R0 CSV and gate plus identity check. Each failed gate logs a reason and exits nonzero before later stages. Packing runs within this GPU allocation. Checkpoint every 25 optimizer steps, retain the latest two, and only resume after explicit human approval if the job times out or crashes. If pending over two hours, report without changing the request.
- Job 2 is a separate `small` CPU Slurm job for analysis F. Ask the human for its approval only after Job 1 has completed and its C0, T1 and R0 outputs all confirm PASS. No dependency chains. Before each submission, show the exact command, profile, estimated wall time / memory / VRAM and current `squeue`, then wait for explicit approval.
- Step 4 outputs: `reports/r5/R5_pack.csv`, `R5_train_log.csv`, `R5_T1_kl.csv`, `R5_R0_gate.csv`, `R5_rules.csv`, `R5_landmarks.csv`, `R5_curves.csv`, `R5_paired.csv`, `R5_reading.csv`, `R5_tokencount_regression.csv`, `R5_tokencount_matched.csv`, `R5_tuned_lens.md`; `paper/16_R5_tuned_lens.md` following paper/15 conventions with a five-line change list; and untracked `paper/r5_2026-10-22.tar.gz` containing the listed R5 reports, this spec and the paper file, excluding packed arrays and translators. Spot-check 15 CSV numbers.
- Config keys: `r5.analysis`, `r5.execution`, `r5.outputs`.

## Attempt 2 note — attempt 1 invalid (OPS-54, 2026-10-26)

R5 attempt 1 (Job 5300) is invalid: translators labelled 1–27 were trained/evaluated on block outputs 2–28 (off-by-one); training gradients were correctly averaged over non-BOS positions across 128 equal-size sequences, but the CSV summed 128 sequence means without dividing by 128 (layer-1 step-250 log 440.739 vs per-token mean ≈3.443). Its T1 failure (at label 27 = block 28) and the resulting Adam fallback are void; the one-time fallback remains unspent. Attempt 2 reruns the full registered procedure (SGD → T1 → fallback only if T1 genuinely fails → scoring/R0) with the same specification. Found before any tuned-lens scoring or analysis.

Attempt 2 reuses the attempt-1 SGD translators for blocks 2–27 (correctly trained, mislabelled) and trains block 1 under identical settings; equivalence rests on per-layer independence, verified by test `test_training_translators_are_independent_across_layers`.
