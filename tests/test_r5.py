"""Synthetic tests for the R5 tuned lens and corpus pipeline."""

from __future__ import annotations

import hashlib
import csv
import json
import logging
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from vilens.r5_data import R5_TITLE, exclusion_reason, pack_language, run_pack_stage
from vilens.hooks import record
from vilens.r5_runtime import WalltimeGuard, disk_check, ensure_stage_fits, job_deadline
from vilens.r5_training import _append_reused_attempt1_layers, _loss_and_backprop
from vilens.r5_scoring import _compare_raw_to_pl, verify_scoring_prerequisites
from vilens.r5_analysis import (
    _maxima_from_wide_rules,
    _rules_long_schema,
    reuse_analysis_config,
    smoke_analysis_config,
)
from vilens.io import LENS_COLUMNS
from vilens.lens import LensHead
from vilens.tuned_lens import (
    balanced_step_indices,
    block_output_for_label,
    capture_block_outputs,
    checkpoint_state,
    kl_p_to_q,
    latest_checkpoint,
    load_checkpoint,
    make_translator,
    restore_checkpoint,
    save_checkpoint,
    verify_manifest_files,
    sha256_file,
)


class _LinearReadout:
    """Tiny deterministic fp32 lens head for translator unit tests."""

    def __init__(self, width: int, vocab: int) -> None:
        self.weight = torch.nn.Parameter(torch.randn(vocab, width), requires_grad=False)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden.float(), self.weight)


class _TinyBlockLM(torch.nn.Module):
    """Small deterministic decoder-like model for registered layer mapping tests."""

    def __init__(self, width: int = 4, vocab: int = 13, n_layers: int = 4) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, width)
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(width, width) for _ in range(n_layers)]
        )
        self.unembedding = torch.nn.Linear(width, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        del attention_mask
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = torch.tanh(layer(hidden))
        return SimpleNamespace(logits=self.unembedding(hidden))


def _tiny_loaded_model(n_layers: int = 4) -> SimpleNamespace:
    model = _TinyBlockLM(n_layers=n_layers)
    return SimpleNamespace(
        model=model, layers=model.layers, n_layers=n_layers, d_model=4,
    )


def _tiny_lens_head(loaded: SimpleNamespace) -> LensHead:
    """Build the same fp32 final readout used by the raw lens for a tiny model."""
    return LensHead(
        torch.nn.Identity(), loaded.model.unembedding,
        mode="fp32", softcap=None, position_chunk=64,
    )


def test_zero_translator_is_raw_lens_bit_identical() -> None:
    """A zero affine translator leaves the raw readout exactly unchanged."""
    torch.manual_seed(4)
    hidden = torch.randn(7, 5)
    head = _LinearReadout(5, 11)
    translator = make_translator(5)
    raw = head.logits(hidden)
    tuned = head.logits(translator(hidden))
    assert torch.equal(raw, tuned)


def test_kl_p_to_q_toy_distributions() -> None:
    """KL is zero for equal distributions and positive for unequal distributions."""
    p = torch.log(torch.tensor([[0.25, 0.75]], dtype=torch.float32))
    q_equal = torch.log(torch.tensor([[0.25, 0.75]], dtype=torch.float32))
    q_other = torch.log(torch.tensor([[0.5, 0.5]], dtype=torch.float32))
    assert float(kl_p_to_q(p, q_equal)) == pytest.approx(0.0, abs=1e-7)
    assert float(kl_p_to_q(p, q_other)) == pytest.approx(0.130812, rel=1e-5)


def test_reuse_analysis_config_selects_attempt2_reuse_outputs() -> None:
    """The reuse analysis selects its own gate reports and paired-score directory."""
    cfg = {
        "r5": {
            "attempt2": {
                "reuse": {
                    "reports_dir": "reports/r5/attempt2_reuse",
                    "scoring_output_dir": "results/r5/llama/attempt2/scoring_reuse",
                }
            },
            "gates": {
                "c0": {"report": "reports/r5/attempt2/R5_pack.csv"},
                "t1": {"report": "reports/r5/attempt2/R5_T1_kl.csv"},
                "r0": {"report": "reports/r5/attempt2/R5_R0_gate.csv"},
            },
            "scoring": {"output_dir": "results/r5/llama/attempt2/scoring"},
            "analysis": {"outputs": {"araw_gate": "reports/r5/attempt2/R5_araw_gate.csv"}},
        }
    }
    selected = reuse_analysis_config(cfg)
    assert selected["r5"]["gates"]["c0"]["report"] == "reports/r5/attempt2_reuse/R5_pack.csv"
    assert selected["r5"]["gates"]["t1"]["report"] == "reports/r5/attempt2_reuse/R5_T1_kl.csv"
    assert selected["r5"]["gates"]["r0"]["report"] == "reports/r5/attempt2_reuse/R5_R0_gate.csv"
    assert selected["r5"]["scoring"]["output_dir"] == "results/r5/llama/attempt2/scoring_reuse"
    assert cfg["r5"]["gates"]["r0"]["report"] == "reports/r5/attempt2/R5_R0_gate.csv"


def test_r5_rules_long_schema_works_with_frozen_outcome_helper() -> None:
    """The R5 adapter satisfies the frozen helper's metric/value schema contract."""
    from importlib import import_module
    from vilens import env_guard

    # The analysis entrypoint's guard has already been exercised by the test process;
    # importing the frozen helper here must model its normal in-process stage call.
    passed = env_guard._PASSED_IN_PROCESS
    env_guard._PASSED_IN_PROCESS = True
    try:
        analyze_core = import_module("scripts.analyze_core")
    finally:
        env_guard._PASSED_IN_PROCESS = passed

    wide_rows = []
    for language in ("vi", "en", "zh", "fr", "id"):
        wide_rows.append({
            "model": "meta-llama/Llama-3.2-3B", "format": "repetition",
            "item_set": "cf729", "metric_variant": "s", "target_lang": language,
            "M_L": 0.3 if language == "en" else 0.2, "ci_low": 0.1, "ci_high": 0.4,
            "n_concepts": 729, "valid_draws": 1000,
        })
    wide_rows.append({
        "model": "meta-llama/Llama-3.2-3B", "format": "repetition",
        "item_set": "cf729", "metric_variant": "s", "target_lang": "__H1_H2__",
        "M_L": np.nan, "h1_q": 0.1, "h1_q_ci_low": 0.0, "h1_q_ci_high": 0.2,
        "h1_ratio": 1.2, "h1_ratio_ci_low": 1.0, "h1_ratio_ci_high": 1.4,
        "control_mean": 0.2, "control_mean_ci_low": 0.1, "control_mean_ci_high": 0.3,
        "h2_band_ratio": 1.5, "h2_band_ci_low": 1.2, "h2_band_ci_high": 1.8,
        "n_concepts": 729, "valid_draws": 1000,
    })
    long = _rules_long_schema(pd.DataFrame(wide_rows), model_revision="revision")
    assert {"metric", "value", "ci_low", "ci_high"}.issubset(long.columns)
    la = pd.DataFrame([
        {"model": "meta-llama/Llama-3.2-3B", "format": "repetition",
         "metric": "max_LA", "target_lang": lang, "value": 0.6,
         "la_evaluable": True}
        for lang in ("en", "zh", "fr", "id")
    ])
    assert analyze_core._outcome_for_format(
        long, la, model="meta-llama/Llama-3.2-3B", fmt="repetition", metric_variant="s"
    ) == "H1"


def test_smoke_analysis_config_redirects_every_output_and_bootstrap() -> None:
    """Smoke outputs are isolated and use the requested 20 bootstrap resamples."""
    cfg = {
        "analysis": {"bootstrap_resamples": 1000},
        "r5": {"analysis": {
            "bootstrap_resamples": 1000, "smoke_output_dir": "reports/r5/smoke",
            "outputs": {"rules": "reports/r5/attempt2/R5_rules.csv",
                        "araw_gate": "reports/r5/attempt2/R5_araw_gate.csv",
                        "report": "reports/r5/attempt2/R5_tuned_lens.md"},
        }},
    }
    smoke = smoke_analysis_config(cfg)
    assert smoke["analysis"]["bootstrap_resamples"] == 20
    assert smoke["r5"]["analysis"]["bootstrap_resamples"] == 20
    assert all(value.startswith("reports/r5/smoke/") for value in smoke["r5"]["analysis"]["outputs"].values())


def test_r5_lens_flags_read_maxima_from_wide_core_rules() -> None:
    """Lens flags use `_bootstrap_core`'s wide M_L rows, not a long metric field."""
    rules = pd.DataFrame([
        {"target_lang": language, "M_L": index / 10}
        for index, language in enumerate(("vi", "en", "zh", "fr", "id"), start=1)
    ] + [{"target_lang": "__H1_H2__", "M_L": np.nan}])
    assert _maxima_from_wide_rules(rules) == {
        "vi": 0.1, "en": 0.2, "zh": 0.3, "fr": 0.4, "id": 0.5,
    }


def test_layerwise_backward_matches_joint_backward() -> None:
    """Independent layer losses accumulate the same gradients as one joint loss."""
    torch.manual_seed(8)
    hidden = torch.randn(9, 4)
    teacher = torch.randn(9, 7)
    weights = torch.randn(3, 7, 4)
    biases = torch.randn(3, 7)
    layerwise = torch.nn.ModuleList([make_translator(4) for _ in range(3)])
    joint = torch.nn.ModuleList([make_translator(4) for _ in range(3)])
    for one, two in zip(layerwise, joint, strict=True):
        two.load_state_dict(one.state_dict())
    for index, translator in enumerate(layerwise):
        q = torch.nn.functional.linear(translator(hidden), weights[index], biases[index])
        kl_p_to_q(teacher, q).backward()
    joint_losses = []
    for index, translator in enumerate(joint):
        q = torch.nn.functional.linear(translator(hidden), weights[index], biases[index])
        joint_losses.append(kl_p_to_q(teacher, q))
    torch.stack(joint_losses).sum().backward()
    for one, two in zip(layerwise.parameters(), joint.parameters(), strict=True):
        assert torch.allclose(one.grad, two.grad, atol=1e-7, rtol=1e-6)


def test_registered_layer_labels_match_raw_lens_and_translator_inputs() -> None:
    """Each label maps to the same block output as lens.record, including trained inputs."""
    torch.manual_seed(15)
    loaded = _tiny_loaded_model(n_layers=4)
    head = _tiny_lens_head(loaded)
    ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.ones_like(ids)
    raw = record(
        loaded, ids, mask, positions=torch.arange(ids.shape[1]).unsqueeze(0)
    )
    block_outputs, final_logits = capture_block_outputs(loaded, ids, mask)
    assert torch.equal(raw.logits, final_logits)

    translators = torch.nn.ModuleList([make_translator(loaded.d_model) for _ in range(3)])
    for layer_label, translator in enumerate(translators, start=1):
        raw_layer_logits = head.logits(raw.resid[layer_label, 0, 1:])
        translated_layer_logits = head.logits(
            translator(block_output_for_label(block_outputs, layer_label)[0, 1:])
        )
        raw_logprobs = torch.nn.functional.log_softmax(raw_layer_logits.float(), dim=-1)
        tuned_logprobs = torch.nn.functional.log_softmax(translated_layer_logits.float(), dim=-1)
        assert torch.equal(raw_logprobs, tuned_logprobs)
    captured_inputs: list[torch.Tensor | None] = [None] * len(translators)
    handles = []
    for index, translator in enumerate(translators):
        handles.append(
            translator.register_forward_pre_hook(
                lambda _module, args, i=index: captured_inputs.__setitem__(i, args[0].detach().clone())
            )
        )
    optimizer = torch.optim.SGD(translators.parameters(), lr=0.01)
    try:
        _loss_and_backprop(
            loaded, head, translators, optimizer, ids.numpy()[0],
            sequence_scale=1.0, logit_position_chunk=64,
        )
    finally:
        for handle in handles:
            handle.remove()
    for index, observed in enumerate(captured_inputs, start=1):
        assert observed is not None
        assert torch.equal(observed, block_output_for_label(block_outputs, index)[0, 1:])


def test_training_loss_is_per_token_mean_and_microbatch_gradient_invariant() -> None:
    """Logged layer loss and accumulated gradients equal one full-token batch KL."""
    torch.manual_seed(18)
    loaded = _tiny_loaded_model(n_layers=3)
    head = _tiny_lens_head(loaded)
    sequences = np.asarray([
        [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8],
    ], dtype=np.uint32)
    accumulated = torch.nn.ModuleList([make_translator(loaded.d_model) for _ in range(2)])
    full_batch = torch.nn.ModuleList([make_translator(loaded.d_model) for _ in range(2)])
    for left, right in zip(accumulated, full_batch, strict=True):
        right.load_state_dict(left.state_dict())
    optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.01)
    logged = np.zeros(2, dtype=np.float64)
    for sequence in sequences:
        per_sequence = _loss_and_backprop(
            loaded, head, accumulated, optimizer, sequence,
            sequence_scale=1.0 / len(sequences), logit_position_chunk=64,
        )
        logged += np.asarray(per_sequence)
    logged /= len(sequences)

    ids = torch.as_tensor(sequences.astype(np.int64))
    residuals, final_logits = capture_block_outputs(loaded, ids, torch.ones_like(ids))
    reference_losses = []
    for layer_label, translator in enumerate(full_batch, start=1):
        hidden = block_output_for_label(residuals, layer_label)[:, 1:, :]
        q_logits = head.logits(translator(hidden))
        p_logits = final_logits[:, 1:, :]
        reference_loss = kl_p_to_q(p_logits, q_logits)
        reference_losses.append(reference_loss.detach().item())
        reference_loss.backward()
    np.testing.assert_allclose(logged, reference_losses, rtol=1e-6, atol=1e-7)
    for left, right in zip(accumulated.parameters(), full_batch.parameters(), strict=True):
        assert torch.allclose(left.grad, right.grad, atol=1e-7, rtol=1e-6)

    # T1 and training share the same KL primitive on the exact same logits and positions.
    layer = 1
    hidden = block_output_for_label(residuals, layer)[:, 1:, :]
    tuned_logits = head.logits(accumulated[layer - 1](hidden))
    training_reference = kl_p_to_q(final_logits[:, 1:, :], tuned_logits)
    t1_per_sequence = [
        kl_p_to_q(final_logits[row, 1:, :], tuned_logits[row])
        for row in range(len(sequences))
    ]
    t1_mean = torch.stack(t1_per_sequence).mean()
    assert torch.allclose(training_reference, t1_mean, atol=1e-7, rtol=1e-6)
    assert float(logged[layer - 1]) == pytest.approx(float(t1_mean.detach().item()), abs=1e-7)


def test_training_translators_are_independent_across_layers() -> None:
    """Joint SGD and SGD for one explicit layer produce the same selected translator."""
    torch.manual_seed(20260925)
    deterministic_before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    loaded = _tiny_loaded_model(n_layers=4)
    head = _tiny_lens_head(loaded)
    sequences = np.asarray([
        [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8],
    ], dtype=np.uint32)
    all_translators = torch.nn.ModuleList([make_translator(loaded.d_model) for _ in range(3)])
    selected_label = 2
    selected_only = torch.nn.ModuleList([make_translator(loaded.d_model)])
    selected_only[0].load_state_dict(all_translators[selected_label - 1].state_dict())
    all_optimizer = torch.optim.SGD(
        all_translators.parameters(), lr=1.0, momentum=0.9, nesterov=True, weight_decay=1e-3,
    )
    selected_optimizer = torch.optim.SGD(
        selected_only.parameters(), lr=1.0, momentum=0.9, nesterov=True, weight_decay=1e-3,
    )
    all_scheduler = torch.optim.lr_scheduler.LambdaLR(all_optimizer, lambda step: max(0.0, 1 - step / 6))
    selected_scheduler = torch.optim.lr_scheduler.LambdaLR(
        selected_optimizer, lambda step: max(0.0, 1 - step / 6),
    )
    for _step in range(6):
        all_optimizer.zero_grad(set_to_none=True)
        selected_optimizer.zero_grad(set_to_none=True)
        for sequence in sequences:
            _loss_and_backprop(
                loaded, head, all_translators, all_optimizer, sequence,
                sequence_scale=1.0 / len(sequences), logit_position_chunk=64,
            )
            _loss_and_backprop(
                loaded, head, selected_only, selected_optimizer, sequence,
                sequence_scale=1.0 / len(sequences), logit_position_chunk=64,
                layer_labels=[selected_label],
            )
        for translator in all_translators:
            torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(selected_only[0].parameters(), 1.0)
        all_optimizer.step()
        selected_optimizer.step()
        all_scheduler.step()
        selected_scheduler.step()
    for name, parameter in all_translators[selected_label - 1].named_parameters():
        other = dict(selected_only[0].named_parameters())[name]
        assert torch.equal(parameter, other) or torch.max(torch.abs(parameter - other)).item() <= 1e-7
    torch.use_deterministic_algorithms(deterministic_before)


def test_attempt1_reuse_maps_only_blocks_2_through_27() -> None:
    """Attempt-1 labels 1..26 become attempt-2 labels 2..27; label 27 is discarded."""
    torch.manual_seed(27)
    old = torch.nn.ModuleList([make_translator(4) for _ in range(27)])
    with torch.no_grad():
        for index, translator in enumerate(old):
            translator.A.fill_(index + 1)
            translator.b.fill_(index + 1)
    combined = torch.nn.ModuleList([make_translator(4)])
    with torch.no_grad():
        combined[0].A.fill_(99)
    _append_reused_attempt1_layers(combined, old.state_dict(), 4, device="cpu")
    assert len(combined) == 27
    for old_index in range(26):
        assert torch.equal(combined[old_index + 1].A, old[old_index].A)
        assert torch.equal(combined[old_index + 1].b, old[old_index].b)
    assert not torch.equal(combined[-1].A, old[-1].A)


def test_block1_resume_restores_checkpoint_into_selected_translator_only() -> None:
    """Block-1 checkpoints restore label 1 without requiring reused labels 2..27."""
    torch.manual_seed(31)
    trained = torch.nn.ModuleList([make_translator(4)])
    optimizer = torch.optim.SGD(trained.parameters(), lr=0.1, momentum=0.9, nesterov=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / 4))
    trained[0].A.sum().backward()
    optimizer.step()
    scheduler.step()
    state = checkpoint_state(
        trained, optimizer, scheduler, step=1, global_sequence_index=128,
        tokens_per_step=131072, extra={"optimizer_name": "sgd_block1", "trial_seconds_per_step": 1.0},
    )

    assembled = torch.nn.ModuleList([make_translator(4) for _ in range(27)])
    restore_optimizer = torch.optim.SGD(
        torch.nn.ModuleList([assembled[0]]).parameters(), lr=0.1, momentum=0.9, nesterov=True,
    )
    restore_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restore_optimizer, lambda step: max(0.0, 1 - step / 4),
    )
    next_step, sequence_index, tokens_per_step = restore_checkpoint(
        state, torch.nn.ModuleList([assembled[0]]), restore_optimizer, restore_scheduler,
    )
    assert (next_step, sequence_index, tokens_per_step) == (2, 128, 131072)
    assert torch.equal(assembled[0].A, trained[0].A)
    assert all(torch.count_nonzero(layer.A).item() == 0 for layer in assembled[1:])


@pytest.mark.parametrize("per_step", [128, 256])
def test_global_language_cycle_is_balanced(per_step: int) -> None:
    """Global cycling balances each step and yields equal totals in five steps."""
    languages = ["vi", "en", "zh", "fr", "id"]
    for start in (0, per_step * 5, per_step * 17):
        mapping = balanced_step_indices(start, per_step, languages)
        counts = [len(mapping[language]) for language in languages]
        assert max(counts) - min(counts) <= 1
    five_step = balanced_step_indices(0, per_step * 5, languages)
    assert [len(five_step[language]) for language in languages] == [per_step] * 5


def test_exclusion_filter_drops_injected_study_prompt_line() -> None:
    """An exact prompt-line substring triggers the study-prompt exclusion."""
    prompt_line = "A registered study prompt line longer than twenty characters."
    article = "context " + prompt_line + " unrelated corpus prose"
    assert exclusion_reason(article, [prompt_line], []) == "study_prompt"
    assert exclusion_reason("ordinary article text", [prompt_line], []) is None


def test_packed_heldout_and_train_documents_are_disjoint(tmp_path: Path) -> None:
    """Tiny parquet packing assigns each complete document to exactly one split."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    class TinyTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return ([128000] if add_special_tokens else []) + [1] * len(text)

    parquet = tmp_path / "tiny.parquet"
    pq.write_table(
        pa.table({"text": ["a" * 200, "b" * 200, "c" * 200]}), parquet
    )
    result = pack_language(
        parquet_path=parquet,
        cutoff_row=2,
        tokenizer=TinyTokenizer(),
        language="vi",
        prompt_lines=[],
        flores_sentences=[],
        heldout_budget=201,
        train_budget=201,
        sequence_length=1,
        output_dir=tmp_path / "packed",
    )
    heldout = {tuple(value) for value in result["heldout"]["document_ranges"]}
    train = {tuple(value) for value in result["train"]["document_ranges"]}
    assert heldout.isdisjoint(train)
    assert result["heldout"]["document_ranges"] == [[0, 0]]
    assert result["train"]["document_ranges"] == [[1, 1]]


def test_manifest_sha256_mismatch_fails(tmp_path: Path) -> None:
    """A modified source file is rejected before packing."""
    path = tmp_path / "shard.parquet"
    path.write_bytes(b"verified bytes")
    entry = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert verify_manifest_files({"files": [entry]})[0]["sha256"] == entry["sha256"]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_manifest_files({"files": [entry]})


def test_disk_check_timeouts_warn_and_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A df exception and a du timeout exit status warn without stopping the job."""

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "df" in command:
            raise subprocess.TimeoutExpired(command, timeout=20)
        return subprocess.CompletedProcess(command, 124, "", "timed out")

    monkeypatch.setattr("vilens.r5_runtime.subprocess.run", fake_run)
    with caplog.at_level(logging.WARNING, logger="r5.pipeline"):
        disk_check("test", cwd=tmp_path)

    assert "datastore df timed out; continuing" in caplog.text
    assert "home du failed (124); continuing" in caplog.text


def test_pack_stage_reuses_hash_verified_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A complete packed manifest reuses verified arrays without loading a tokenizer."""
    from vilens import models

    languages = ["vi", "en", "zh", "fr", "id"]
    sequence_length = 2
    expected_sequences = {"heldout": 1, "train": 2}
    tokenizer_cfg = {"hf_id": "tiny/llama", "revision": "abc123"}
    output_dir = tmp_path / "packed"
    source_shard = tmp_path / "source.parquet"
    source_shard.write_bytes(b"pinned corpus shard bytes")
    source_manifest = {
        "files": [{
            "path": str(source_shard),
            "size_bytes": source_shard.stat().st_size,
            "sha256": hashlib.sha256(source_shard.read_bytes()).hexdigest(),
        }]
    }
    source_manifest_path = tmp_path / "r5_corpus_manifest.json"
    source_manifest_path.write_text(json.dumps(source_manifest), encoding="utf-8")
    committed_manifest_path = tmp_path / "committed_manifest.json"
    committed_manifest_path.write_bytes(source_manifest_path.read_bytes())

    packed_languages: dict[str, dict[str, object]] = {}
    for language in languages:
        language_dir = output_dir / language
        language_dir.mkdir(parents=True)
        split_entries: dict[str, object] = {}
        for split, n_sequences in expected_sequences.items():
            path = language_dir / f"{split}.npy"
            values = np.full((n_sequences, sequence_length), len(language), dtype=np.uint32)
            np.save(path, values, allow_pickle=False)
            split_entries[split] = {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sequences": n_sequences,
                "document_ranges": [[0, 0]] if split == "heldout" else [[1, 1]],
            }
        packed_languages[language] = {
            **split_entries,
            "documents_used": 2,
            "skip_counts": {"study_prompt": 1, "flores": 2},
        }
    report_manifest = tmp_path / "reports/r5/packed_manifest.json"
    report_manifest.parent.mkdir(parents=True)
    report_manifest.write_text(
        json.dumps({
            "title": R5_TITLE,
            "corpus_manifest_sha256": hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
            "tokenizer": tokenizer_cfg,
            "sequence_length": sequence_length,
            "languages": packed_languages,
        }),
        encoding="utf-8",
    )
    cfg = {
        "r5": {
            "corpus": {
                "manifest": str(source_manifest_path),
                "committed_manifest": "committed_manifest.json",
                "languages": languages,
            },
            "tokenizers": {"llama": tokenizer_cfg},
            "packing": {
                "output_dir": str(output_dir),
                "report_manifest": "reports/r5/packed_manifest.json",
                "sequence_length": sequence_length,
                "expected_sequences": expected_sequences,
            },
            "gates": {"c0": {"report": "reports/r5/R5_pack.csv"}},
        }
    }

    def fail_if_tokenizer_loads(*args: object, **kwargs: object) -> object:
        raise AssertionError("reuse path must not load tokenizer or repack")

    monkeypatch.setattr(models, "load_tokenizer", fail_if_tokenizer_loads)
    result = run_pack_stage(cfg, tmp_path)

    assert result["reused"] is True
    with (tmp_path / "reports/r5/R5_pack.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(languages)
    assert {row["gate"] for row in rows} == {"PASS (reused)"}
    assert {row["reused"] for row in rows} == {"true"}


def _run_tiny_steps(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    start: int,
    end: int,
) -> float:
    """Run deterministic random minibatches and return the last step's loss."""
    loss_value = float("nan")
    for _step in range(start, end + 1):
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(5, 3)
        targets = torch.randn(5, 2)
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_value = float(loss.detach())
    return loss_value


def test_checkpoint_resume_reproduces_uninterrupted_step_50_loss(tmp_path: Path) -> None:
    """Restored model, optimizer, scheduler and RNG reproduce tiny step-50 loss."""
    torch.manual_seed(2026)
    full = torch.nn.Linear(3, 2)
    full_opt = torch.optim.SGD(full.parameters(), lr=0.2, momentum=0.9, nesterov=True)
    full_sched = torch.optim.lr_scheduler.LambdaLR(full_opt, lambda step: 1.0 - step / 50)
    expected_loss = _run_tiny_steps(full, full_opt, full_sched, 1, 50)

    torch.manual_seed(2026)
    partial = torch.nn.Linear(3, 2)
    partial_opt = torch.optim.SGD(partial.parameters(), lr=0.2, momentum=0.9, nesterov=True)
    partial_sched = torch.optim.lr_scheduler.LambdaLR(partial_opt, lambda step: 1.0 - step / 50)
    _run_tiny_steps(partial, partial_opt, partial_sched, 1, 25)
    state = checkpoint_state(
        partial, partial_opt, partial_sched, step=25,
        global_sequence_index=125, tokens_per_step=5,
    )
    saved = save_checkpoint(tmp_path / "ckpt", state, keep_latest=2)

    torch.manual_seed(999)
    resumed = torch.nn.Linear(3, 2)
    resumed_opt = torch.optim.SGD(resumed.parameters(), lr=0.2, momentum=0.9, nesterov=True)
    resumed_sched = torch.optim.lr_scheduler.LambdaLR(resumed_opt, lambda step: 1.0 - step / 50)
    restored = load_checkpoint(saved)
    next_step, sequence_index, tokens = restore_checkpoint(
        restored, resumed, resumed_opt, resumed_sched
    )
    assert (next_step, sequence_index, tokens) == (26, 125, 5)
    observed_loss = _run_tiny_steps(resumed, resumed_opt, resumed_sched, next_step, 50)
    assert observed_loss == expected_loss


def test_optimizer_checkpoint_pruning_is_run_local_and_keeps_final(tmp_path: Path) -> None:
    """Adam checkpoint pruning cannot delete SGD files; a final checkpoint is retained."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    root = tmp_path / "attempt2" / "ckpt"
    sgd_dir, adam_dir = root / "sgd", root / "adam"
    sgd_paths = []
    for step in (10, 20, 30):
        state = checkpoint_state(
            model, optimizer, scheduler, step=step, global_sequence_index=step,
            tokens_per_step=8, extra={"optimizer_name": "sgd"},
        )
        sgd_paths.append(save_checkpoint(sgd_dir, state, keep_latest=2))
    sgd_kept_before = {path.name for path in sgd_dir.glob("*.pt")}
    adam_paths = []
    for step in (10, 20, 30):
        state = checkpoint_state(
            model, optimizer, scheduler, step=step, global_sequence_index=step,
            tokens_per_step=8, extra={"optimizer_name": "adam"},
        )
        adam_paths.append(save_checkpoint(adam_dir, state, keep_latest=2))
    assert {path.name for path in sgd_dir.glob("*.pt")} == sgd_kept_before
    assert {path.name for path in adam_dir.glob("*.pt")} == {"step_0020.pt", "step_0030.pt"}
    final_state = checkpoint_state(
        model, optimizer, scheduler, step=40, global_sequence_index=40,
        tokens_per_step=8, extra={"optimizer_name": "adam"},
    )
    final_path = save_checkpoint(adam_dir, final_state, keep_latest=2, final=True)
    for step in (50, 60, 70):
        state = checkpoint_state(
            model, optimizer, scheduler, step=step, global_sequence_index=step,
            tokens_per_step=8, extra={"optimizer_name": "adam"},
        )
        save_checkpoint(adam_dir, state, keep_latest=2)
    assert final_path.is_file()
    assert latest_checkpoint(adam_dir) == final_path


def test_adam_resume_reproduces_uninterrupted_tiny_step_50_loss(tmp_path: Path) -> None:
    """Adam optimizer/scheduler/RNG state resumes to the same deterministic step-50 loss."""
    torch.manual_seed(20261026)
    full = torch.nn.Linear(3, 2)
    full_opt = torch.optim.Adam(full.parameters(), lr=0.003, betas=(0.9, 0.999))
    full_sched = torch.optim.lr_scheduler.LambdaLR(full_opt, lambda step: 1.0 - step / 50)
    expected_loss = _run_tiny_steps(full, full_opt, full_sched, 1, 50)

    torch.manual_seed(20261026)
    partial = torch.nn.Linear(3, 2)
    partial_opt = torch.optim.Adam(partial.parameters(), lr=0.003, betas=(0.9, 0.999))
    partial_sched = torch.optim.lr_scheduler.LambdaLR(partial_opt, lambda step: 1.0 - step / 50)
    _run_tiny_steps(partial, partial_opt, partial_sched, 1, 25)
    state = checkpoint_state(
        partial, partial_opt, partial_sched, step=25,
        global_sequence_index=125, tokens_per_step=5,
        extra={"optimizer_name": "adam"},
    )
    saved = save_checkpoint(tmp_path / "ckpt/adam", state, keep_latest=2)

    torch.manual_seed(99)
    resumed = torch.nn.Linear(3, 2)
    resumed_opt = torch.optim.Adam(resumed.parameters(), lr=0.003, betas=(0.9, 0.999))
    resumed_sched = torch.optim.lr_scheduler.LambdaLR(resumed_opt, lambda step: 1.0 - step / 50)
    next_step, _, _ = restore_checkpoint(
        load_checkpoint(saved), resumed, resumed_opt, resumed_sched
    )
    observed_loss = _run_tiny_steps(resumed, resumed_opt, resumed_sched, next_step, 50)
    assert observed_loss == expected_loss


def test_walltime_guard_uses_mock_clock_and_deadline_fallback() -> None:
    """A mocked clock deterministically triggers the guard and TIME fallback parses."""
    with pytest.raises(WalltimeGuard, match="WALLTIME_GUARD stage=train"):
        ensure_stage_fits(
            deadline_epoch=20_000.0, stage="train", projected_seconds=3_000,
            safety_seconds=1_200, now=lambda: 16_000.0,
        )
    assert ensure_stage_fits(
        deadline_epoch=20_000.0, stage="train", projected_seconds=2_000,
        safety_seconds=1_200, now=lambda: 16_000.0,
    ) == 4_000.0

    def unavailable_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "unavailable")

    deadline, source = job_deadline(
        job_id="123", requested_time="72:00:00", start_epoch=10_000.0,
        runner=unavailable_runner,
    )
    assert deadline == 10_000.0 + 72 * 3600
    assert source == "requested_TIME_fallback"


def test_scoring_only_prerequisites_verify_t1_c0_and_translator_provenance(
    tmp_path: Path,
) -> None:
    """Scoring restart requires complete passing gates and matching saved hashes."""
    root = tmp_path
    (root / "configs").mkdir()
    config_path = root / "configs/experiments.yaml"
    config_path.write_text("test config\n", encoding="utf-8")
    languages = ["vi", "en"]
    c0_path = root / "reports/r5/C0.csv"
    c0_path.parent.mkdir(parents=True)
    with c0_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["language", "gate"])
        writer.writeheader()
        writer.writerows([{"language": lang, "gate": "PASS"} for lang in languages])
    t1_path = root / "reports/r5/T1.csv"
    with t1_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["language", "layer", "optimizer", "gate"])
        writer.writeheader()
        writer.writerows(
            {"language": lang, "layer": layer, "optimizer": "sgd", "gate": "PASS"}
            for lang in languages for layer in (1, 2)
        )

    packed_dir = root / "packed"
    packed: dict[str, dict[str, dict[str, str]]] = {}
    for lang in languages:
        packed[lang] = {}
        for split in ("heldout", "train"):
            path = packed_dir / lang / f"{split}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.zeros((1, 2), dtype=np.uint32))
            packed[lang][split] = {"path": str(path), "sha256": sha256_file(path)}
    packed_manifest_path = root / "reports/r5/packed.json"
    packed_manifest_path.write_text(json.dumps({"languages": packed}), encoding="utf-8")

    translator_path = root / "results/translators_sgd.pt"
    translator_path.parent.mkdir(parents=True)
    translator_path.write_bytes(b"tiny translator bundle")
    provenance_path = root / "results/translators_sgd.provenance.json"
    provenance_path.write_text(json.dumps({
        "attempt": 2,
        "optimizer": "sgd",
        "t1_status": "PASS",
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "packed_manifest_sha256": sha256_file(packed_manifest_path),
        "translators_sha256": sha256_file(translator_path),
    }), encoding="utf-8")
    cfg = {"r5": {
        "corpus": {"languages": languages},
        "model": {"n_layers": 3},
        "gates": {"c0": {"report": "reports/r5/C0.csv"},
                  "t1": {"report": "reports/r5/T1.csv"}},
        "packing": {"report_manifest": "reports/r5/packed.json"},
        "training": {
            "translators_template": "results/translators_{optimizer}.pt",
            "provenance_template": "results/translators_{optimizer}.provenance.json",
        },
    }}
    assert verify_scoring_prerequisites(cfg, repo_root=root)["translators"] == translator_path

    t1_path.write_text(t1_path.read_text(encoding="utf-8").replace(",PASS", ",FAIL"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="every expected T1 row to PASS"):
        verify_scoring_prerequisites(cfg, repo_root=root)


def test_r0_smoke_comparison_accepts_exact_keyed_p_l_subset(tmp_path: Path) -> None:
    """The two-batch R0 smoke compares only its rows against the stored full unit."""
    rows = []
    for concept_id, value in (("c1", -0.2), ("c2", -0.4)):
        rows.append({
            "model": "llama", "model_revision": "rev", "pass": "pl",
            "format": "repetition", "condition": "diac", "fewshot_set": 1,
            "concept_id": concept_id, "target_lang": "vi", "target_variant": "default",
            "role": "correct", "ref_concept_id": "c1", "tok_idx": 0,
            "token_id": 7, "is_content": True, "layer": 2,
            "metric": "lens_logprob", "value": value,
        })
    stored_path = tmp_path / "pl.parquet"
    pd.DataFrame(rows, columns=LENS_COLUMNS).to_parquet(stored_path, index=False)
    subset = pd.DataFrame([rows[1]], columns=LENS_COLUMNS)
    subset["lens"] = "raw"
    assert _compare_raw_to_pl(subset, stored_path, allow_subset=True) == 0.0
    with pytest.raises(ValueError, match="row count differs"):
        _compare_raw_to_pl(subset, stored_path)
