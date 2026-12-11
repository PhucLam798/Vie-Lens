"""R5 tuned-lens objective, optimization loop, checkpointing and T1 gate."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .lens import LensHead
from .r5_data import R5_TITLE
from .r5_runtime import WalltimeGuard, ensure_stage_fits
from .tuned_lens import (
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
    sha256_file,
)


def _rng(seed: int, stream: str) -> np.random.Generator:
    """Create an isolated generator using the repository's named-stream scheme."""
    return np.random.default_rng([int(seed), zlib.crc32(stream.encode("utf-8"))])


def _seed_torch_stream(seed: int, stream: str) -> None:
    """Seed translator initialization from a named, independent registered stream."""
    import torch

    value = int(_rng(seed, stream).integers(0, 2**63 - 1, dtype=np.int64))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _utc() -> str:
    """Return a UTC timestamp for R5 provenance."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _optimizer(name: str, translators: Any, cfg: Mapping[str, Any]) -> Any:
    """Create the registered optimizer or the single fallback optimizer."""
    import torch

    if name == "sgd":
        opt = cfg["r5"]["optimization"]
        return torch.optim.SGD(
            translators.parameters(), lr=float(opt["lr"]), momentum=float(opt["momentum"]),
            nesterov=bool(opt["nesterov"]), weight_decay=float(opt["weight_decay"]),
        )
    fallback = cfg["r5"]["fallback"]
    return torch.optim.Adam(
        translators.parameters(), lr=float(fallback["lr"]),
        betas=tuple(float(value) for value in fallback["betas"]),
        weight_decay=float(fallback["weight_decay"]),
    )


def _scheduler(optimizer: Any, steps: int) -> Any:
    """Create a linear learning-rate decay with no warmup."""
    import torch

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1.0 - step / steps))


def _load_training_arrays(cfg: Mapping[str, Any], language: str) -> np.ndarray:
    """Open the committed-by-hash R5 training sequence array as a read-only memmap."""
    path = Path(cfg["r5"]["packing"]["output_dir"]) / language / "train.npy"
    array_value = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = int(cfg["r5"]["packing"]["expected_sequences"]["train"])
    length = int(cfg["r5"]["packing"]["sequence_length"])
    if array_value.dtype != np.uint32 or array_value.shape != (expected, length):
        raise ValueError(f"R5 packed training array has wrong shape/dtype: {language} {array_value.shape} {array_value.dtype}")
    return array_value


def _verify_packed_arrays(cfg: Mapping[str, Any], repo_root: Path) -> None:
    """Verify C0 and every packed array hash before loading model weights."""
    r5 = cfg["r5"]
    c0 = pd.read_csv(repo_root / r5["gates"]["c0"]["report"])
    if not c0["gate"].astype(str).isin({"PASS", "PASS (reused)"}).all():
        raise RuntimeError("R5 training requires every C0 language gate to PASS")
    with (repo_root / r5["packing"]["report_manifest"]).open("r", encoding="utf-8") as stream:
        packed = json.load(stream)
    for language, language_data in packed["languages"].items():
        for split in ("heldout", "train"):
            entry = language_data[split]
            path = Path(entry["path"])
            if not path.is_file() or sha256_file(path) != str(entry["sha256"]):
                raise ValueError(f"R5 packed array hash mismatch: {language}/{split}")


def _step_sequences(
    *,
    arrays: Mapping[str, np.ndarray],
    permutations: Mapping[str, np.ndarray],
    languages: Sequence[str],
    global_start: int,
    sequence_count: int,
) -> list[tuple[str, int, np.ndarray]]:
    """Resolve one run-global balanced span to the language-specific shuffled arrays."""
    offsets = balanced_step_indices(global_start, sequence_count, languages)
    per_language_cursor = {language: 0 for language in languages}
    result: list[tuple[str, int, np.ndarray]] = []
    for global_index in range(global_start, global_start + sequence_count):
        language = languages[global_index % len(languages)]
        local_index = offsets[language][per_language_cursor[language]]
        per_language_cursor[language] += 1
        shuffled_index = int(permutations[language][local_index])
        result.append((language, shuffled_index, np.asarray(arrays[language][shuffled_index])))
    return result


def _loss_and_backprop(
    loaded: Any,
    lens_head: LensHead,
    translators: Any,
    optimizer: Any,
    sequence: np.ndarray,
    *,
    sequence_scale: float,
    logit_position_chunk: int,
    layer_labels: Sequence[int] | None = None,
) -> list[float]:
    """Backpropagate each layer's non-BOS token-mean KL for one sequence."""
    import torch

    device = next(loaded.model.parameters()).device
    input_ids = torch.as_tensor(np.array(sequence, copy=True), device=device, dtype=torch.long).unsqueeze(0)
    mask = torch.ones_like(input_ids)
    residuals, final_logits = capture_block_outputs(loaded, input_ids, mask)
    positions = int(input_ids.shape[1]) - 1
    if positions <= 0:
        raise ValueError("R5 training sequence must contain a BOS and at least one target token")
    values: list[float] = []
    labels = list(layer_labels) if layer_labels is not None else list(range(1, len(translators) + 1))
    if len(labels) != len(translators):
        raise ValueError("R5 translator count must match its explicit layer labels")
    for layer_label, translator in zip(labels, translators, strict=True):
        hidden = block_output_for_label(residuals, layer_label)[0, 1:, :]
        weighted_loss = 0.0
        for start in range(0, positions, logit_position_chunk):
            end = min(start + logit_position_chunk, positions)
            q_logits = lens_head.logits(translator(hidden[start:end]))
            p_logits = final_logits[0, start + 1:end + 1]
            chunk_mean_kl = kl_p_to_q(logits_p=p_logits, logits_q=q_logits)
            chunk_weight = (end - start) / positions
            loss = chunk_mean_kl * chunk_weight * sequence_scale
            loss.backward()
            weighted_loss += float(chunk_mean_kl.detach().item()) * chunk_weight
            del q_logits, p_logits, chunk_mean_kl, loss
        values.append(weighted_loss)
    del residuals, final_logits
    return values


def _trial_projection(
    loaded: Any, lens_head: LensHead, cfg: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
    permutations: Mapping[str, np.ndarray], device: Any,
) -> tuple[int, float]:
    """Time five representative sequence forwards and project the 250-step run."""
    import torch

    opt_cfg = cfg["r5"]["optimization"]
    languages = list(cfg["r5"]["corpus"]["languages"])
    sequence_count = int(opt_cfg["default_tokens_per_step"]) // int(cfg["r5"]["packing"]["sequence_length"])
    trial_translators = torch.nn.ModuleList(
        [make_translator(loaded.d_model, device=device) for _ in range(loaded.n_layers - 1)]
    )
    trial_optimizer = _optimizer("sgd", trial_translators, cfg)
    trial_scheduler = _scheduler(trial_optimizer, int(opt_cfg["steps"]))
    sample = _step_sequences(
        arrays=arrays, permutations=permutations, languages=languages,
        global_start=0, sequence_count=sequence_count,
    )
    started = time.monotonic()
    for _step in range(int(opt_cfg["throughput_trial_steps"])):
        trial_optimizer.zero_grad(set_to_none=True)
        for _lang, _idx, sequence in sample:
            _loss_and_backprop(
                loaded, lens_head, trial_translators, trial_optimizer, sequence,
                sequence_scale=1.0 / sequence_count,
                logit_position_chunk=int(cfg["r5"]["lens"].get("position_chunk", 64)),
            )
        for translator in trial_translators:
            torch.nn.utils.clip_grad_norm_(translator.parameters(), float(opt_cfg["max_grad_norm"]))
        trial_optimizer.step()
        trial_scheduler.step()
    elapsed = time.monotonic() - started
    projected_hours = elapsed / int(opt_cfg["throughput_trial_steps"]) * int(opt_cfg["steps"]) / 3600.0
    selected_tokens = int(
        opt_cfg["fallback_tokens_per_step"]
        if projected_hours > float(opt_cfg["throughput_threshold_hours"])
        else opt_cfg["default_tokens_per_step"]
    )
    return selected_tokens, projected_hours


def _train_full(
    *,
    loaded: Any,
    lens_head: LensHead,
    cfg: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    permutations: Mapping[str, np.ndarray],
    optimizer_name: str,
    resume: bool,
    selected_tokens: int,
    projected_hours: float,
    attempts: Sequence[Mapping[str, Any]],
    train_log: list[dict[str, Any]],
    deadline_epoch: float | None,
) -> tuple[Any, int, int]:
    """Train one optimizer run with run-local checkpoints and an allocation-time guard."""
    import torch

    r5 = cfg["r5"]
    opt_cfg = r5["optimization"]
    languages = list(r5["corpus"]["languages"])
    device = next(loaded.model.parameters()).device
    _seed_torch_stream(int(opt_cfg["seed"]), str(opt_cfg["init_stream"]))
    translators = torch.nn.ModuleList(
        [make_translator(loaded.d_model, device=device) for _ in range(loaded.n_layers - 1)]
    )
    optimizer = _optimizer(optimizer_name, translators, cfg)
    scheduler = _scheduler(optimizer, int(opt_cfg["steps"]))
    step_start = 1
    global_sequence_index = 0
    checkpoint_dir = Path(r5["optimization"]["checkpoint_dir"]) / optimizer_name
    checkpoint = latest_checkpoint(checkpoint_dir) if resume else None
    if resume and checkpoint is None:
        raise FileNotFoundError(f"R5 resume requested but no {optimizer_name} checkpoint exists")
    if checkpoint is not None:
        state = load_checkpoint(checkpoint, map_location=device)
        if str(state.get("extra", {}).get("optimizer_name")) != optimizer_name:
            raise ValueError("R5 checkpoint optimizer does not match requested resume mode")
        step_start, global_sequence_index, selected_tokens = restore_checkpoint(
            state, translators, optimizer, scheduler
        )
    step_sequences = selected_tokens // int(r5["packing"]["sequence_length"])
    logit_chunk = int(r5["lens"].get("position_chunk", 64))
    total_steps = int(opt_cfg["steps"])
    checkpoint_every = int(opt_cfg["checkpoint_every_steps"])
    attempt2 = r5["attempt2"]
    seconds_per_step = float(attempt2["projections"]["seconds_per_step"])
    logger = logging.getLogger("r5.pipeline")

    def save_state(step_value: int, *, final: bool = False) -> None:
        state = checkpoint_state(
            translators, optimizer, scheduler, step=step_value,
            global_sequence_index=global_sequence_index, tokens_per_step=selected_tokens,
            extra={
                "title": R5_TITLE,
                "optimizer_name": optimizer_name,
                "trial_projection_hours": float(projected_hours),
                "attempts": list(attempts),
            },
        )
        save_checkpoint(
            checkpoint_dir, state,
            keep_latest=int(opt_cfg["checkpoint_keep_latest"]),
            final=final,
        )

    for step in range(step_start, total_steps + 1):
        if deadline_epoch is not None:
            projected_remaining = (total_steps - step + 1) * seconds_per_step
            try:
                ensure_stage_fits(
                    deadline_epoch=deadline_epoch,
                    stage=f"{optimizer_name}_training",
                    projected_seconds=projected_remaining,
                    safety_seconds=float(attempt2["walltime_safety_seconds"]),
                )
            except WalltimeGuard as exc:
                save_state(step - 1)
                _write_train_log(Path(r5["training"]["log"]), train_log)
                logger.warning("%s", exc)
                raise
        optimizer.zero_grad(set_to_none=True)
        examples = _step_sequences(
            arrays=arrays, permutations=permutations, languages=languages,
            global_start=global_sequence_index, sequence_count=step_sequences,
        )
        layer_loss_sums = np.zeros(loaded.n_layers - 1, dtype=np.float64)
        for _language, _sequence_index, sequence in examples:
            losses = _loss_and_backprop(
                loaded, lens_head, translators, optimizer, sequence,
                sequence_scale=1.0 / step_sequences,
                logit_position_chunk=logit_chunk,
            )
            layer_loss_sums += np.asarray(losses)
        for translator in translators:
            torch.nn.utils.clip_grad_norm_(translator.parameters(), float(opt_cfg["max_grad_norm"]))
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all().item() for parameter in translators.parameters()):
            raise FloatingPointError(f"R5 non-finite gradient at step {step}")
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        global_sequence_index += step_sequences
        # Each sequence contributes a token mean; average the equally sized sequences.
        layer_means = (layer_loss_sums / step_sequences).tolist()
        for layer, loss_value in enumerate(layer_means, start=1):
            train_log.append({
                "table_title": R5_TITLE,
                "run": optimizer_name,
                "step": step,
                "layer": layer,
                "loss": loss_value,
                "lr": learning_rate,
                "tokens": selected_tokens * step,
                "event": "step",
                "note": "",
            })
        _write_train_log(Path(r5["training"]["log"]), train_log)
        if not np.isfinite(layer_means).all():
            raise FloatingPointError(f"R5 non-finite loss at step {step}")
        if step == total_steps:
            save_state(step, final=True)
        elif step % checkpoint_every == 0:
            save_state(step)
    return translators, global_sequence_index, selected_tokens


ATTEMPT1_SGD_CHECKPOINT = Path("results/r5/llama/ckpt/step_0250.pt")
ATTEMPT1_SGD_SHA256 = "923459eb0c805022d8b6f55d108409c4abe9e0c3597a0855e351ce95238a009b"


def _append_reused_attempt1_layers(
    translators: Any, old_state: Mapping[str, Any], hidden_size: int, *, device: Any,
) -> None:
    """Append attempt-1 labels 1..26 as new labels 2..27, discarding old label 27."""
    for old_label in range(1, 27):
        translator = make_translator(hidden_size, device=device)
        translator.load_state_dict({
            "A": old_state[f"{old_label - 1}.A"],
            "b": old_state[f"{old_label - 1}.b"],
        })
        translators.append(translator)


def _train_reused_block1(
    *, loaded: Any, lens_head: LensHead, cfg: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray], permutations: Mapping[str, np.ndarray],
    resume: bool, deadline_epoch: float | None,
) -> tuple[Any, int, int, float]:
    """Train only label 1, timing three steps and reusing attempt-1 labels 1..26 as 2..27."""
    import torch

    r5 = cfg["r5"]
    opt_cfg = r5["optimization"]
    attempt2 = r5["attempt2"]
    languages = list(r5["corpus"]["languages"])
    device = next(loaded.model.parameters()).device
    selected_tokens = int(attempt2["tokens_per_step"])
    sequence_length = int(r5["packing"]["sequence_length"])
    step_sequences = selected_tokens // sequence_length
    total_steps = int(opt_cfg["steps"])
    logit_chunk = int(r5["lens"].get("position_chunk", 64))
    reuse_cfg = attempt2["reuse"]
    trial_steps = int(reuse_cfg["trials_for_projection"])
    checkpoint_dir = Path(reuse_cfg["block1_checkpoint_dir"])
    checkpoint = latest_checkpoint(checkpoint_dir) if resume else None
    if resume and checkpoint is None:
        raise FileNotFoundError("R5 block-1 resume requested but no checkpoint exists")

    _seed_torch_stream(int(opt_cfg["seed"]), str(opt_cfg["init_stream"]))
    block1 = torch.nn.ModuleList([make_translator(loaded.d_model, device=device)])
    optimizer = _optimizer("sgd", block1, cfg)
    scheduler = _scheduler(optimizer, total_steps)
    step_start, global_sequence_index = 1, 0
    old_path = Path(reuse_cfg.get("attempt1_checkpoint", ATTEMPT1_SGD_CHECKPOINT))
    observed_sha = sha256_file(old_path)
    expected_sha = str(reuse_cfg.get("attempt1_checkpoint_sha256", ATTEMPT1_SGD_SHA256))
    if observed_sha != expected_sha:
        raise ValueError(f"Attempt-1 SGD checkpoint SHA-256 mismatch: {observed_sha}")
    old_state = load_checkpoint(old_path, map_location="cpu")
    if int(old_state.get("step", -1)) != total_steps:
        raise ValueError("Attempt-1 SGD checkpoint is not at the registered final step")
    if old_state.get("extra", {}).get("optimizer_name") != "sgd":
        raise ValueError("Attempt-1 checkpoint optimizer is not SGD")
    if int(old_state.get("tokens_per_step", -1)) != selected_tokens:
        raise ValueError("Attempt-1 checkpoint used a different tokens_per_step")
    old_translators = old_state.get("translators", {})
    if not all(f"{index}.{name}" in old_translators for index in range(26) for name in ("A", "b")):
        raise ValueError("Attempt-1 checkpoint lacks the 26 reusable translator states")
    _append_reused_attempt1_layers(block1, old_translators, loaded.d_model, device=device)
    del old_state, old_translators
    if checkpoint is not None:
        state = load_checkpoint(checkpoint, map_location=device)
        if state.get("extra", {}).get("optimizer_name") != "sgd_block1":
            raise ValueError("R5 block-1 checkpoint has the wrong optimizer identity")
        step_start, global_sequence_index, selected_tokens = restore_checkpoint(
            state, torch.nn.ModuleList([block1[0]]), optimizer, scheduler
        )
        step_sequences = selected_tokens // sequence_length
        trial_seconds_per_step = float(state["extra"]["trial_seconds_per_step"])
    else:
        # block1 now has the new label-1 translator followed by old labels 1..26 at new labels 2..27.
        trial_translator = torch.nn.ModuleList([make_translator(loaded.d_model, device=device)])
        trial_optimizer = _optimizer("sgd", trial_translator, cfg)
        trial_scheduler = _scheduler(trial_optimizer, total_steps)
        trial_start = time.monotonic()
        for trial_step in range(trial_steps):
            trial_optimizer.zero_grad(set_to_none=True)
            examples = _step_sequences(
                arrays=arrays, permutations=permutations, languages=languages,
                global_start=trial_step * step_sequences, sequence_count=step_sequences,
            )
            for _language, _index, sequence in examples:
                _loss_and_backprop(
                    loaded, lens_head, trial_translator, trial_optimizer, sequence,
                    sequence_scale=1.0 / step_sequences,
                    logit_position_chunk=logit_chunk, layer_labels=[1],
                )
            torch.nn.utils.clip_grad_norm_(trial_translator[0].parameters(), float(opt_cfg["max_grad_norm"]))
            trial_optimizer.step()
            trial_scheduler.step()
        trial_seconds_per_step = (time.monotonic() - trial_start) / trial_steps
        del trial_translator, trial_optimizer, trial_scheduler
        _seed_torch_stream(int(opt_cfg["seed"]), str(opt_cfg["init_stream"]))
        block1[0] = make_translator(loaded.d_model, device=device)
        optimizer = _optimizer("sgd", torch.nn.ModuleList([block1[0]]), cfg)
        scheduler = _scheduler(optimizer, total_steps)
        logger = logging.getLogger("r5.pipeline")
        logger.info(
            "R5 block-1 trial steps=%d seconds_per_step=%.3f projected_training_hours=%.3f",
            trial_steps, trial_seconds_per_step, trial_seconds_per_step * total_steps / 3600.0,
        )

    # The optimizer must own only label 1; reusable translators are frozen constants.
    block1[0].requires_grad_(True)
    if len(optimizer.param_groups[0]["params"]) != 2 or any(
        parameter is not owned
        for parameter, owned in zip(
            optimizer.param_groups[0]["params"], block1[0].parameters(), strict=True,
        )
    ):
        raise AssertionError("R5 block-1 optimizer must own only the new label-1 translator")
    for translator in block1[1:]:
        translator.requires_grad_(False)

    log_path = Path(r5["training"]["log"])
    train_log = pd.read_csv(log_path).to_dict(orient="records") if log_path.is_file() else []
    logger = logging.getLogger("r5.pipeline")
    if checkpoint is None:
        _append_train_event(
            train_log, event="attempt1_reused", run="sgd", step=250,
            tokens=32_768_000,
            note=(f"Attempt-1 SGD checkpoint {expected_sha} reused: old labels 1-26 map to new labels 2-27; "
                  "old label 27 (block 28) discarded; only block 1 trained in this run."),
        )
    seconds_per_step = trial_seconds_per_step

    def save_state(step_value: int, *, final: bool = False) -> None:
        state = checkpoint_state(
            torch.nn.ModuleList([block1[0]]), optimizer, scheduler, step=step_value,
            global_sequence_index=global_sequence_index, tokens_per_step=selected_tokens,
            extra={
                "title": R5_TITLE, "optimizer_name": "sgd_block1",
                "trial_seconds_per_step": trial_seconds_per_step,
                "attempt1_checkpoint_sha256": ATTEMPT1_SGD_SHA256,
            },
        )
        save_checkpoint(checkpoint_dir, state, keep_latest=2, final=final)

    for step in range(step_start, total_steps + 1):
        if deadline_epoch is not None:
            projected = (total_steps - step + 1) * seconds_per_step
            projected += float(attempt2["projections"]["t1_seconds"])
            projected += float(attempt2["projections"]["scoring_seconds"])
            try:
                ensure_stage_fits(
                    deadline_epoch=deadline_epoch, stage="sgd_block1_training",
                    projected_seconds=projected,
                    safety_seconds=float(attempt2["walltime_safety_seconds"]),
                )
            except WalltimeGuard as exc:
                save_state(step - 1)
                _write_train_log(log_path, train_log)
                logger.warning("%s", exc)
                raise
        optimizer.zero_grad(set_to_none=True)
        examples = _step_sequences(
            arrays=arrays, permutations=permutations, languages=languages,
            global_start=global_sequence_index, sequence_count=step_sequences,
        )
        loss_sum = 0.0
        for _language, _index, sequence in examples:
            (loss_value,) = _loss_and_backprop(
                loaded, lens_head, torch.nn.ModuleList([block1[0]]), optimizer, sequence,
                sequence_scale=1.0 / step_sequences,
                logit_position_chunk=logit_chunk, layer_labels=[1],
            )
            loss_sum += loss_value
        torch.nn.utils.clip_grad_norm_(block1[0].parameters(), float(opt_cfg["max_grad_norm"]))
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()
               for parameter in block1[0].parameters()):
            raise FloatingPointError(f"R5 non-finite block-1 gradient at step {step}")
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        global_sequence_index += step_sequences
        mean_loss = loss_sum / step_sequences
        train_log.append({
            "table_title": R5_TITLE, "run": "sgd_block1", "step": step, "layer": 1,
            "loss": mean_loss, "lr": learning_rate, "tokens": selected_tokens * step,
            "event": "step", "note": "new label 1; attempt-1 labels 1-26 reused as labels 2-27",
        })
        _write_train_log(log_path, train_log)
        if not np.isfinite(mean_loss):
            raise FloatingPointError(f"R5 non-finite block-1 loss at step {step}")
        if step == total_steps:
            save_state(step, final=True)
        elif step % 10 == 0:
            save_state(step)
    return block1, global_sequence_index, selected_tokens, trial_seconds_per_step


def run_reuse_training_stage(
    cfg: Mapping[str, Any], *, repo_root: str | Path, resume: bool = False,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Reuse independent attempt-1 layers, train block 1, and run corrected T1."""
    import torch
    from . import models

    if not torch.cuda.is_available():
        raise RuntimeError("R5 training requires the allocated GPU")
    root = Path(repo_root)
    r5 = cfg["r5"]
    _verify_packed_arrays(cfg, root)
    loaded = models.load(cfg, "llama", device="cuda")
    if (loaded.spec is None or loaded.spec.hf_id != r5["model"]["hf_id"]
            or loaded.spec.revision != r5["model"]["revision"]):
        raise ValueError("The selected base Llama checkpoint differs from the frozen R5 pin")
    if loaded.n_layers != int(r5["model"]["n_layers"]):
        raise ValueError("R5 model layer count differs from the frozen configuration")
    lens_head = LensHead.from_loaded(loaded, mode="fp32")
    languages = list(r5["corpus"]["languages"])
    arrays = {language: _load_training_arrays(cfg, language) for language in languages}
    rng = _rng(int(r5["optimization"]["seed"]), str(r5["optimization"]["shuffle_stream"]))
    permutations = {language: rng.permutation(len(arrays[language])).astype(np.int64) for language in languages}
    translators, global_index, selected_tokens, trial_seconds = _train_reused_block1(
        loaded=loaded, lens_head=lens_head, cfg=cfg, arrays=arrays,
        permutations=permutations, resume=resume, deadline_epoch=deadline_epoch,
    )
    attempts = [{
        "optimizer": "sgd", "attempt": 1, "status": "reused_blocks_2_to_27",
        "source_checkpoint_sha256": ATTEMPT1_SGD_SHA256,
    }, {"optimizer": "sgd_block1", "steps": int(r5["optimization"]["steps"])}]
    translator_path, provenance_path, sidecar = _write_optimizer_artifacts(
        translators=translators, optimizer_name="sgd", cfg=cfg, root=root, loaded=loaded,
        global_index=global_index, selected_tokens=selected_tokens,
        projected_hours=trial_seconds * int(r5["optimization"]["steps"]) / 3600,
        attempts=attempts, t1_status="NOT_RUN",
    )
    sidecar["sources"] = {
        "reused_attempt1_sgd_checkpoint_sha256": ATTEMPT1_SGD_SHA256,
        "new_block1_checkpoint": str(Path(r5["attempt2"]["reuse"]["block1_checkpoint_dir"]) / "final.pt"),
        "new_block1_run": {"optimizer": "sgd", "steps": int(r5["optimization"]["steps"]),
                           "tokens_per_step": selected_tokens, "trial_seconds_per_step": trial_seconds},
        "label_mapping": "attempt1 labels 1-26 -> attempt2 labels 2-27; attempt1 label 27 discarded",
    }
    sidecar["utc_end"] = _utc()
    provenance_path.write_text(json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    try:
        ensure_stage_fits(
            deadline_epoch=deadline_epoch, stage="T1_sgd_reuse",
            projected_seconds=float(r5["attempt2"]["projections"]["t1_seconds"]),
            safety_seconds=float(r5["attempt2"]["walltime_safety_seconds"]),
        )
    except WalltimeGuard:
        logging.getLogger("r5.pipeline").warning("WALLTIME_GUARD stage=T1_sgd_reuse")
        raise
    passed, rows = _t1_gate(loaded, lens_head, translators, cfg, optimizer_name="sgd")
    _write_gate_csv(root / r5["gates"]["t1"]["report"], rows)
    sidecar["t1_status"] = "PASS" if passed else "FAIL"
    provenance_path.write_text(json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("R5 T1 failed for the reused-SGD plus block-1 translators; full Adam fallback requires a separate approved job")
    return {
        "passed": True, "t1_rows": rows, "sidecar": sidecar,
        "optimizer_name": "sgd", "translator_path": str(translator_path),
        "provenance_path": str(provenance_path),
    }


def _write_train_log(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a stable long-format per-layer optimizer log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["table_title", "run", "step", "layer", "loss", "lr", "tokens", "event", "note"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _append_train_event(
    rows: list[dict[str, Any]], *, event: str, run: str, step: int,
    tokens: int, note: str,
) -> None:
    """Append a machine-readable attempt/fallback event to the train CSV."""
    rows.append({
        "table_title": R5_TITLE, "run": run, "step": step, "layer": "",
        "loss": "", "lr": "", "tokens": tokens, "event": event, "note": note,
    })


def _write_optimizer_artifacts(
    *, translators: Any, optimizer_name: str, cfg: Mapping[str, Any],
    root: Path, loaded: Any, global_index: int, selected_tokens: int,
    projected_hours: float, attempts: Sequence[Mapping[str, Any]],
    t1_status: str,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write one optimizer's final translators and provenance without sharing paths."""
    import torch

    r5 = cfg["r5"]
    training = r5["training"]
    translator_path = root / str(training["translators_template"]).format(optimizer=optimizer_name)
    provenance_path = root / str(training["provenance_template"]).format(optimizer=optimizer_name)
    translator_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "title": R5_TITLE,
        "optimizer": optimizer_name,
        "state_dict": translators.state_dict(),
        "layers": loaded.n_layers - 1,
    }, translator_path)
    config_sha = hashlib.sha256((root / "configs/experiments.yaml").read_bytes()).hexdigest()
    packed_path = root / r5["packing"]["report_manifest"]
    sidecar = {
        "title": R5_TITLE,
        "attempt": 2,
        "optimizer": optimizer_name,
        "config_sha256": config_sha,
        "git_commit": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip(),
        "packed_manifest_sha256": sha256_file(packed_path),
        "translators_sha256": sha256_file(translator_path),
        "steps": int(r5["optimization"]["steps"]),
        "tokens_seen": global_index * int(r5["packing"]["sequence_length"]),
        "selected_tokens_per_step": selected_tokens,
        "trial_projection_hours": projected_hours,
        "attempts": list(attempts),
        "t1_status": t1_status,
        "utc_end": _utc(),
    }
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return translator_path, provenance_path, sidecar


def _has_attempt1_invalid_event(rows: Sequence[Mapping[str, Any]]) -> bool:
    return any(str(row.get("event", "")) == "attempt1_invalid" for row in rows)


def _has_fallback_event(rows: Sequence[Mapping[str, Any]]) -> bool:
    return any(str(row.get("event", "")) == "fallback_trigger" for row in rows)


def _t1_gate(
    loaded: Any, lens_head: LensHead, translators: Any, cfg: Mapping[str, Any], *, optimizer_name: str
) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate raw/tuned held-out KLs and sequence-bootstrap confidence intervals."""
    import torch

    r5 = cfg["r5"]
    languages = list(r5["corpus"]["languages"])
    seq_len = int(r5["packing"]["sequence_length"])
    heldout_n = int(r5["packing"]["expected_sequences"]["heldout"])
    rows: list[dict[str, Any]] = []
    all_pass = True
    device = next(loaded.model.parameters()).device
    for language in languages:
        path = Path(r5["packing"]["output_dir"]) / language / "heldout.npy"
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.shape != (heldout_n, seq_len) or data.dtype != np.uint32:
            raise ValueError(f"R5 held-out array is invalid for {language}")
        raw_values = [[] for _ in range(loaded.n_layers - 1)]
        tuned_values = [[] for _ in range(loaded.n_layers - 1)]
        for sequence in data:
            ids = torch.as_tensor(np.array(sequence, copy=True), device=device, dtype=torch.long).unsqueeze(0)
            residuals, logits = capture_block_outputs(loaded, ids, torch.ones_like(ids))
            for layer_index, translator in enumerate(translators):
                layer_label = layer_index + 1
                hidden = block_output_for_label(residuals, layer_label)[0, 1:]
                raw_logits = lens_head.logits(hidden)
                tuned_logits = lens_head.logits(translator(hidden))
                raw_values[layer_index].append(
                    float(kl_p_to_q(logits_p=logits[0, 1:], logits_q=raw_logits).detach().item())
                )
                tuned_values[layer_index].append(
                    float(kl_p_to_q(logits_p=logits[0, 1:], logits_q=tuned_logits).detach().item())
                )
                del raw_logits, tuned_logits
            del residuals, logits
        rng = _rng(int(r5["optimization"]["seed"]), str(r5["gates"]["t1"]["bootstrap_stream"]))
        for layer_index in range(loaded.n_layers - 1):
            raw = np.asarray(raw_values[layer_index], dtype=np.float64)
            tuned = np.asarray(tuned_values[layer_index], dtype=np.float64)
            if len(raw) != heldout_n or len(tuned) != heldout_n:
                raise ValueError("R5 T1 held-out sequence count differs")
            draw = rng.integers(0, heldout_n, size=(int(r5["gates"]["t1"]["bootstrap_resamples"]), heldout_n))
            raw_boot = raw[draw].mean(axis=1)
            tuned_boot = tuned[draw].mean(axis=1)
            raw_mean = float(raw.mean())
            tuned_mean = float(tuned.mean())
            passed = tuned_mean < raw_mean
            all_pass = all_pass and passed
            rows.append({
                "table_title": R5_TITLE,
                "optimizer": optimizer_name,
                "language": language,
                "layer": layer_index + 1,
                "raw_mean_kl": raw_mean,
                "raw_ci_low": float(np.quantile(raw_boot, 0.025)),
                "raw_ci_high": float(np.quantile(raw_boot, 0.975)),
                "tuned_mean_kl": tuned_mean,
                "tuned_ci_low": float(np.quantile(tuned_boot, 0.025)),
                "tuned_ci_high": float(np.quantile(tuned_boot, 0.975)),
                "gate": "PASS" if passed else "FAIL",
            })
    return all_pass, rows


def run_training_stage(
    cfg: Mapping[str, Any], *, repo_root: str | Path, resume: bool = False,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run the R5 trial, optimizer training, fallback and held-out T1 gate."""
    import torch
    from . import models

    if not torch.cuda.is_available():
        raise RuntimeError("R5 training requires the allocated GPU")
    root = Path(repo_root)
    r5 = cfg["r5"]
    _verify_packed_arrays(cfg, root)
    loaded = models.load(cfg, "llama", device="cuda")
    if loaded.spec is None or loaded.spec.hf_id != r5["model"]["hf_id"] or loaded.spec.revision != r5["model"]["revision"]:
        raise ValueError("The selected base Llama checkpoint differs from the frozen R5 pin")
    if loaded.n_layers != int(r5["model"]["n_layers"]):
        raise ValueError("R5 model layer count differs from the frozen configuration")
    lens_head = LensHead.from_loaded(loaded, mode="fp32")
    languages = list(r5["corpus"]["languages"])
    arrays = {language: _load_training_arrays(cfg, language) for language in languages}
    rng = _rng(int(r5["optimization"]["seed"]), str(r5["optimization"]["shuffle_stream"]))
    permutations = {
        language: rng.permutation(len(arrays[language])).astype(np.int64)
        for language in languages
    }
    optimization = r5["optimization"]
    attempt2 = r5["attempt2"]
    checkpoint_root = Path(optimization["checkpoint_dir"])
    train_log_path = root / r5["training"]["log"]
    train_log = pd.read_csv(train_log_path).to_dict(orient="records") if train_log_path.is_file() else []
    train_log = [
        {**row, "event": row.get("event", "step"), "note": row.get("note", "")}
        for row in train_log
    ]
    sgd_checkpoint = latest_checkpoint(checkpoint_root / "sgd")
    adam_checkpoint = latest_checkpoint(checkpoint_root / "adam")
    resume_checkpoint = None
    if resume:
        if adam_checkpoint is not None:
            optimizer_name = "adam"
            resume_checkpoint = adam_checkpoint
        elif sgd_checkpoint is not None and (
            _has_fallback_event(train_log)
            or (root / r5["gates"]["t1"]["report"]).is_file()
            and pd.read_csv(root / r5["gates"]["t1"]["report"])
            .loc[lambda frame: frame["optimizer"].astype(str).eq("sgd"), "gate"]
            .astype(str).eq("FAIL").any()
        ):
            optimizer_name = "adam"
        elif sgd_checkpoint is not None:
            optimizer_name = "sgd"
            resume_checkpoint = sgd_checkpoint
        else:
            raise FileNotFoundError("R5 --resume requested but attempt-2 checkpoints are absent")
    else:
        optimizer_name = "sgd"
    resumed = resume_checkpoint is not None
    if resumed:
        resume_state = load_checkpoint(resume_checkpoint, map_location="cpu")
        selected_tokens = int(resume_state["tokens_per_step"])
        projected_hours = float(resume_state.get("extra", {}).get("trial_projection_hours", 0.0))
        attempts: list[dict[str, Any]] = list(resume_state.get("extra", {}).get("attempts", []))
        train_log = [
            row for row in train_log
            if str(row.get("run")) != optimizer_name
            or int(row.get("step", 0) or 0) <= int(resume_state["step"])
        ]
    else:
        selected_tokens = int(attempt2["tokens_per_step"])
        projected_hours = float(attempt2["prior_trial_projection_hours"])
        attempts = []
    logger = logging.getLogger("r5.pipeline")
    if not _has_attempt1_invalid_event(train_log):
        _append_train_event(
            train_log, event="attempt1_invalid", run="sgd", step=250,
            tokens=32_768_000,
            note=("Attempt 1 invalid: labels 1-27 used block outputs 2-28; its T1 failure and Adam fallback are void. "
                  "The registered 83.3 h trial projection at 2^18 selected 131072 tokens_per_step."),
        )
    logger.info(
        "R5 attempt 2 throughput trial skipped; attempt 1 projection=%.4f h selected tokens_per_step=%d",
        projected_hours, selected_tokens,
    )
    all_t1_rows: list[dict[str, Any]] = []
    t1_path = root / r5["gates"]["t1"]["report"]
    if resume and t1_path.is_file():
        all_t1_rows.extend(pd.read_csv(t1_path).to_dict(orient="records"))
    max_attempts = 1 if optimizer_name == "adam" else 2
    for attempt in range(max_attempts):
        try:
            translators, global_index, selected_tokens = _train_full(
                loaded=loaded, lens_head=lens_head, cfg=cfg,
                arrays=arrays, permutations=permutations,
                optimizer_name=optimizer_name,
                resume=resumed if attempt == 0 else False,
                selected_tokens=selected_tokens,
                projected_hours=projected_hours,
                attempts=attempts,
                train_log=train_log,
                deadline_epoch=deadline_epoch,
            )
            translator_path, provenance_path, sidecar = _write_optimizer_artifacts(
                translators=translators, optimizer_name=optimizer_name, cfg=cfg,
                root=root, loaded=loaded, global_index=global_index,
                selected_tokens=selected_tokens, projected_hours=projected_hours,
                attempts=attempts, t1_status="NOT_RUN",
            )
            t1_projection = float(attempt2["projections"]["t1_seconds"])
            if deadline_epoch is not None:
                try:
                    ensure_stage_fits(
                        deadline_epoch=deadline_epoch, stage=f"T1_{optimizer_name}",
                        projected_seconds=t1_projection,
                        safety_seconds=float(attempt2["walltime_safety_seconds"]),
                    )
                except WalltimeGuard as exc:
                    logger.warning("%s", exc)
                    raise
            passed, t1_rows = _t1_gate(
                loaded, lens_head, translators, cfg, optimizer_name=optimizer_name
            )
            all_t1_rows.extend(t1_rows)
            attempts.append({"optimizer": optimizer_name, "t1": "PASS" if passed else "FAIL"})
            sidecar["attempts"] = list(attempts)
            sidecar["t1_status"] = "PASS" if passed else "FAIL"
            sidecar["utc_end"] = _utc()
            provenance_path.write_text(json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            if passed:
                _write_gate_csv(t1_path, all_t1_rows)
                break
            if attempt + 1 >= max_attempts:
                _write_gate_csv(t1_path, all_t1_rows)
                _write_train_log(train_log_path, train_log)
                raise RuntimeError("R5 T1 failed after the one-time Adam fallback")
            _write_gate_csv(t1_path, all_t1_rows)
            _append_train_event(
                train_log, event="fallback_trigger", run="sgd", step=int(optimization["steps"]),
                tokens=selected_tokens * int(optimization["steps"]),
                note="T1_FAIL: registered SGD translators failed held-out gate; Adam fallback starts from scratch.",
            )
            _write_train_log(train_log_path, train_log)
            if deadline_epoch is not None:
                try:
                    ensure_stage_fits(
                        deadline_epoch=deadline_epoch, stage="adam_fallback",
                        projected_seconds=(int(optimization["steps"]) * float(attempt2["projections"]["seconds_per_step"])
                                           + t1_projection),
                        safety_seconds=float(attempt2["walltime_safety_seconds"]),
                    )
                except WalltimeGuard as exc:
                    logger.warning("%s", exc)
                    raise
            optimizer_name = "adam"
            resumed = False
            continue
        except FloatingPointError as exc:
            attempts.append({"optimizer": optimizer_name, "t1": "NONFINITE", "trigger": str(exc)})
            _append_train_event(
                train_log, event="fallback_trigger", run=optimizer_name, step=0,
                tokens=selected_tokens,
                note=f"NONFINITE: {exc}; Adam fallback starts from scratch if it fits the walltime guard.",
            )
            _write_train_log(train_log_path, train_log)
            if attempt + 1 >= max_attempts:
                raise
            if deadline_epoch is not None:
                try:
                    ensure_stage_fits(
                        deadline_epoch=deadline_epoch, stage="adam_fallback",
                        projected_seconds=(int(optimization["steps"]) * float(attempt2["projections"]["seconds_per_step"])
                                           + float(attempt2["projections"]["t1_seconds"])),
                        safety_seconds=float(attempt2["walltime_safety_seconds"]),
                    )
                except WalltimeGuard as guard_error:
                    logger.warning("%s", guard_error)
                    raise
            optimizer_name = "adam"
            resumed = False
            continue
    else:
        raise RuntimeError("R5 training exhausted its single optimizer fallback")

    _write_gate_csv(t1_path, all_t1_rows)
    _write_train_log(train_log_path, train_log)
    return {
        "passed": True, "t1_rows": t1_rows, "sidecar": sidecar,
        "optimizer_name": optimizer_name,
        "translator_path": str(translator_path),
        "provenance_path": str(provenance_path),
    }


def _write_gate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write a title-bearing gate CSV, including a failure reason if supplied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"table_title": R5_TITLE, "gate": "FAIL", "reason": "no gate rows computed"}]
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

