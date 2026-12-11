"""Tuned residual lens and deterministic R5 training utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def language_cycle_indices(start: int, count: int, languages: Sequence[str]) -> list[str]:
    """Return languages assigned by the run-global sequence index."""
    if start < 0 or count < 0 or not languages:
        raise ValueError("start/count must be non-negative and languages non-empty")
    return [str(languages[index % len(languages)]) for index in range(start, start + count)]


def balanced_step_indices(
    start: int, count: int, languages: Sequence[str]
) -> dict[str, list[int]]:
    """Map a consecutive global sequence interval to per-language shuffled indices."""
    names = tuple(str(value) for value in languages)
    if len(set(names)) != len(names) or not names:
        raise ValueError("languages must be unique and non-empty")
    result = {name: [] for name in names}
    for global_index in range(start, start + count):
        language_index = global_index % len(names)
        name = names[language_index]
        result[name].append(global_index // len(names))
    return result


def make_translator(hidden_size: int, *, device: Any = None) -> Any:
    """Create a zero-initialized fp32 residual affine translator."""
    import torch
    from torch import nn

    class ResidualAffine(nn.Module):
        """Learn h + A h + b while starting as the identity map."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.A = nn.Parameter(torch.zeros((width, width), dtype=torch.float32, device=device))
            self.b = nn.Parameter(torch.zeros((width,), dtype=torch.float32, device=device))

        def forward(self, hidden: Any) -> Any:
            return hidden.float() + torch.nn.functional.linear(hidden.float(), self.A, self.b)

    return ResidualAffine(int(hidden_size))


def kl_p_to_q(logits_p: Any, logits_q: Any, mask: Any | None = None) -> Any:
    """Compute mean KL(p || q), with detached p and optional boolean position mask."""
    import torch
    import torch.nn.functional as functional

    log_p = functional.log_softmax(logits_p.detach().float(), dim=-1)
    log_q = functional.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    values = (p * (log_p - log_q)).sum(dim=-1)
    if mask is not None:
        selected = values[mask.to(device=values.device, dtype=torch.bool)]
        if selected.numel() == 0:
            raise ValueError("KL mask selected no positions")
        return selected.mean()
    return values.mean()


def translator_logits(translator: Any, hidden: Any, lens_head: Any) -> Any:
    """Apply one residual translator and the shared frozen fp32 lens readout."""
    return lens_head.logits(translator(hidden))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file incrementally."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest_files(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Verify every source file's path, byte size and SHA-256 against a corpus manifest."""
    verified: list[dict[str, Any]] = []
    for entry in manifest.get("files", []):
        path = Path(str(entry["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"R5 corpus file is missing: {path}")
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != int(entry["size_bytes"]) or digest != str(entry["sha256"]):
            raise ValueError(f"R5 corpus file hash/size mismatch: {path}")
        verified.append({"path": str(path), "size_bytes": size, "sha256": digest})
    if not verified:
        raise ValueError("R5 corpus manifest contains no files")
    return verified


def checkpoint_state(
    translators: Any,
    optimizer: Any,
    scheduler: Any,
    *,
    step: int,
    global_sequence_index: int,
    tokens_per_step: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture all mutable training and RNG state required for deterministic resume."""
    import torch

    return {
        "step": int(step),
        "global_sequence_index": int(global_sequence_index),
        "tokens_per_step": int(tokens_per_step),
        "translators": translators.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "extra": dict(extra or {}),
    }


def restore_checkpoint(
    state: Mapping[str, Any], translators: Any, optimizer: Any, scheduler: Any
) -> tuple[int, int, int]:
    """Restore training and RNG state; return next step, global index and token batch."""
    import torch

    translators.load_state_dict(state["translators"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda"):
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(state["step"]) + 1, int(state["global_sequence_index"]), int(state["tokens_per_step"])


def save_checkpoint(
    checkpoint_dir: str | Path,
    state: Mapping[str, Any],
    *,
    keep_latest: int = 2,
    final: bool = False,
) -> Path:
    """Atomically save a run-local checkpoint, preserving an optional final state."""
    import torch

    if keep_latest < 1:
        raise ValueError("keep_latest must be at least one")
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    step = int(state["step"])
    destination = directory / ("final.pt" if final else f"step_{step:04d}.pt")
    temporary = directory / f".{destination.name}.{__import__('os').getpid()}.tmp"
    try:
        torch.save(dict(state), temporary)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    checkpoints = sorted(directory.glob("step_*.pt"), key=lambda path: path.name)
    for old in checkpoints[:-keep_latest]:
        old.unlink()
    return destination


def latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    """Return a preserved final checkpoint or the latest numbered checkpoint."""
    directory = Path(checkpoint_dir)
    final = directory / "final.pt"
    if final.is_file():
        return final
    candidates = sorted(directory.glob("step_*.pt"), key=lambda path: path.name)
    return candidates[-1] if candidates else None


def load_checkpoint(path: str | Path, *, map_location: Any = "cpu") -> dict[str, Any]:
    """Load a trusted local R5 checkpoint with explicit device placement."""
    import torch

    return torch.load(Path(path), map_location=map_location, weights_only=False)


def capture_block_outputs(loaded: Any, input_ids: Any, attention_mask: Any) -> tuple[list[Any], Any]:
    """Return block outputs in order: index 0 is block/layer 1; no embedding entry."""
    import torch

    outputs: list[Any | None] = [None] * loaded.n_layers
    handles = []
    try:
        for index, layer in enumerate(loaded.layers):
            def hook(_module: Any, _inputs: Any, output: Any, layer_index: int = index) -> None:
                value = output[0] if isinstance(output, tuple) else output
                outputs[layer_index] = value.detach()
            handles.append(layer.register_forward_hook(hook))
        with torch.inference_mode():
            result = loaded.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = getattr(result, "logits", None)
        if logits is None or any(value is None for value in outputs):
            raise RuntimeError("R5 block hook or model logits were not produced")
        return [value.clone() for value in outputs if value is not None], logits.detach().clone()
    finally:
        for handle in handles:
            handle.remove()


def block_output_for_label(block_outputs: Sequence[Any], layer_label: int) -> Any:
    """Map registered block label ℓ (1..N) to its zero-based captured output."""
    if not 1 <= layer_label <= len(block_outputs):
        raise ValueError(
            f"block layer label must be between 1 and {len(block_outputs)}, got {layer_label}"
        )
    return block_outputs[layer_label - 1]

