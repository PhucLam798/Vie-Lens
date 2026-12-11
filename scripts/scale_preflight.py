#!/usr/bin/env python3
"""Audit registered scale snapshots using config/tokenizer files and meta-device modules only."""

from __future__ import annotations

from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

from vilens import env_guard

env_guard.guard(offline=True)

import argparse
import csv
import logging
from operator import attrgetter
from typing import Any

from vilens import locks, models
from vilens.config import load_config


FIELDS = ("label", "check", "value", "expected", "result")


def _record(rows: list[dict[str, str]], label: str, check: str, value: Any, expected: Any) -> None:
    """Append one deterministic PASS/FAIL comparison row."""
    result = "PASS" if value == expected else "FAIL"
    rows.append({"label": label, "check": check, "value": str(value), "expected": str(expected), "result": result})


def _early_blocks(n_layers: int, depth_max: float) -> list[int]:
    """Apply the frozen E1 block rule, excluding embedding layer zero."""
    return [layer for layer in range(1, n_layers + 1) if layer / n_layers <= depth_max]


def audit_label(cfg: dict[str, Any], label: str) -> list[dict[str, str]]:
    """Run metadata, tokenizer, registration, and meta-module checks for one label."""
    entry = cfg["scale"]["models"][label]
    spec = models.model_entry(cfg, label)
    cache = Path(entry["cache_dir"])
    rows: list[dict[str, str]] = []
    snapshot = models.resolve_snapshot(spec, cache)
    snapshot_problems = models.snapshot_problems(snapshot, cache_dir=cache)
    _record(rows, label, "snapshot_complete", not snapshot_problems, True)
    if snapshot_problems:
        rows[-1]["value"] = "; ".join(snapshot_problems)
    _record(rows, label, "snapshot_revision", snapshot.name, entry["revision"])

    hf_config = models.load_hf_config(spec, cache)
    tokenizer = models.load_tokenizer(spec, cache)
    family_spec = models.model_entry(cfg, entry["family"])
    family_tokenizer = models.load_tokenizer(
        family_spec, family_spec.cache_dir or cfg["paths"]["model_cache"]
    )
    text_config = hf_config.get_text_config()
    actual_basic = [int(text_config.num_hidden_layers), int(text_config.hidden_size)]
    _record(rows, label, "config_N_d", actual_basic, [entry["n_layers"], entry["d_model"]])
    _record(rows, label, "config_architecture", list(getattr(hf_config, "architectures", []) or []), [entry["model_class"]])

    import torch
    import transformers

    architecture = (getattr(hf_config, "architectures", None) or [None])[0]
    model_class = getattr(transformers, architecture, None)
    if model_class is None:
        raise RuntimeError(f"Unavailable architecture class {architecture!r} for {label}")
    with torch.device("meta"):
        meta_model = model_class._from_config(
            hf_config, attn_implementation=cfg["inference"]["attn_implementation"]
        )
    if hasattr(meta_model, "tie_weights"):
        meta_model.tie_weights()
    wrapped = models.wrap_model(meta_model, tokenizer, entry["family"], cfg, spec=spec)
    actual_dims = [wrapped.n_layers, wrapped.d_model, int(wrapped.lm_head.weight.shape[0])]
    expected_dims = [entry["n_layers"], entry["d_model"], entry["vocab_head"]]
    _record(rows, label, "config_N_d_V", actual_dims, expected_dims)
    config_tied = bool(getattr(text_config, "tie_word_embeddings", False))
    input_embeddings = meta_model.get_input_embeddings()
    output_embeddings = meta_model.get_output_embeddings()
    weight_identity_tied = (
        input_embeddings is not None
        and output_embeddings is not None
        and input_embeddings.weight is output_embeddings.weight
    )
    _record(rows, label, "config_tied", config_tied, entry["tied"])
    _record(rows, label, "weight_identity_tied_after_tie_weights", weight_identity_tied, entry["tied"])
    expected_early = list(range(entry["early_blocks"][0], entry["early_blocks"][1] + 1))
    _record(
        rows,
        label,
        "early_blocks",
        _early_blocks(entry["n_layers"], cfg["e1"]["early_depth_max"]),
        expected_early,
    )
    _record(rows, label, "module_paths_resolve", len(wrapped.layers), entry["n_layers"])
    hook_paths_ok = all(
        attrgetter(wrapped.module_paths[path_name])(layer) is not None
        for layer in wrapped.layers
        for path_name in ("attn_out", "mlp_out")
    )
    _record(rows, label, "component_hook_paths_resolve", hook_paths_ok, True)
    _record(rows, label, "meta_parameters_only", all(parameter.is_meta for parameter in meta_model.parameters()), True)
    _record(rows, label, "tokenizer_x_colon_ids", tokenizer("x:")["input_ids"], family_tokenizer("x:")["input_ids"])
    _record(rows, label, "bos_token_id", tokenizer.bos_token_id, family_tokenizer.bos_token_id)
    _record(rows, label, "add_bos_token", getattr(tokenizer, "add_bos_token", None), getattr(family_tokenizer, "add_bos_token", None))
    _record(rows, label, "scale_weights_allowed", locks.scale_weights_allowed(cfg), True)
    if label.startswith("gemma"):
        vision_path = "vision_tower"
        has_vision = hasattr(meta_model, vision_path) or hasattr(getattr(meta_model, "model", None), vision_path)
        expected_vision = label == "gemma12b"
        _record(rows, label, "vision_tower_presence", has_vision, expected_vision)
    return rows


def main() -> int:
    """Run the requested scale metadata preflight and write its CSV table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--output", default="reports/scale/S3a_preflight.csv")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--label", choices=("gemma12b", "qwen8b", "llama8b", "gemma1b", "qwen1p7b", "llama1b"))
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    log_dir = REPO / cfg["paths"]["logs"]
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "scale_preflight.log", encoding="utf-8")],
    )
    labels = list(cfg["scale"]["models"]) if args.all else [args.label]
    rows: list[dict[str, str]] = []
    for label in labels:
        try:
            rows.extend(audit_label(cfg, str(label)))
        except Exception as exc:
            logging.exception("Scale preflight stopped for %s", label)
            rows.append({"label": str(label), "check": "preflight_exception", "value": f"{type(exc).__name__}: {exc}", "expected": "all checks complete", "result": "FAIL"})
    output = (REPO / args.output).resolve()
    if not output.is_relative_to(REPO):
        parser.error("--output must resolve inside the repository")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return 0 if rows and all(row["result"] == "PASS" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
