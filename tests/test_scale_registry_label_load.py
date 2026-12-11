"""Regression coverage for loading a scale registry entry by its label."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from vilens import locks, models
from vilens.config import load_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_scale_load_uses_label_for_post_load_registry_checks(
    tied: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load a local tiny HF snapshot through models.load using family and scale label."""
    family = "llama"
    label = "llama1b"
    revision = "a" * 40
    repo_id = f"test-only/{'tiny-llama-tied' if tied else 'tiny-llama-untied'}"
    cache = tmp_path / "hf-cache"
    snapshot = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    snapshot.mkdir(parents=True)

    hf_config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        _attn_implementation="eager",
    )
    hf_config._attn_implementation = "eager"
    model = LlamaForCausalLM(hf_config).eval()
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) is tied
    model.config.architectures = ["LlamaForCausalLM"]
    model.save_pretrained(snapshot, safe_serialization=True)
    tokenizer_backend = Tokenizer(
        WordLevel({"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOS]": 3}, unk_token="[UNK]")
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(snapshot)
    weight_path = snapshot / "model.safetensors"
    weight_hash = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    blobs = snapshot.parents[1] / "blobs"
    blobs.mkdir()
    blob_path = blobs / weight_hash
    weight_path.replace(blob_path)
    weight_path.symlink_to(blob_path)

    cfg = copy.deepcopy(load_config(ROOT / "configs/experiments.yaml"))
    entry = cfg["scale"]["models"][label]
    entry.update(
        hf_id=repo_id,
        revision=revision,
        cache_dir=str(cache),
        n_layers=2,
        d_model=32,
        vocab_head=64,
        tied=tied,
    )
    cfg["_active_model_label"] = label
    monkeypatch.setattr(locks, "scale_weights_allowed", lambda _cfg: True)
    monkeypatch.setattr(models, "load_tokenizer", lambda *_args: object())

    loaded = models.load(cfg, family, device="cpu")

    assert loaded.model_label == label
    assert loaded.spec is not None and loaded.spec.model_label == label
    assert loaded.family == family
    assert loaded.n_layers == 2
    assert loaded.d_model == 32
    assert loaded.vocab_size == 64
    assert loaded.tied is tied
