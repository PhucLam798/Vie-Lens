"""Exercise registered scale tie checks through the real local model loader."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from vilens import locks, models
from vilens.config import load_config


ROOT = Path(__file__).resolve().parents[1]
MODEL_CASES = (
    ("gemma", "gemma1b", Gemma3ForCausalLM, Gemma3TextConfig),
    ("qwen", "qwen1p7b", Qwen3ForCausalLM, Qwen3Config),
    ("llama", "llama1b", LlamaForCausalLM, LlamaConfig),
)


def _tiny_config(config_class: type, tied: bool):
    """Build a tiny CPU-only config matching the selected architecture."""
    kwargs = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "tie_word_embeddings": tied,
    }
    if config_class is Gemma3TextConfig:
        kwargs["head_dim"] = 8
    return config_class(**kwargs)


def _save_snapshot(model_class: type, config_class: type, tied: bool, tmp_path: Path, label: str):
    """Save one synthetic HF cache snapshot without downloading model files."""
    revision = "a" * 40
    repo_id = f"test-only/{label}-{model_class.__name__}-{'tied' if tied else 'untied'}"
    cache = tmp_path / "hf-cache"
    snapshot = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    snapshot.mkdir(parents=True)

    model = model_class(_tiny_config(config_class, tied)).eval()
    model.config.architectures = [model_class.__name__]
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    assert (input_weight is output_weight) is tied
    if tied:
        assert torch.equal(input_weight, output_weight)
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
    return repo_id, revision, cache


def _load_case(
    family: str,
    label: str,
    model_class: type,
    config_class: type,
    actual_tied: bool,
    registered_tied: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Load synthetic scale weights through models.load and its production kwargs."""
    repo_id, revision, cache = _save_snapshot(
        model_class, config_class, actual_tied, tmp_path, label
    )
    cfg = copy.deepcopy(load_config(ROOT / "configs/experiments.yaml"))
    entry = cfg["scale"]["models"][label]
    entry.update(
        hf_id=repo_id,
        revision=revision,
        cache_dir=str(cache),
        model_class=model_class.__name__,
        n_layers=2,
        d_model=32,
        vocab_head=64,
        tied=registered_tied,
    )
    cfg["_active_model_label"] = label
    monkeypatch.setattr(locks, "scale_weights_allowed", lambda _cfg: True)
    monkeypatch.setattr(models, "load_tokenizer", lambda *_args: object())
    return models.load(cfg, family, device="cpu")


@pytest.mark.parametrize(
    "family,label,model_class,config_class",
    MODEL_CASES,
    ids=["gemma3", "qwen3", "llama"],
)
def test_tied_scale_models_share_loaded_head_weights(
    family: str,
    label: str,
    model_class: type,
    config_class: type,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tied registered checkpoints load with the embedding Parameter as the head."""
    loaded = _load_case(
        family, label, model_class, config_class, True, True, tmp_path, monkeypatch
    )
    input_weight = loaded.model.get_input_embeddings().weight
    output_weight = loaded.model.get_output_embeddings().weight
    assert loaded.tied is True
    assert input_weight is output_weight
    assert input_weight.untyped_storage().data_ptr() == output_weight.untyped_storage().data_ptr()
    assert torch.equal(input_weight, output_weight)


@pytest.mark.parametrize(
    "family,label,model_class,config_class",
    MODEL_CASES,
    ids=["gemma3", "qwen3", "llama"],
)
def test_untied_scale_models_keep_separate_loaded_head_weights(
    family: str,
    label: str,
    model_class: type,
    config_class: type,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Untied registered checkpoints load with a separate output-head Parameter."""
    loaded = _load_case(
        family, label, model_class, config_class, False, False, tmp_path, monkeypatch
    )
    input_weight = loaded.model.get_input_embeddings().weight
    output_weight = loaded.model.get_output_embeddings().weight
    assert loaded.tied is False
    assert input_weight is not output_weight
    assert input_weight.untyped_storage().data_ptr() != output_weight.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "family,label,model_class,config_class,actual_tied,registered_tied",
    [
        (family, label, model_class, config_class, True, False)
        for family, label, model_class, config_class in MODEL_CASES
    ]
    + [
        (family, label, model_class, config_class, False, True)
        for family, label, model_class, config_class in MODEL_CASES
    ],
    ids=["tied-as-untied-gemma", "tied-as-untied-qwen", "tied-as-untied-llama",
         "untied-as-tied-gemma", "untied-as-tied-qwen", "untied-as-tied-llama"],
)
def test_scale_tied_registration_mismatches_raise(
    family: str,
    label: str,
    model_class: type,
    config_class: type,
    actual_tied: bool,
    registered_tied: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both directions of an actual/registered tie mismatch remain gated."""
    with pytest.raises(models.SnapshotError, match="Embedding tie status"):
        _load_case(
            family,
            label,
            model_class,
            config_class,
            actual_tied,
            registered_tied,
            tmp_path,
            monkeypatch,
        )
