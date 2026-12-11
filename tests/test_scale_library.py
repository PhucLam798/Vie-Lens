"""Scale-library safety, routing, and tiny-model regression tests."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, LlamaConfig, LlamaForCausalLM

from conftest import make_tiny_model
from vilens import locks
from vilens.config import ConfigError, load_config, scale_paths
from vilens.lens import LensHead
from vilens.models import ModelSpec, SnapshotError, _load_from_spec, model_entry, resolve_snapshot, wrap_model
from vilens.provenance import build as build_provenance, capture_run_git
from vilens.tokenize import assert_token_ids_in_head

ROOT = Path(__file__).resolve().parents[1]
REG_SHA = "1f2345cf236b68cd09fa23a4aabd21617ca86bfc759b01d81389da6ddecbb1a2"
TINY_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _git(root: Path, *args: str) -> str:
    """Run a local git command in a temporary repository fixture."""
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _init_repo(root: Path) -> None:
    """Create a one-branch repository with a local identity for integrity-lock tests."""
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "scale-test@example.invalid")
    _git(root, "config", "user.name", "Scale Test")


def _lock_cfg(root: Path, registration: bytes = b"registration\n") -> dict[str, Any]:
    """Create a tagged, hash-pinned scale lock fixture and return its minimal config."""
    _init_repo(root)
    relative = Path("docs/prereg/v1.5_scale_extension.md")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(registration)
    _git(root, "add", str(relative))
    _git(root, "commit", "-qm", "register")
    _git(root, "tag", "prereg-v1.5-scale")
    return {
        "paths": {"repo_root": str(root)},
        "scale": {
            "registration_tag": "prereg-v1.5-scale",
            "registration_file": str(relative),
            "registration_sha256": hashlib.sha256(registration).hexdigest(),
            "reports_root": "reports/scale",
            "models": {"gemma1b": {"family": "gemma"}},
        },
    }


def test_original_model_entries_preserve_pins_cache_paths_and_batches() -> None:
    """Original family resolver values remain those from the existing base config."""
    cfg = load_config(ROOT / "configs/experiments.yaml")
    for family in ("gemma", "qwen", "llama"):
        spec = model_entry(cfg, family)
        base = cfg["models"]["base"][family]
        assert (spec.set_name, spec.family, spec.hf_id, spec.revision) == (
            "base", family, base["hf_id"], base["revision"]
        )
        assert spec.cache_dir == cfg["paths"]["model_cache"] == "/datastore/shared/models"
        assert spec.module_paths == cfg["inference"]["module_paths"][family]
        assert spec.model_class == cfg["inference"]["architectures"][family]
        assert cfg["inference"]["batch_size"][family] == {"gemma": 64, "qwen": 64, "llama": 64}[family]


def test_scale_cache_routing_never_falls_back(tmp_path: Path) -> None:
    """A scale spec resolves only in its registered cache and errors identify it."""
    other = tmp_path / "other"
    requested = tmp_path / "requested"
    requested.mkdir()
    repo = other / "models--org--tiny"
    snapshot = repo / "snapshots" / TINY_REVISION
    snapshot.mkdir(parents=True)
    spec = ModelSpec("scale", "llama", "org/tiny", TINY_REVISION, str(requested), "llama1b")
    with pytest.raises(SnapshotError) as error:
        resolve_snapshot(spec, spec.cache_dir or "")
    assert "org/tiny" in str(error.value)
    assert TINY_REVISION in str(error.value)
    assert str(requested) in str(error.value)
    assert snapshot.is_dir()


def test_scale_registration_lock_checks_tag_ancestry_and_hash(tmp_path: Path) -> None:
    """The exact tag, ancestry, and registration bytes are all required."""
    cfg = _lock_cfg(tmp_path)
    assert locks.scale_weights_allowed(cfg)
    (tmp_path / "later.txt").write_text("later", encoding="utf-8")
    _git(tmp_path, "add", "later.txt")
    _git(tmp_path, "commit", "-qm", "descendant")
    assert locks.scale_weights_allowed(cfg)
    cfg["scale"]["registration_sha256"] = "0" * 64
    assert not locks.scale_weights_allowed(cfg)


def test_scale_registration_lock_refuses_missing_tag_and_nonancestor(tmp_path: Path) -> None:
    """Missing tags and a HEAD that is not descended from the registration are refused."""
    cfg = _lock_cfg(tmp_path)
    _git(tmp_path, "tag", "-d", "prereg-v1.5-scale")
    assert not locks.scale_weights_allowed(cfg)
    _git(tmp_path, "tag", "prereg-v1.5-scale")
    _git(tmp_path, "checkout", "--orphan", "unrelated")
    (tmp_path / "unrelated.txt").write_text("unrelated", encoding="utf-8")
    _git(tmp_path, "add", "unrelated.txt")
    _git(tmp_path, "commit", "-qm", "unrelated")
    assert not locks.scale_weights_allowed(cfg)


def test_scale_loader_refuses_before_from_pretrained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A bad registration lock stops before the model class can load weights."""
    _gitroot = tmp_path / "repo"
    cfg = load_config(ROOT / "configs/experiments.yaml")
    cfg["paths"]["repo_root"] = str(_gitroot)
    cfg["scale"]["models"]["llama1b"]["cache_dir"] = str(tmp_path / "cache")
    spec = model_entry(cfg, "llama1b")
    monkeypatch.setattr("vilens.models.resolve_snapshot", lambda *_args, **_kwargs: tmp_path / "snapshot")
    monkeypatch.setattr("vilens.models.snapshot_problems", lambda *_args, **_kwargs: [])

    class FakeConfig:
        architectures = ["LlamaForCausalLM"]

    monkeypatch.setattr("vilens.models.load_hf_config", lambda *_args, **_kwargs: FakeConfig())
    monkeypatch.setattr("vilens.models.load_tokenizer", lambda *_args, **_kwargs: object())
    called = False

    class ModelClass:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("weights must not load")

    monkeypatch.setattr("transformers.LlamaForCausalLM", ModelClass)
    with pytest.raises(SnapshotError, match="Scale weight loading is locked"):
        _load_from_spec(spec, cfg, device="cpu")
    assert not called


def test_scale_e8_lock_requires_both_committed_clean_files(tmp_path: Path) -> None:
    """Scale E8 stays locked until both required files are committed and clean."""
    cfg = _lock_cfg(tmp_path)
    report_dir = tmp_path / "reports/scale/gemma1b"
    report_dir.mkdir(parents=True)
    required = [report_dir / "checkpoint_h_rules.csv", report_dir / "S_eval.csv"]
    for path in required:
        path.write_text("x\n", encoding="utf-8")
    assert not locks.scale_e8_allowed(cfg, "gemma1b")
    _git(tmp_path, "add", "reports/scale/gemma1b/checkpoint_h_rules.csv", "reports/scale/gemma1b/S_eval.csv")
    _git(tmp_path, "commit", "-qm", "checkpoint and S evaluation")
    assert locks.scale_e8_allowed(cfg, "gemma1b")
    required[0].write_text("changed\n", encoding="utf-8")
    assert not locks.scale_e8_allowed(cfg, "gemma1b")


def test_token_id_gate_checks_bounds_and_allows_original_vocabularies() -> None:
    """Valid ids pass and any negative or too-large id is rejected."""
    assert_token_ids_in_head([0, 151935], 151936, "original qwen")
    assert_token_ids_in_head([0, 128255], 128256, "original llama")
    with pytest.raises(ValueError, match="262144"):
        assert_token_ids_in_head([262144], 262144, "gemma1b")
    with pytest.raises(ValueError, match="outside output head"):
        assert_token_ids_in_head([-1], 32, "negative")


def test_scale_paths_are_label_scoped() -> None:
    """Scale outputs are rooted below the registration's dedicated roots."""
    cfg = load_config(ROOT / "configs/experiments.yaml")
    assert scale_paths(cfg, "gemma1b") == {
        "results": "results/scale/gemma1b", "reports": "reports/scale/gemma1b"
    }


def test_config_validation_rejects_missing_scale_field_and_colliding_label(tmp_path: Path) -> None:
    """The new scale block is complete and cannot shadow an original family label."""
    cfg = load_config(ROOT / "configs/experiments.yaml")
    missing = copy.deepcopy(cfg)
    del missing["scale"]["models"]["gemma1b"]["d_model"]
    missing_path = tmp_path / "missing.yaml"
    missing_path.write_text(yaml.safe_dump(missing), encoding="utf-8")
    with pytest.raises(ConfigError, match="scale.models.gemma1b fields differ"):
        load_config(missing_path)
    collision = copy.deepcopy(cfg)
    collision["scale"]["models"]["gemma"] = collision["scale"]["models"].pop("gemma1b")
    collision_path = tmp_path / "collision.yaml"
    collision_path.write_text(yaml.safe_dump(collision), encoding="utf-8")
    with pytest.raises(ConfigError, match="exactly the six registered"):
        load_config(collision_path)


def test_scale_provenance_fields_are_conditional(tmp_path: Path) -> None:
    """Scale sidecars record label/cache/tag, while original sidecars gain no fields."""
    cfg = load_config(ROOT / "configs/experiments.yaml")
    run = capture_run_git(ROOT, cfg)
    base = {
        "repo_root": ROOT,
        "unit_key": {"model": "gemma"},
        "entrypoint": None,
        "dtype": "torch.bfloat16",
        "batch_size": 1,
        "expected_row_count": 1,
        "run_git": run,
    }
    original = build_provenance(cfg, model_id="org/original", model_revision="c" * 40, **base)
    assert not {"model_label", "family", "cache_dir", "registration_tag", "registration_tag_commit"}.intersection(original)
    scale = build_provenance(
        cfg, model_id="google/gemma-3-1b-pt", model_revision=cfg["scale"]["models"]["gemma1b"]["revision"],
        model_label="gemma1b", family="gemma", cache_dir="/datastore/luannt/shared/models", **base,
    )
    assert scale["model_label"] == "gemma1b"
    assert scale["family"] == "gemma"
    assert scale["cache_dir"] == "/datastore/luannt/shared/models"
    assert scale["registration_tag"] == "prereg-v1.5-scale"
    assert scale["registration_tag_commit"] is not None


def test_tiny_text_only_gemma_paths_hooks_and_lens_logits() -> None:
    """Gemma3ForCausalLM exposes its own decoder paths and preserves residual/lens identities."""
    from vilens.hooks import record

    cfg = load_config(ROOT / "configs/experiments.yaml")
    entry = cfg["scale"]["models"]["gemma1b"]
    text_cfg = Gemma3TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=8,
        _attn_implementation="eager",
    )
    text_cfg._attn_implementation = "eager"
    model = Gemma3ForCausalLM(text_cfg).eval()
    spec = model_entry(cfg, "gemma1b")
    loaded = wrap_model(model, None, "gemma", cfg, spec=spec)
    assert loaded.decoder is model.model
    assert loaded.layers == list(model.model.layers)
    assert loaded.final_norm is model.model.norm
    assert loaded.lm_head is model.lm_head
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask = torch.ones_like(ids)
    recording = record(loaded, ids, mask, positions=torch.tensor([[0, 1, 2, 3]]), components=True)
    residual = recording.resid
    components = recording.attn + recording.mlp
    error = torch.max(torch.abs(residual[1:] - residual[:-1] - components))
    assert float(error) < 2e-4
    lens = LensHead.from_loaded(loaded, "model")
    final_logits = lens.logits(residual[-1, 0])
    torch.testing.assert_close(final_logits, recording.logits[0], atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("family", ["llama", "qwen"])
def test_tiny_untied_lens_uses_output_head_and_reproduces_logits(family: str) -> None:
    """Untied output heads remain the lens unembedding instead of input embeddings."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from vilens.hooks import record

    cfg = load_config(ROOT / "configs/experiments.yaml")
    if family == "llama":
        hf_cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
            _attn_implementation="eager",
        )
        model = LlamaForCausalLM(hf_cfg).eval()
    else:
        hf_cfg = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            tie_word_embeddings=False, _attn_implementation="eager",
        )
        model = Qwen3ForCausalLM(hf_cfg).eval()
    loaded = wrap_model(model, None, family, cfg)
    assert loaded.lm_head is model.lm_head
    assert loaded.lm_head is not loaded.embed_tokens
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    recording = record(loaded, ids, torch.ones_like(ids), positions=torch.tensor([[0, 1, 2, 3]]))
    lens = LensHead.from_loaded(loaded, "model")
    logits = lens.logits(recording.resid[-1, 0])
    torch.testing.assert_close(logits, recording.logits[0], atol=1e-4, rtol=1e-4)
