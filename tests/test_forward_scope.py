from __future__ import annotations

from copy import deepcopy

from vilens.config import load_config
from vilens.forward_scope import configure_forward_scope
from vilens.models import model_entry
from vilens.tokenize import assert_token_ids_in_head
import job_ps_steer


def test_default_forward_scope_preserves_config_object_and_paths() -> None:
    cfg = load_config("configs/experiments.yaml")
    original = deepcopy(cfg)
    resolved, family = configure_forward_scope(cfg, None, equiv_fwd=False, repo=".")
    assert resolved is cfg
    assert family is None
    assert resolved == original


def test_equiv_forward_scope_isolated_and_family_keyed() -> None:
    cfg = load_config("configs/experiments.yaml")
    scoped, family = configure_forward_scope(cfg, "llama", equiv_fwd=True, repo="/repo")
    assert family == "llama"
    assert scoped["_active_model_label"] == "llama"
    assert scoped["pd"]["families"] == ["llama"]
    assert scoped["pd"]["results_dir"] == "/repo/results/scale/_equiv_fwd/llama/pd"
    assert cfg["pd"]["results_dir"] == "results/pd"
    spec = model_entry(scoped, family)
    assert spec.hf_id == model_entry(cfg, "llama").hf_id
    assert spec.revision == model_entry(cfg, "llama").revision
    assert spec.cache_dir == cfg["paths"]["model_cache"]


def test_scale_forward_scope_uses_registered_spec_and_family_runtime_keys() -> None:
    cfg = load_config("configs/experiments.yaml")
    scoped, family = configure_forward_scope(cfg, "gemma1b", equiv_fwd=False, repo="/repo")
    assert family == "gemma"
    assert scoped["e1"]["families"] == ["gemma"]
    assert scoped["inference"]["batch_size"][family] == cfg["inference"]["batch_size"]["gemma"]
    spec = model_entry(scoped, family)
    registered = cfg["scale"]["models"]["gemma1b"]
    assert (spec.hf_id, spec.revision, spec.cache_dir, spec.model_class) == (
        registered["hf_id"], registered["revision"], registered["cache_dir"], registered["model_class"]
    )
    assert spec.module_paths == registered["module_paths"]


def test_token_id_gate_is_noop_at_original_head_sizes_and_rejects_gemma1b_overflow() -> None:
    for vocab_size in (128256, 151936, 262208):
        assert_token_ids_in_head([0, vocab_size - 1], vocab_size, "original test")
    try:
        assert_token_ids_in_head([262144], 262144, "Gemma 1B head")
    except ValueError as exc:
        assert "outside output head" in str(exc)
    else:
        raise AssertionError("id equal to V must be rejected")


def test_scale_e8_preflight_marks_downstream_pd_inputs_not_yet_generated(monkeypatch) -> None:
    cfg = load_config("configs/experiments.yaml")
    cfg["_active_model_label"] = "gemma12b"
    cfg["pd"]["results_dir"] = "results/scale/_uncreated-s3c-pd"
    monkeypatch.setattr(job_ps_steer, "FAMILIES", ("gemma",))
    monkeypatch.setattr(job_ps_steer, "FORMATS", ("translation",))
    table, failures = job_ps_steer._input_table(
        cfg, "trial", {"gemma": {"translation": [], "repetition": []}}, {"gemma": {}},
        allow_missing_scale_pd=True,
    )
    assert "SKIPPED" in table
    assert "not yet generated; P-D precedes E8" in table
    assert not failures
