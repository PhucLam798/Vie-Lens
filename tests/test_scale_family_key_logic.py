from __future__ import annotations

import csv
from pathlib import Path
import shutil

import pytest

import job_scale_equiv
from vilens.analysis import m1
from vilens.config import load_config
from vilens.scale_analysis import input_family_key


class TinyTokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = dict(vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


SCALE_FAMILIES = (
    ("gemma12b", "gemma"),
    ("qwen8b", "qwen"),
    ("llama8b", "llama"),
    ("gemma1b", "gemma"),
    ("qwen1p7b", "qwen"),
    ("llama1b", "llama"),
)


def _tokenizer_fixture() -> TinyTokenizer:
    vocab = {"test": 1, "▁test": 2, "Ġtest": 3, "<0xE6>": 4}
    vocab.update({char: 10 + byte for byte, char in m1._byte_to_unicode().items()})
    return TinyTokenizer(vocab)


@pytest.mark.parametrize(("label", "family"), SCALE_FAMILIES)
def test_m1_family_dispatch_receives_registered_family_for_scale_labels(
    label: str, family: str
) -> None:
    cfg = load_config("configs/experiments.yaml")
    tokenizer = _tokenizer_fixture()
    family_key = input_family_key(cfg, label)
    assert family_key == family

    label_index = m1.vocabulary_prefix_index(tokenizer, family=family_key)
    original_index = m1.vocabulary_prefix_index(tokenizer, family=family)
    assert label_index == original_index
    assert m1.prefix_token_ids(
        tokenizer, " test", family=family_key, language="en", prefix_index=label_index
    ) == m1.prefix_token_ids(
        tokenizer, " test", family=family, language="en", prefix_index=original_index
    )
    assert m1.unicode_prefix_token_id(tokenizer, " 测试", family=family_key) == (
        m1.unicode_prefix_token_id(tokenizer, " 测试", family=family)
    )
    assert m1._prefix_lookup_text("测试", family=family_key) == (
        m1._prefix_lookup_text("测试", family=family)
    )
    assert cfg["inference"]["batch_size"][family_key] == cfg["inference"]["batch_size"][family]


@pytest.mark.parametrize("family", ("gemma", "qwen", "llama"))
def test_original_model_family_mapping_is_identity(family: str) -> None:
    cfg = load_config("configs/experiments.yaml")
    assert input_family_key(cfg, family) == family
    assert family in cfg["inference"]["batch_size"]


def test_family_logic_harness_writes_all_pass_rows_without_model_weights(tmp_path: Path) -> None:
    repo = tmp_path
    (repo / "configs").mkdir()
    shutil.copyfile("configs/experiments.yaml", repo / "configs/experiments.yaml")
    (repo / "derived").mkdir()
    shutil.copyfile("derived/e8_order.jsonl", repo / "derived/e8_order.jsonl")
    output, rows = job_scale_equiv.run_family_logic_check(
        "configs/experiments.yaml",
        "large",
        repo=repo,
        tokenizer_loader=lambda _spec, _cache: _tokenizer_fixture(),
    )
    assert output == repo / "reports/scale/family_logic_check.csv"
    assert {row["label"] for row in rows} == {"gemma12b", "qwen8b", "llama8b"}
    assert {row["site"] for row in rows} == {
        "forward/model scope", "M1 tokenizer family dispatch",
        "family-keyed configuration", "M1 eligibility manifest key", "keyed streams",
        "core manifest and RNG resolvers", "E5 A6 stream resolver", "R2 stream resolver",
        "post-hoc A/B stream resolver", "post-hoc C stream resolver", "E8 order manifest lookup",
    }
    assert all(row["status"] == "PASS" for row in rows)
    with output.open(encoding="utf-8", newline="") as stream:
        written = list(csv.DictReader(stream))
    assert written == rows
