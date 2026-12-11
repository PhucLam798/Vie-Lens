"""Offline R5 corpus verification, exclusions and document-disjoint packing."""

from __future__ import annotations

import json
import csv
import unicodedata
from array import array
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .tuned_lens import sha256_file, verify_manifest_files

R5_TITLE = "R5 tuned lens (registered check D8; run after OPS-47 reversal, after Checkpoint H)"


def load_r5_manifest(path: str | Path) -> dict[str, Any]:
    """Read the R5 corpus manifest and verify every downloaded file before use."""
    with Path(path).open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    verify_manifest_files(manifest)
    return manifest


def build_exclusion_strings(
    prompts_dir: str | Path,
    flores_jsonl: str | Path,
    flores_parquet_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Collect prompt lines and FLORES sentences used by the repository without logging them."""
    prompt_lines: set[str] = set()
    for path in sorted(Path(prompts_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                prompt = record.get("prompt")
                if isinstance(prompt, str):
                    prompt_lines.update(piece for piece in prompt.splitlines() if len(piece) >= 20)

    flores: set[str] = set()
    directions = Path(flores_jsonl)
    if directions.is_file():
        with directions.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    for key in ("sentence", "text"):
                        value = record.get(key)
                        if isinstance(value, str) and value:
                            flores.add(value)

    parquet_root = Path(flores_parquet_dir)
    if parquet_root.is_dir():
        import pyarrow.parquet as pq

        for path in sorted(parquet_root.glob("dev_*.parquet")):
            table = pq.read_table(path, columns=["sentence"])
            flores.update(
                value for value in table.column("sentence").to_pylist()
                if isinstance(value, str) and value
            )
    return sorted(prompt_lines), sorted(flores)


def exclusion_reason(text: str, prompt_lines: Sequence[str], flores_sentences: Sequence[str]) -> str | None:
    """Return the exclusion class when a document contains an exact source substring."""
    if any(needle and needle in text for needle in prompt_lines):
        return "study_prompt"
    if any(needle and needle in text for needle in flores_sentences):
        return "flores"
    return None


def contiguous_ranges(indices: Sequence[int]) -> list[list[int]]:
    """Compress sorted document row indices into inclusive ranges."""
    if not indices:
        return []
    ordered = sorted(set(int(index) for index in indices))
    ranges: list[list[int]] = []
    left = right = ordered[0]
    for index in ordered[1:]:
        if index == right + 1:
            right = index
        else:
            ranges.append([left, right])
            left = right = index
    ranges.append([left, right])
    return ranges


def _write_sequences(
    path: Path, tokens: array, sequence_length: int, token_budget: int
) -> tuple[int, str]:
    """Write complete packed sequences as uint32 and return count and digest."""
    import hashlib

    usable = min(len(tokens), int(token_budget)) // sequence_length * sequence_length
    sequences = np.frombuffer(tokens, dtype=np.uint32, count=usable).reshape(-1, sequence_length).copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, sequences, allow_pickle=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return int(sequences.shape[0]), digest


def pack_language(
    *,
    parquet_path: str | Path,
    cutoff_row: int,
    tokenizer: Any,
    language: str,
    prompt_lines: Sequence[str],
    flores_sentences: Sequence[str],
    heldout_budget: int,
    train_budget: int,
    sequence_length: int,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Pack one language in parquet row order without writing intermediate token streams."""
    import pyarrow.parquet as pq

    source = Path(parquet_path)
    file_reader = pq.ParquetFile(source)
    if "text" not in file_reader.schema_arrow.names:
        raise ValueError(f"R5 parquet source has no text column: {source}")
    heldout_tokens = array("I")
    train_tokens = array("I")
    heldout_rows: list[int] = []
    train_rows: list[int] = []
    skip_counts = {"study_prompt": 0, "flores": 0}
    characters = documents = 0
    heldout_count = train_count = 0
    row_index = 0
    for batch in file_reader.iter_batches(batch_size=128, columns=["text"]):
        values = batch.column(0).to_pylist()
        for value in values:
            if row_index > int(cutoff_row):
                break
            current_row = row_index
            row_index += 1
            if not isinstance(value, str):
                continue
            text = unicodedata.normalize("NFC", value)
            if len(text) < 200:
                continue
            reason = exclusion_reason(text, prompt_lines, flores_sentences)
            if reason is not None:
                skip_counts[reason] += 1
                continue
            ids = tokenizer.encode(text, add_special_tokens=True)
            if not ids:
                continue
            characters += len(text)
            documents += 1
            if heldout_count < heldout_budget:
                heldout_tokens.extend(ids)
                heldout_rows.append(current_row)
                heldout_count += len(ids)
            elif train_count < train_budget:
                train_tokens.extend(ids)
                train_rows.append(current_row)
                train_count += len(ids)
            if heldout_count >= heldout_budget and train_count >= train_budget:
                break
        if heldout_count >= heldout_budget and train_count >= train_budget:
            break
        if row_index > int(cutoff_row):
            break

    if heldout_count < heldout_budget or train_count < train_budget:
        raise ValueError(
            f"R5 {language} corpus short at inclusive cutoff row {cutoff_row}: "
            f"heldout={heldout_count}/{heldout_budget}, train={train_count}/{train_budget}"
        )
    if set(heldout_rows).intersection(train_rows):
        raise AssertionError(f"R5 document leakage between splits for {language}")
    root = Path(output_dir) / language
    heldout_n, heldout_sha = _write_sequences(
        root / "heldout.npy", heldout_tokens, sequence_length, heldout_budget
    )
    train_n, train_sha = _write_sequences(
        root / "train.npy", train_tokens, sequence_length, train_budget
    )
    return {
        "language": language,
        "rows_read": min(row_index, int(cutoff_row) + 1),
        "documents_used": documents,
        "characters": characters,
        "skip_counts": skip_counts,
        "heldout": {
            "document_ranges": contiguous_ranges(heldout_rows),
            "documents": len(heldout_rows),
            "tokens_with_bos": heldout_count,
            "sequences": heldout_n,
            "path": str(root / "heldout.npy"),
            "sha256": heldout_sha,
        },
        "train": {
            "document_ranges": contiguous_ranges(train_rows),
            "documents": len(train_rows),
            "tokens_with_bos": train_count,
            "sequences": train_n,
            "path": str(root / "train.npy"),
            "sha256": train_sha,
        },
    }


def _ranges_overlap(left: Sequence[Sequence[int]], right: Sequence[Sequence[int]]) -> bool:
    """Return whether inclusive document-index ranges overlap."""
    return any(
        max(int(a0), int(b0)) <= min(int(a1), int(b1))
        for a0, a1 in left
        for b0, b1 in right
    )


def _reusable_packed_manifest(
    manifest_path: Path,
    *,
    output_dir: Path,
    languages: Sequence[str],
    expected_sequences: Mapping[str, int],
    sequence_length: int,
    corpus_manifest_sha256: str,
    tokenizer: Mapping[str, str],
) -> dict[str, Any] | None:
    """Load a complete packed manifest only when all array hashes/shapes verify."""
    if not manifest_path.is_file():
        return None
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            packed = json.load(stream)
        if packed.get("title") != R5_TITLE:
            return None
        if packed.get("corpus_manifest_sha256") != corpus_manifest_sha256:
            return None
        if packed.get("tokenizer") != dict(tokenizer):
            return None
        if int(packed.get("sequence_length", -1)) != int(sequence_length):
            return None
        packed_languages = packed.get("languages")
        if not isinstance(packed_languages, dict) or set(packed_languages) != set(languages):
            return None
        for language in languages:
            entry = packed_languages[language]
            for split in ("heldout", "train"):
                split_entry = entry[split]
                expected = int(expected_sequences[split])
                path = output_dir / language / f"{split}.npy"
                if int(split_entry["sequences"]) != expected:
                    return None
                if Path(split_entry["path"]).resolve() != path.resolve():
                    return None
                if not isinstance(split_entry.get("document_ranges"), list):
                    return None
                if sha256_file(path) != split_entry["sha256"]:
                    return None
                array_data = np.load(path, mmap_mode="r", allow_pickle=False)
                if array_data.dtype != np.dtype(np.uint32):
                    return None
                if array_data.shape != (expected, int(sequence_length)):
                    return None
            heldout = entry["heldout"].get("document_ranges", [])
            train = entry["train"].get("document_ranges", [])
            if _ranges_overlap(heldout, train):
                return None
            if int(entry.get("documents_used", 0)) < 1:
                return None
            skip_counts = entry.get("skip_counts")
            if not isinstance(skip_counts, dict) or not {
                "study_prompt", "flores"
            }.issubset(skip_counts):
                return None
        packed["reused"] = True
        return packed
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _write_c0_report(
    csv_path: Path,
    packed: Mapping[str, Any],
    languages: Sequence[str],
    *,
    reused: bool,
) -> None:
    """Write per-language C0 evidence for a fresh or reused set of arrays."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "table_title", "language", "train_sequences", "heldout_sequences",
                "documents_used", "prompt_skips", "flores_skips", "reused", "gate",
            ],
        )
        writer.writeheader()
        for language in languages:
            row = packed["languages"][language]
            train_ranges = row["train"].get("document_ranges", [])
            heldout_ranges = row["heldout"].get("document_ranges", [])
            ranges_disjoint = not _ranges_overlap(heldout_ranges, train_ranges)
            counts_ok = (
                int(row["train"]["sequences"]) == int(packed["expected_sequences"]["train"])
                and int(row["heldout"]["sequences"]) == int(packed["expected_sequences"]["heldout"])
            )
            writer.writerow({
                "table_title": R5_TITLE,
                "language": language,
                "train_sequences": row["train"]["sequences"],
                "heldout_sequences": row["heldout"]["sequences"],
                "documents_used": row["documents_used"],
                "prompt_skips": row["skip_counts"].get("study_prompt", 0),
                "flores_skips": row["skip_counts"].get("flores", 0),
                "reused": str(bool(reused)).lower(),
                "gate": "PASS (reused)" if reused and counts_ok and ranges_disjoint else (
                    "PASS" if counts_ok and ranges_disjoint else "FAIL"
                ),
            })


def run_pack_stage(cfg: Mapping[str, Any], repo_root: str | Path) -> dict[str, Any]:
    """Verify source bytes, pack each language, and write the C0 manifest and CSV."""
    from . import models

    root = Path(repo_root)
    r5 = cfg["r5"]
    corpus = r5["corpus"]
    manifest_path = Path(corpus["manifest"])
    manifest = load_r5_manifest(manifest_path)
    committed = root / corpus["committed_manifest"]
    if not committed.is_file() or sha256_file(committed) != sha256_file(manifest_path):
        raise ValueError("R5 committed corpus manifest differs from the cache manifest")
    manifest_out = root / r5["packing"]["report_manifest"]
    languages_requested = [str(language) for language in corpus["languages"]]
    expected_sequences = {
        str(split): int(count)
        for split, count in r5["packing"]["expected_sequences"].items()
    }
    tokenizer_cfg = r5["tokenizers"]["llama"]
    reused = _reusable_packed_manifest(
        manifest_out,
        output_dir=Path(r5["packing"]["output_dir"]),
        languages=languages_requested,
        expected_sequences=expected_sequences,
        sequence_length=int(r5["packing"]["sequence_length"]),
        corpus_manifest_sha256=sha256_file(manifest_path),
        tokenizer={
            "hf_id": str(tokenizer_cfg["hf_id"]),
            "revision": str(tokenizer_cfg["revision"]),
        },
    )
    if reused is not None:
        reused["expected_sequences"] = expected_sequences
        _write_c0_report(
            root / r5["gates"]["c0"]["report"],
            reused,
            languages_requested,
            reused=True,
        )
        return reused

    prompt_lines, flores_sentences = build_exclusion_strings(
        root / corpus["excluded_prompt_dir"],
        root / corpus["flores_directions"],
        root / corpus["flores_parquet_dir"],
    )
    model_entry = tokenizer_cfg
    spec = models.ModelSpec(
        "base", "llama", str(model_entry["hf_id"]), str(model_entry["revision"])
    )
    tokenizer = models.load_tokenizer(spec, cfg["paths"]["model_cache"])
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("R5 packing requires the pinned fast Llama tokenizer")

    languages: dict[str, Any] = {}
    for language in corpus["languages"]:
        source_entry = manifest["languages"][language]
        shard = source_entry["shards_used"][0]
        config_name = str(corpus["configs"][language])
        candidates = [item for item in manifest["files"] if item["config"] == config_name]
        if len(candidates) != 1:
            raise ValueError(f"R5 manifest must identify one selected source shard for {language}")
        file_entry = candidates[0]
        result = pack_language(
            parquet_path=file_entry["path"],
            cutoff_row=int(shard["cutoff_row"]),
            tokenizer=tokenizer,
            language=str(language),
            prompt_lines=prompt_lines,
            flores_sentences=flores_sentences,
            heldout_budget=int(corpus["heldout_tokens"]),
            train_budget=int(corpus["train_tokens"]),
            sequence_length=int(r5["packing"]["sequence_length"]),
            output_dir=r5["packing"]["output_dir"],
        )
        result.update({
            "config": config_name,
            "source": file_entry,
            "cutoff_row_inclusive": int(shard["cutoff_row"]),
            "manifest_documents_read": int(source_entry["documents_read"]),
        })
        languages[str(language)] = result

    packed = {
        "title": R5_TITLE,
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "tokenizer": {"hf_id": spec.hf_id, "revision": spec.revision},
        "sequence_length": int(r5["packing"]["sequence_length"]),
        "expected_sequences": expected_sequences,
        "languages": languages,
        "reused": False,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(packed, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_out)

    _write_c0_report(
        root / r5["gates"]["c0"]["report"],
        packed,
        languages_requested,
        reused=False,
    )
    if any(
        languages[language]["train"]["sequences"] != int(r5["packing"]["expected_sequences"]["train"])
        or languages[language]["heldout"]["sequences"] != int(r5["packing"]["expected_sequences"]["heldout"])
        for language in corpus["languages"]
    ):
        raise ValueError("R5 C0 failed: packed sequence counts differ from the expected counts")
    return packed

