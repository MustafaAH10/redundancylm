"""FineWeb-Edu streaming, deterministic windows, and hash-safe evaluation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any


DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_SPLIT = "train"


@dataclass(frozen=True)
class DocumentExample:
    document_hash: str
    dataset_index: int
    window_offset: int
    tokens: list[int]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def document_hash(text: str) -> str:
    normalized = normalize_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def stable_window_offset(
    doc_hash: str,
    token_count: int,
    document_len: int,
    mode: str,
    seed: int,
) -> int:
    if token_count < document_len:
        raise ValueError("document is shorter than requested window")
    if mode == "first":
        return 0
    if mode != "random":
        raise ValueError(f"unknown window mode: {mode}")
    choices = token_count - document_len + 1
    digest = hashlib.sha256(f"{doc_hash}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % choices


def window_key(document_len: int, mode: str, seed: int) -> str:
    return f"{document_len}:{mode}:{seed}"


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return []
    rows = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_manifest(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["dataset_index"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def manifest_split_hash(rows: Sequence[dict[str, Any]]) -> str:
    hashes = sorted(str(row["document_hash"]) for row in rows)
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()


def heldout_hashes(rows: Sequence[dict[str, Any]]) -> set[str]:
    return {str(row["document_hash"]) for row in rows}


def eligible_manifest_rows(
    rows: Sequence[dict[str, Any]],
    *,
    document_len: int,
    window_mode: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Return manifest rows that have a cached window for this exact config."""
    key = window_key(document_len, window_mode, seed)
    return [
        row
        for row in sorted(rows, key=lambda item: int(item["dataset_index"]))
        if key in row.get("window_offsets", {})
    ]


def is_training_document(doc_hash: str, evaluation_hashes: set[str]) -> bool:
    return doc_hash not in evaluation_hashes


def _stream_dataset(dataset_name: str = DATASET_NAME, split: str = DATASET_SPLIT):
    from datasets import load_dataset

    # A one-row Arrow batch lets early-stopped streaming iterators close
    # cleanly. Larger batches can leave a remote scanner alive at interpreter
    # shutdown after we have collected the small number of rows we need.
    return load_dataset(
        dataset_name, split=split, streaming=True, batch_size=1
    )


def ensure_eval_manifest(
    tokenizer: object,
    path: str | Path,
    *,
    required_documents: int,
    document_len: int,
    window_mode: str,
    seed: int,
    dataset_name: str = DATASET_NAME,
    split: str = DATASET_SPLIT,
) -> list[dict[str, Any]]:
    """Create/extend a text-free manifest and populate this config's offsets."""
    manifest_path = Path(path)
    rows = read_manifest(manifest_path)
    by_hash = {str(row["document_hash"]): row for row in rows}
    key = window_key(document_len, window_mode, seed)
    cached_eligible = sum(
        key in row.get("window_offsets", {})
        for row in rows
    )
    if cached_eligible >= required_documents:
        return rows
    eligible = 0

    for dataset_index, record in enumerate(_stream_dataset(dataset_name, split)):
        text = record.get("text")
        if not isinstance(text, str) or not normalize_text(text):
            continue
        doc_hash = document_hash(text)
        tokens = list(tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]
        existing = by_hash.get(doc_hash)
        if existing is not None:
            # A duplicate corpus record has the same hash but is not a second
            # held-out document.
            if int(existing["dataset_index"]) != dataset_index:
                continue
            if len(tokens) >= document_len:
                existing.setdefault("record_id", record.get("id"))
                offsets = existing.setdefault("window_offsets", {})
                offsets[key] = stable_window_offset(
                    doc_hash, len(tokens), document_len, window_mode, seed
                )
                existing["token_count"] = len(tokens)
                eligible += 1
        elif len(tokens) >= document_len and eligible < required_documents:
            row = {
                "dataset": dataset_name,
                "split": split,
                "dataset_index": dataset_index,
                "record_id": record.get("id"),
                "document_hash": doc_hash,
                "token_count": len(tokens),
                "window_offsets": {
                    key: stable_window_offset(
                        doc_hash, len(tokens), document_len, window_mode, seed
                    )
                },
            }
            rows.append(row)
            by_hash[doc_hash] = row
            eligible += 1
        if eligible >= required_documents:
            break
    if eligible < required_documents:
        raise RuntimeError(
            f"FineWeb-Edu stream ended with only {eligible} valid held-out documents"
        )
    _write_manifest(manifest_path, rows)
    return rows


def load_eval_documents(
    tokenizer: object,
    manifest_rows: Sequence[dict[str, Any]],
    *,
    count: int,
    document_len: int,
    window_mode: str,
    seed: int,
    dataset_name: str = DATASET_NAME,
    split: str = DATASET_SPLIT,
) -> list[DocumentExample]:
    key = window_key(document_len, window_mode, seed)
    wanted = {
        int(row["dataset_index"]): row
        for row in manifest_rows
        if key in row.get("window_offsets", {})
    }
    examples: list[DocumentExample] = []
    for dataset_index, record in enumerate(_stream_dataset(dataset_name, split)):
        row = wanted.get(dataset_index)
        if row is None:
            continue
        text = record.get("text")
        if not isinstance(text, str):
            raise RuntimeError(f"manifest row {dataset_index} no longer has text")
        actual_hash = document_hash(text)
        if actual_hash != row["document_hash"]:
            raise RuntimeError(
                f"FineWeb-Edu drift at stream index {dataset_index}: hash changed"
            )
        if row.get("record_id") is not None and record.get("id") != row["record_id"]:
            raise RuntimeError(
                f"FineWeb-Edu drift at stream index {dataset_index}: record id changed"
            )
        tokens = list(tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]
        offset = int(row["window_offsets"][key])
        window = tokens[offset : offset + document_len]
        if len(window) != document_len:
            raise RuntimeError(f"invalid cached window at index {dataset_index}")
        examples.append(
            DocumentExample(actual_hash, dataset_index, offset, window)
        )
        if len(examples) >= count:
            return examples
    raise RuntimeError(f"found only {len(examples)} of {count} manifest documents")


def training_document_stream(
    tokenizer: object,
    evaluation_hashes: set[str],
    *,
    document_len: int,
    window_mode: str,
    seed: int,
    dataset_name: str = DATASET_NAME,
    split: str = DATASET_SPLIT,
) -> Iterator[DocumentExample]:
    for dataset_index, record in enumerate(_stream_dataset(dataset_name, split)):
        text = record.get("text")
        if not isinstance(text, str) or not normalize_text(text):
            continue
        doc_hash = document_hash(text)
        if not is_training_document(doc_hash, evaluation_hashes):
            continue
        tokens = list(tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]
        if len(tokens) < document_len:
            continue
        offset = stable_window_offset(
            doc_hash, len(tokens), document_len, window_mode, seed
        )
        yield DocumentExample(
            document_hash=doc_hash,
            dataset_index=dataset_index,
            window_offset=offset,
            tokens=tokens[offset : offset + document_len],
        )
