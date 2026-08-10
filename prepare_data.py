"""Prepare and inspect RedundancyLM's streamed FineWeb-Edu examples locally.

This script downloads and tokenizes data through Hugging Face. It never
creates a Tinker client, samples a model, or incurs Tinker usage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from redundancy_data import (
    DocumentExample,
    ensure_eval_manifest,
    heldout_hashes,
    load_eval_documents,
    manifest_split_hash,
    training_document_stream,
)
from redundancy_utils import (
    MISSING_MARKER,
    apply_corruption,
    decoder_prompt_tokens,
    encode_no_special,
    redundancy_prompt_tokens,
    sample_corruption_masks,
)
from run_train import DEFAULT_BASE_MODEL, TrainConfig


def preview_row(
    tokenizer: Any,
    document: DocumentExample,
    *,
    split: str,
    missing_span_len: int,
    seed: int,
) -> dict[str, Any]:
    """Create one deterministic, inspectable token-space corruption."""
    mask = sample_corruption_masks(
        len(document.tokens),
        missing_span_len,
        1,
        seed=int(document.document_hash[:16], 16) ^ seed,
    )[0]
    marker_tokens = encode_no_special(tokenizer, MISSING_MARKER)
    corruption = apply_corruption(document.tokens, mask, marker_tokens)
    redundancy_prompt = redundancy_prompt_tokens(tokenizer, document.tokens)
    no_redundancy_prompt = decoder_prompt_tokens(
        tokenizer, corruption.damaged_tokens, None
    )
    assert corruption.target_tokens == document.tokens[mask.start : mask.end]
    return {
        "split": split,
        "document_hash": document.document_hash,
        "dataset_index": document.dataset_index,
        "window_offset": document.window_offset,
        "document_token_count": len(document.tokens),
        "document_tokens": document.tokens,
        "document_text": tokenizer.decode(document.tokens),
        "deletion": {
            "start": mask.start,
            "end": mask.end,
            "length": mask.length,
        },
        "target_tokens": corruption.target_tokens,
        "target_text": tokenizer.decode(corruption.target_tokens),
        "damaged_tokens": corruption.damaged_tokens,
        "damaged_text": tokenizer.decode(corruption.damaged_tokens),
        "redundancy_writer_prompt_token_count": len(redundancy_prompt),
        "redundancy_writer_prompt_text": tokenizer.decode(redundancy_prompt),
        "decoder_no_redundancy_prompt_token_count": len(no_redundancy_prompt),
        "decoder_no_redundancy_prompt_text": tokenizer.decode(no_redundancy_prompt),
        "ordering_note": (
            "During training the redundancy candidate is sampled from the intact "
            "document before this deletion mask is selected."
        ),
    }


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            )


def write_markdown(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    lines = [
        "# RedundancyLM local dataset preview",
        "",
        "This file is generated locally and ignored by Git. No Tinker API call "
        "was made.",
        "",
    ]
    for index, row in enumerate(rows, start=1):
        deletion = row["deletion"]
        lines.extend(
            [
                f"## {index}. {row['split']} example",
                "",
                f"- Hash: `{row['document_hash']}`",
                f"- FineWeb-Edu stream index: `{row['dataset_index']}`",
                f"- Window offset: `{row['window_offset']}`",
                (
                    f"- Deletion: tokens `{deletion['start']}:{deletion['end']}` "
                    f"({deletion['length']} tokens)"
                ),
                "",
                "### Intact document window",
                "",
                "```text",
                str(row["document_text"]),
                "```",
                "",
                "### Damaged document",
                "",
                "```text",
                str(row["damaged_text"]),
                "```",
                "",
                "### Exact reconstruction target",
                "",
                "```text",
                str(row["target_text"]),
                "```",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--document-len", type=int)
    parser.add_argument("--missing-span-len", type=int)
    parser.add_argument("--window-mode", choices=["first", "random"])
    parser.add_argument("--manifest-documents", type=int)
    parser.add_argument("--eval-preview", type=int, default=4)
    parser.add_argument("--train-preview", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", default="data/eval_manifest.jsonl")
    parser.add_argument("--output", default="data/dataset_preview.jsonl")
    parser.add_argument("--markdown", default="data/dataset_preview.md")
    args = parser.parse_args(argv)
    for name in ("eval_preview", "train_preview", "seed"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    for name in ("document_len", "missing_span_len", "manifest_documents"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.eval_preview + args.train_preview == 0:
        parser.error("at least one preview example is required")
    return args


def main() -> None:
    args = parse_args()
    defaults = TrainConfig.smoke() if args.smoke else TrainConfig()
    document_len = args.document_len or defaults.document_len
    missing_span_len = args.missing_span_len or defaults.missing_span_len
    window_mode = args.window_mode or defaults.window_mode
    manifest_documents = (
        args.manifest_documents or defaults.manifest_documents
    )
    if document_len < missing_span_len + 16:
        raise ValueError(
            "document length must fit the deletion plus 8-token boundaries"
        )

    from transformers import AutoTokenizer

    print(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    print(
        f"Preparing {manifest_documents} held-out hashes from streamed "
        "FineWeb-Edu (no Tinker calls)..."
    )
    manifest = ensure_eval_manifest(
        tokenizer,
        args.manifest,
        required_documents=manifest_documents,
        document_len=document_len,
        window_mode=window_mode,
        seed=args.seed,
    )
    evaluation_hashes = heldout_hashes(manifest)

    eval_documents: list[DocumentExample] = []
    if args.eval_preview:
        eval_documents = load_eval_documents(
            tokenizer,
            manifest,
            count=args.eval_preview,
            document_len=document_len,
            window_mode=window_mode,
            seed=args.seed,
        )
    train_iterator = training_document_stream(
        tokenizer,
        evaluation_hashes,
        document_len=document_len,
        window_mode=window_mode,
        seed=args.seed,
    )
    train_documents = [next(train_iterator) for _ in range(args.train_preview)]
    assert all(
        document.document_hash not in evaluation_hashes
        for document in train_documents
    )

    rows = [
        preview_row(
            tokenizer,
            document,
            split="evaluation",
            missing_span_len=missing_span_len,
            seed=args.seed,
        )
        for document in eval_documents
    ]
    rows.extend(
        preview_row(
            tokenizer,
            document,
            split="training",
            missing_span_len=missing_span_len,
            seed=args.seed,
        )
        for document in train_documents
    )
    output_path = Path(args.output)
    markdown_path = Path(args.markdown)
    write_jsonl(output_path, rows)
    write_markdown(markdown_path, rows)
    print(f"Manifest: {args.manifest} ({len(manifest)} unique hashes)")
    print(f"Split hash: {manifest_split_hash(manifest)}")
    print(f"Machine-readable preview: {output_path} ({len(rows)} examples)")
    print(f"Readable preview: {markdown_path}")


if __name__ == "__main__":
    main()
