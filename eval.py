"""Evaluate RedundancyLM checkpoints on fixed FineWeb-Edu documents."""

from __future__ import annotations

import argparse
import asyncio
import csv
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from statistics import mean
from typing import Any, TypeVar

import numpy as np
from dotenv import load_dotenv
from redundancy_data import (
    eligible_manifest_rows,
    ensure_eval_manifest,
    load_eval_documents,
    manifest_split_hash,
    read_manifest,
)
from redundancy_utils import (
    CorruptionMask,
    apply_corruption,
    decoder_prompt_tokens,
    deletion_aware_prompt_tokens,
    encode_no_special,
    free_running_token_accuracy,
    longest_matching_prefix,
    normal_completion_tokens,
    redundancy_character_stats,
    redundancy_prompt_tokens,
    random_redundancy_tokens,
    sample_corruption_masks,
    sample_stratified_corruption_masks,
    select_topk_surprisal_tokens,
    summary_prompt_tokens,
    target_coverage_mask,
    tokenizer_fingerprint,
    MISSING_MARKER,
)


T = TypeVar("T")
DEFAULT_LENGTHS = (8, 16, 24, 32, 48)
CONDITIONS = (
    "No redundancy",
    "Random redundancy",
    "Document tail",
    "Top-K surprisal",
    "Short summary",
    "Learned redundancy",
    "Frozen decoder / no redundancy",
    "Frozen decoder / learned redundancy",
)
FACTORIAL_CONDITIONS = (
    "Trained decoder / no redundancy",
    "Base writer + trained decoder",
    "Learned writer + trained decoder",
    "Base decoder / no redundancy",
    "Base writer + base decoder",
    "Learned writer + base decoder",
)


@dataclass(frozen=True)
class EvalTask:
    document_hash: str
    dataset_index: int
    document_tokens: list[int]
    mask: CorruptionMask
    condition: str
    redundancy_tokens: list[int] | None
    damaged_tokens: list[int]
    target_tokens: list[int]
    decoder_role: str = "trained"


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


async def gather_limited(
    factories: Sequence[Callable[[], Awaitable[T]]], concurrency: int
) -> list[T]:
    semaphore = asyncio.Semaphore(concurrency)

    async def run(factory: Callable[[], Awaitable[T]]) -> T:
        async with semaphore:
            return await factory()

    return await asyncio.gather(*(run(factory) for factory in factories))


def position_quartile(mask: CorruptionMask, document_len: int) -> int:
    midpoint = (mask.start + mask.end) / 2
    return min(4, int(4 * midpoint / document_len) + 1)


def token_categories(text: str, rare: bool) -> list[str]:
    stripped = text.strip()
    categories = []
    if any(char.isdigit() for char in text):
        categories.append("numeric")
    if stripped and stripped[0].isalpha() and stripped[0].isupper():
        categories.append("capitalized")
    nonspace = [char for char in text if not char.isspace()]
    if nonspace and all(not char.isalnum() for char in nonspace):
        categories.append("punctuation")
    if rare:
        categories.append("rare")
    return categories


async def generate_redundancy_sequences(
    sampler: Any,
    types: Any,
    prompts: Sequence[list[int]],
    max_tokens: int,
    seed: int,
    concurrency: int,
) -> list[list[int]]:
    factories = []
    for index, prompt in enumerate(prompts):
        async def request(prompt: list[int] = prompt, index: int = index) -> list[int]:
            response = await sampler.sample_async(
                prompt=types.ModelInput.from_ints(prompt),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=max_tokens, temperature=0.0, seed=seed + index
                ),
            )
            return list(response.sequences[0].tokens)

        factories.append(request)
    return await gather_limited(factories, concurrency)


async def generate_surprisal_redundancy(
    sampler: Any,
    types: Any,
    documents: Sequence[list[int]],
    max_tokens: int,
    seed: int,
    concurrency: int,
) -> list[list[int]]:
    """Extract the highest-surprisal frozen-base tokens in source order."""
    factories = []
    for index, document in enumerate(documents):
        async def request(
            document: list[int] = document, index: int = index
        ) -> list[int]:
            response = await sampler.sample_async(
                prompt=types.ModelInput.from_ints(document),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    seed=seed + index,
                ),
                include_prompt_logprobs=True,
            )
            if response.prompt_logprobs is None:
                raise RuntimeError(
                    "Tinker omitted prompt log probabilities for surprisal baseline"
                )
            return select_topk_surprisal_tokens(
                document, response.prompt_logprobs, max_tokens
            )

        factories.append(request)
    return await gather_limited(factories, concurrency)


async def score_and_reconstruct(
    decoder_sampler: Any,
    types: Any,
    tokenizer: Any,
    task: EvalTask,
    target_frequency: Counter[int],
    seed: int,
) -> dict[str, Any]:
    prompt = decoder_prompt_tokens(
        tokenizer, task.damaged_tokens, task.redundancy_tokens
    )
    scored_input = prompt + task.target_tokens
    score_response, reconstruction_response = await asyncio.gather(
        decoder_sampler.sample_async(
            prompt=types.ModelInput.from_ints(scored_input),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=1, temperature=0.0, seed=seed
            ),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=1,
        ),
        decoder_sampler.sample_async(
            prompt=types.ModelInput.from_ints(prompt),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=len(task.target_tokens), temperature=0.0, seed=seed
            ),
        ),
    )
    prompt_logprobs = score_response.prompt_logprobs
    topk = score_response.topk_prompt_logprobs
    if prompt_logprobs is None or topk is None:
        raise RuntimeError("Tinker did not return requested prompt log probabilities")
    target_logprobs = prompt_logprobs[len(prompt) :]
    target_topk = topk[len(prompt) :]
    if len(target_logprobs) != len(task.target_tokens):
        raise RuntimeError("target logprob slice is misaligned")
    if any(value is None for value in target_logprobs):
        raise RuntimeError("target logprob slice contains an undefined first-token value")
    top1_tokens = []
    for choices in target_topk:
        if not choices:
            raise RuntimeError("top-1 target distribution is missing")
        top1_tokens.append(int(choices[0][0]))
    prediction = list(reconstruction_response.sequences[0].tokens)
    target = task.target_tokens
    category_matches: dict[str, list[int]] = defaultdict(list)
    for expected, predicted in zip(target, top1_tokens, strict=True):
        text = tokenizer.decode([expected])
        for category in token_categories(text, target_frequency[expected] <= 2):
            category_matches[category].append(int(expected == predicted))
    redundancy_text = tokenizer.decode(task.redundancy_tokens or [])
    redundancy_stats = redundancy_character_stats(
        redundancy_text, len(task.redundancy_tokens or [])
    )
    values = np.asarray(target_logprobs, dtype=np.float64)
    redundancy_token_ids = set(task.redundancy_tokens or [])
    coverage_mask = [
        expected in redundancy_token_ids for expected in task.target_tokens
    ]
    surface_coverage_mask = target_coverage_mask(
        tokenizer,
        task.target_tokens,
        task.redundancy_tokens or [],
        mode="exact_or_surface",
    )
    return {
        "document_hash": task.document_hash,
        "dataset_index": task.dataset_index,
        "deletion_length": task.mask.length,
        "deletion_start": task.mask.start,
        "deletion_end": task.mask.end,
        "deletion_quartile": position_quartile(
            task.mask, len(task.document_tokens)
        ),
        "condition": task.condition,
        "decoder_role": task.decoder_role,
        "nll": -float(values.mean()),
        "teacher_forced_top1_accuracy": mean(
            int(expected == predicted)
            for expected, predicted in zip(target, top1_tokens, strict=True)
        ),
        "token_accuracy": free_running_token_accuracy(prediction, target),
        "exact_span": int(prediction == target),
        "longest_exact_prefix": longest_matching_prefix(prediction, target),
        "category_correct": {
            category: sum(matches) for category, matches in category_matches.items()
        },
        "category_total": {
            category: len(matches) for category, matches in category_matches.items()
        },
        "redundancy_length": redundancy_stats["token_length"],
        "redundancy_utf8_bytes": redundancy_stats["utf8_bytes"],
        "redundancy_ascii_percentage": redundancy_stats["ascii_percentage"],
        "redundancy_non_ascii_percentage": redundancy_stats["non_ascii_percentage"],
        "redundancy_unique_scripts": redundancy_stats["unique_scripts"],
        "redundancy_text": redundancy_text,
        "target_text": tokenizer.decode(target),
        "reconstruction_text": tokenizer.decode(prediction),
        "target_tokens": target,
        "target_logprobs": values.tolist(),
        "top1_tokens": top1_tokens,
        "redundancy_coverage_mask": coverage_mask,
        "surface_coverage_mask": surface_coverage_mask,
        "reconstruction_tokens": prediction,
    }


def add_nll_reductions(rows: list[dict[str, Any]]) -> None:
    baseline = {
        (
            row["decoder_role"],
            row["document_hash"],
            row["deletion_length"],
            row["deletion_start"],
        ): row
        for row in rows
        if row["condition"]
        in {
            "No redundancy",
            "Frozen decoder / no redundancy",
            "Trained decoder / no redundancy",
            "Base decoder / no redundancy",
        }
    }
    for row in rows:
        key = (
            row["decoder_role"],
            row["document_hash"],
            row["deletion_length"],
            row["deletion_start"],
        )
        baseline_row = baseline[key]
        row["nll_reduction"] = baseline_row["nll"] - row["nll"]
        if "target_logprobs" not in row:
            continue
        target = row["target_tokens"]
        logprobs = row["target_logprobs"]
        baseline_logprobs = baseline_row["target_logprobs"]
        top1 = row["top1_tokens"]
        covered = row["redundancy_coverage_mask"]
        surface_covered = row["surface_coverage_mask"]
        expected_length = len(target)
        assert len(logprobs) == expected_length
        assert len(baseline_logprobs) == expected_length
        assert len(top1) == expected_length
        assert len(covered) == expected_length
        assert len(surface_covered) == expected_length
        assert target == baseline_row["target_tokens"]
        token_deltas = [
            float(with_value - without_value)
            for with_value, without_value in zip(
                logprobs, baseline_logprobs, strict=True
            )
        ]
        correct = [
            int(expected == predicted)
            for expected, predicted in zip(target, top1, strict=True)
        ]
        row["token_delta_logprobs"] = token_deltas
        row["covered_token_count"] = sum(covered)
        row["uncovered_token_count"] = expected_length - sum(covered)
        row["target_token_coverage"] = sum(covered) / expected_length
        row["surface_covered_token_count"] = sum(surface_covered)
        row["surface_uncovered_token_count"] = (
            expected_length - sum(surface_covered)
        )
        row["surface_target_token_coverage"] = (
            sum(surface_covered) / expected_length
        )
        for label, selected in (
            ("covered", covered),
            ("uncovered", [not value for value in covered]),
            ("surface_covered", surface_covered),
            (
                "surface_uncovered",
                [not value for value in surface_covered],
            ),
        ):
            selected_deltas = [
                delta
                for delta, include in zip(token_deltas, selected, strict=True)
                if include
            ]
            selected_correct = [
                value
                for value, include in zip(correct, selected, strict=True)
                if include
            ]
            row[f"{label}_token_delta_nll"] = (
                mean(selected_deltas) if selected_deltas else None
            )
            row[f"{label}_token_accuracy"] = (
                mean(selected_correct) if selected_correct else None
            )


def write_rows_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write nested evaluation rows as a spreadsheet-friendly CSV."""
    if not rows:
        raise ValueError("cannot write an empty evaluation CSV")
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, sort_keys=True)
                        if isinstance(value, (dict, list))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def document_reduction_stats(
    rows: Sequence[dict[str, Any]], *, seed: int = 42
) -> dict[str, float | int | list[float]]:
    """Aggregate correlated deletion cases by document before uncertainty estimates."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["document_hash"]].append(float(row["nll_reduction"]))
    if not grouped:
        raise ValueError("document reduction statistics require at least one row")
    values = np.asarray(
        [mean(items) for _, items in sorted(grouped.items())], dtype=np.float64
    )
    ordered = np.sort(values)
    trim = int(0.1 * len(ordered))
    trimmed = ordered[trim:-trim] if trim and 2 * trim < len(ordered) else ordered
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return {
        "documents": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "trimmed_mean_10pct": float(trimmed.mean()),
        "helped_fraction": float(np.mean(values > 0)),
        "bootstrap_95pct": [
            float(value) for value in np.quantile(bootstrap, [0.025, 0.975])
        ],
    }


def factorial_effects(
    rows: Sequence[dict[str, Any]], *, seed: int = 42
) -> dict[str, dict[str, Any]]:
    """Decompose writer tuning, decoder tuning, and their interaction."""
    required = set(FACTORIAL_CONDITIONS)
    by_case: dict[tuple[str, int, int], dict[str, float]] = defaultdict(dict)
    for row in rows:
        condition = str(row["condition"])
        if condition not in required:
            continue
        key = (
            str(row["document_hash"]),
            int(row["deletion_length"]),
            int(row["deletion_start"]),
        )
        if condition in by_case[key]:
            raise ValueError(f"duplicate factorial row for {key}: {condition}")
        by_case[key][condition] = float(row["nll"])
    if not by_case:
        raise ValueError("factorial effects require factorial evaluation rows")
    incomplete = [
        (key, sorted(required - set(values)))
        for key, values in by_case.items()
        if set(values) != required
    ]
    if incomplete:
        raise ValueError(
            f"incomplete factorial cases; first missing case: {incomplete[0]}"
        )

    def case_effects(values: dict[str, float]) -> dict[str, float]:
        trained_none = values["Trained decoder / no redundancy"]
        trained_base = values["Base writer + trained decoder"]
        trained_learned = values["Learned writer + trained decoder"]
        base_none = values["Base decoder / no redundancy"]
        base_base = values["Base writer + base decoder"]
        base_learned = values["Learned writer + base decoder"]
        writer_gain_trained = trained_base - trained_learned
        writer_gain_base = base_base - base_learned
        return {
            "base_writer_benefit_with_trained_decoder": (
                trained_none - trained_base
            ),
            "learned_writer_benefit_with_trained_decoder": (
                trained_none - trained_learned
            ),
            "writer_finetuning_gain_with_trained_decoder": writer_gain_trained,
            "base_writer_benefit_with_base_decoder": base_none - base_base,
            "learned_writer_benefit_with_base_decoder": (
                base_none - base_learned
            ),
            "writer_finetuning_gain_with_base_decoder": writer_gain_base,
            "decoder_finetuning_gain_without_redundancy": (
                base_none - trained_none
            ),
            "decoder_finetuning_gain_with_base_writer": (
                base_base - trained_base
            ),
            "decoder_finetuning_gain_with_learned_writer": (
                base_learned - trained_learned
            ),
            "writer_decoder_interaction": writer_gain_trained - writer_gain_base,
            "end_to_end_finetuning_gain": base_base - trained_learned,
        }

    effects_by_document: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (document_hash, _, _), values in by_case.items():
        for name, value in case_effects(values).items():
            effects_by_document[document_hash][name].append(value)

    effect_names = list(case_effects(next(iter(by_case.values()))))
    results: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(effect_names):
        document_values = np.asarray(
            [
                mean(effects_by_document[document_hash][name])
                for document_hash in sorted(effects_by_document)
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(seed + index)
        bootstrap = rng.choice(
            document_values,
            size=(10_000, len(document_values)),
            replace=True,
        ).mean(axis=1)
        results[name] = {
            "documents": len(document_values),
            "mean_nll_improvement": float(document_values.mean()),
            "median_nll_improvement": float(np.median(document_values)),
            "positive_document_fraction": float(
                np.mean(document_values > 0)
            ),
            "document_cluster_bootstrap_95pct": [
                float(value)
                for value in np.quantile(bootstrap, [0.025, 0.975])
            ],
        }
    return results


def reusable_factorial_rows(
    raw_path: Path,
    *,
    state_path: Path,
    tokenizer: Any,
    tokenizer_sha256: str,
) -> list[dict[str, Any]]:
    """Load the four factorial cells already present in a standard evaluation."""
    summary_path = raw_path.with_name(raw_path.stem + "_summary.json")
    if not summary_path.exists():
        raise FileNotFoundError(
            f"standard evaluation summary is missing: {summary_path}"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    recorded_state = Path(str(summary["run_state"])).resolve()
    if recorded_state != state_path.resolve():
        raise ValueError(
            "--factorial-from-standard was produced by a different checkpoint: "
            f"{recorded_state} != {state_path.resolve()}"
        )
    recorded_tokenizer = summary.get("tokenizer_sha256")
    if (
        recorded_tokenizer is not None
        and recorded_tokenizer != tokenizer_sha256
    ):
        raise ValueError(
            "--factorial-from-standard used a different tokenizer"
        )
    names = {
        ("trained", "No redundancy"): "Trained decoder / no redundancy",
        (
            "trained",
            "Learned redundancy",
        ): "Learned writer + trained decoder",
        (
            "frozen",
            "Frozen decoder / no redundancy",
        ): "Base decoder / no redundancy",
        (
            "frozen",
            "Frozen decoder / learned redundancy",
        ): "Learned writer + base decoder",
    }
    result = []
    for source in jsonl_rows(raw_path):
        renamed = names.get(
            (str(source.get("decoder_role")), str(source.get("condition")))
        )
        if renamed is None:
            continue
        row = dict(source)
        row["condition"] = renamed
        if (
            "surface_coverage_mask" not in row
            and "target_tokens" in row
        ):
            redundancy_tokens = list(
                tokenizer.encode(
                    str(row.get("redundancy_text", "")),
                    add_special_tokens=False,
                )
            )
            surface = target_coverage_mask(
                tokenizer,
                [int(value) for value in row["target_tokens"]],
                redundancy_tokens,
                mode="exact_or_surface",
            )
            exact = [
                bool(value)
                for value in row.get(
                    "redundancy_coverage_mask",
                    [False] * len(surface),
                )
            ]
            row["surface_coverage_mask"] = [
                exact_match or surface_match
                for exact_match, surface_match in zip(
                    exact, surface, strict=True
                )
            ]
        result.append(row)
    expected_cases = int(summary["examples"]) * int(
        summary["corruptions_per_document"]
    )
    if len(result) != 4 * expected_cases:
        raise ValueError(
            "standard evaluation does not contain exactly four reusable "
            f"factorial cells per case: got {len(result)}, "
            f"expected {4 * expected_cases}"
        )
    print(
        "Reusing four pre-scored factorial cells from "
        f"{raw_path} ({len(result):,} rows)"
    )
    return result


def aggregate(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    summaries = []
    order = [*CONDITIONS, *FACTORIAL_CONDITIONS, "Deletion-aware upper bound"]
    for condition in order:
        condition_rows = grouped.get(condition, [])
        if not condition_rows:
            continue
        category_correct: Counter[str] = Counter()
        category_total: Counter[str] = Counter()
        for row in condition_rows:
            category_correct.update(row["category_correct"])
            category_total.update(row["category_total"])
        covered_deltas = [
            delta
            for row in condition_rows
            for delta, covered in zip(
                row["token_delta_logprobs"],
                row["redundancy_coverage_mask"],
                strict=True,
            )
            if covered
        ]
        uncovered_deltas = [
            delta
            for row in condition_rows
            for delta, covered in zip(
                row["token_delta_logprobs"],
                row["redundancy_coverage_mask"],
                strict=True,
            )
            if not covered
        ]
        covered_correct = [
            int(expected == predicted)
            for row in condition_rows
            for expected, predicted, covered in zip(
                row["target_tokens"],
                row["top1_tokens"],
                row["redundancy_coverage_mask"],
                strict=True,
            )
            if covered
        ]
        uncovered_correct = [
            int(expected == predicted)
            for row in condition_rows
            for expected, predicted, covered in zip(
                row["target_tokens"],
                row["top1_tokens"],
                row["redundancy_coverage_mask"],
                strict=True,
            )
            if not covered
        ]
        surface_covered_deltas = [
            delta
            for row in condition_rows
            for delta, covered in zip(
                row["token_delta_logprobs"],
                row["surface_coverage_mask"],
                strict=True,
            )
            if covered
        ]
        surface_uncovered_deltas = [
            delta
            for row in condition_rows
            for delta, covered in zip(
                row["token_delta_logprobs"],
                row["surface_coverage_mask"],
                strict=True,
            )
            if not covered
        ]
        surface_covered_correct = [
            int(expected == predicted)
            for row in condition_rows
            for expected, predicted, covered in zip(
                row["target_tokens"],
                row["top1_tokens"],
                row["surface_coverage_mask"],
                strict=True,
            )
            if covered
        ]
        surface_uncovered_correct = [
            int(expected == predicted)
            for row in condition_rows
            for expected, predicted, covered in zip(
                row["target_tokens"],
                row["top1_tokens"],
                row["surface_coverage_mask"],
                strict=True,
            )
            if not covered
        ]
        covered_count = len(covered_deltas)
        uncovered_count = len(uncovered_deltas)
        surface_covered_count = len(surface_covered_deltas)
        surface_uncovered_count = len(surface_uncovered_deltas)
        summaries.append(
            {
                "condition": condition,
                "nll": mean(row["nll"] for row in condition_rows),
                "nll_reduction": mean(
                    row["nll_reduction"] for row in condition_rows
                ),
                "document_reduction": document_reduction_stats(condition_rows),
                "teacher_forced_top1_accuracy": mean(
                    row["teacher_forced_top1_accuracy"]
                    for row in condition_rows
                ),
                "target_token_coverage": (
                    covered_count / (covered_count + uncovered_count)
                ),
                "covered_token_count": covered_count,
                "uncovered_token_count": uncovered_count,
                "covered_token_delta_nll": (
                    mean(covered_deltas) if covered_deltas else None
                ),
                "uncovered_token_delta_nll": (
                    mean(uncovered_deltas) if uncovered_deltas else None
                ),
                "covered_token_accuracy": (
                    mean(covered_correct) if covered_correct else None
                ),
                "uncovered_token_accuracy": (
                    mean(uncovered_correct) if uncovered_correct else None
                ),
                "surface_target_token_coverage": (
                    surface_covered_count
                    / (surface_covered_count + surface_uncovered_count)
                ),
                "surface_covered_token_count": surface_covered_count,
                "surface_uncovered_token_count": surface_uncovered_count,
                "surface_covered_token_delta_nll": (
                    mean(surface_covered_deltas)
                    if surface_covered_deltas
                    else None
                ),
                "surface_uncovered_token_delta_nll": (
                    mean(surface_uncovered_deltas)
                    if surface_uncovered_deltas
                    else None
                ),
                "surface_covered_token_accuracy": (
                    mean(surface_covered_correct)
                    if surface_covered_correct
                    else None
                ),
                "surface_uncovered_token_accuracy": (
                    mean(surface_uncovered_correct)
                    if surface_uncovered_correct
                    else None
                ),
                "token_accuracy": mean(
                    row["token_accuracy"] for row in condition_rows
                ),
                "exact_span": mean(row["exact_span"] for row in condition_rows),
                "longest_exact_prefix": mean(
                    row["longest_exact_prefix"] for row in condition_rows
                ),
                "redundancy_length": mean(
                    row["redundancy_length"] for row in condition_rows
                ),
                "redundancy_utf8_bytes": mean(
                    row["redundancy_utf8_bytes"] for row in condition_rows
                ),
                "category_accuracy": {
                    category: category_correct[category] / total
                    for category, total in category_total.items()
                    if total
                },
                "metrics_by_deletion_length": {
                    str(length): {
                        "nll": mean(
                            row["nll"]
                            for row in condition_rows
                            if row["deletion_length"] == length
                        ),
                        "token_accuracy": mean(
                            row["token_accuracy"]
                            for row in condition_rows
                            if row["deletion_length"] == length
                        ),
                        "exact_span": mean(
                            row["exact_span"]
                            for row in condition_rows
                            if row["deletion_length"] == length
                        ),
                    }
                    for length in sorted(
                        {row["deletion_length"] for row in condition_rows}
                    )
                },
                "metrics_by_position_quartile": {
                    str(quartile): {
                        "nll": mean(
                            row["nll"]
                            for row in condition_rows
                            if row["deletion_quartile"] == quartile
                        ),
                        "token_accuracy": mean(
                            row["token_accuracy"]
                            for row in condition_rows
                            if row["deletion_quartile"] == quartile
                        ),
                        "exact_span": mean(
                            row["exact_span"]
                            for row in condition_rows
                            if row["deletion_quartile"] == quartile
                        ),
                    }
                    for quartile in sorted(
                        {row["deletion_quartile"] for row in condition_rows}
                    )
                },
            }
        )
    return summaries


def print_table(summaries: Sequence[dict[str, Any]]) -> None:
    print(
        f"{'Condition':34} {'NLL ↓':>8} {'ΔNLL ↑':>9} "
        f"{'Token Acc ↑':>13} {'Exact Span ↑':>14}"
    )
    print("-" * 84)
    for row in summaries:
        print(
            f"{row['condition'][:34]:34} {row['nll']:8.3f} "
            f"{row['nll_reduction']:9.3f} {row['token_accuracy']:13.3%} "
            f"{row['exact_span']:14.3%}"
        )
    print("\nToken overlap diagnostics (teacher-forced):")
    print(
        f"{'Condition':34} {'Coverage':>9} {'Covered Δ':>11} "
        f"{'Uncovered Δ':>13} {'Covered Acc':>12} {'Uncovered Acc':>14}"
    )
    print("-" * 99)
    for row in summaries:
        covered_delta = row["covered_token_delta_nll"]
        uncovered_delta = row["uncovered_token_delta_nll"]
        covered_accuracy = row["covered_token_accuracy"]
        uncovered_accuracy = row["uncovered_token_accuracy"]
        print(
            f"{row['condition'][:34]:34} "
            f"{row['target_token_coverage']:9.1%} "
            f"{covered_delta if covered_delta is not None else float('nan'):11.3f} "
            f"{uncovered_delta if uncovered_delta is not None else float('nan'):13.3f} "
            f"{covered_accuracy if covered_accuracy is not None else float('nan'):12.3%} "
            f"{uncovered_accuracy if uncovered_accuracy is not None else float('nan'):14.3%}"
        )


def print_factorial_effects(effects: dict[str, dict[str, Any]]) -> None:
    print("\nFine-tuning effect decomposition (positive is better):")
    print(f"{'Effect':48} {'Mean ΔNLL':>11} {'95% document CI':>24}")
    print("-" * 87)
    for name, values in effects.items():
        lower, upper = values["document_cluster_bootstrap_95pct"]
        print(
            f"{name.replace('_', ' ')[:48]:48} "
            f"{values['mean_nll_improvement']:11.4f} "
            f"[{lower:+.4f}, {upper:+.4f}]"
        )


def resolve_output_path(value: str) -> Path:
    """Resolve directory output arguments before any paid evaluation calls."""
    output = Path(value)
    if output.is_dir() or value.endswith(("/", os.sep)):
        output = output / "eval_results.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.is_dir():
        raise IsADirectoryError(
            f"evaluation output must be a JSONL file, not a directory: {output}"
        )
    return output


async def evaluate(args: argparse.Namespace) -> tuple[Path, Path]:
    output = resolve_output_path(args.output)
    if args.factorial_from_standard is not None:
        args.writer_decoder_factorial = True
        if args.reuse_cases_from is None:
            args.reuse_cases_from = args.factorial_from_standard
    load_dotenv()
    if not os.getenv("TINKER_API_KEY"):
        raise RuntimeError(
            "TINKER_API_KEY is required to load and evaluate Tinker checkpoints"
        )
    import tinker
    from tinker import types

    state_path = Path(args.state)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    config = state["config"]
    service = tinker.ServiceClient(
        user_metadata={"project": "RedundancyLM", "mode": "evaluation"}
    )
    learned_sampler, decoder_sampler, frozen_sampler = await asyncio.gather(
        service.create_sampling_client_async(
            model_path=state.get(
                "redundancy_sampler_checkpoint", state["redundancy_checkpoint"]
            )
        ),
        service.create_sampling_client_async(
            model_path=state.get(
                "decoder_sampler_checkpoint", state["decoder_checkpoint"]
            )
        ),
        service.create_sampling_client_async(base_model=state["model_name"]),
    )
    tokenizer = learned_sampler.get_tokenizer()
    tokenizer_sha256 = tokenizer_fingerprint(tokenizer)
    role_tokenizer_fingerprints = {
        "redundancy_writer": tokenizer_sha256,
        "decoder": tokenizer_fingerprint(decoder_sampler.get_tokenizer()),
        "frozen_base": tokenizer_fingerprint(frozen_sampler.get_tokenizer()),
    }
    if len(set(role_tokenizer_fingerprints.values())) != 1:
        raise RuntimeError(
            "evaluation model roles use different tokenizers: "
            f"{role_tokenizer_fingerprints}"
        )
    expected_tokenizer = state.get("tokenizer_sha256")
    if expected_tokenizer is not None and expected_tokenizer != tokenizer_sha256:
        raise RuntimeError("evaluation tokenizer differs from training tokenizer")
    print(f"Tokenizer verified across training and evaluation: {tokenizer_sha256}")
    pre_scored_factorial_rows = (
        reusable_factorial_rows(
            Path(args.factorial_from_standard),
            state_path=state_path,
            tokenizer=tokenizer,
            tokenizer_sha256=tokenizer_sha256,
        )
        if args.factorial_from_standard is not None
        else None
    )
    example_count = args.examples or (16 if args.smoke else config["eval_examples"])
    lengths = [config["missing_span_len"]] if args.smoke else args.lengths
    corruptions_per_document = (
        1
        if args.smoke
        else args.corruptions
        or int(config.get("eval_corruptions", 1))
    )
    evaluation_seed = (
        int(config["seed"]) if args.eval_seed is None else int(args.eval_seed)
    )
    corruption_sampling = (
        args.corruption_sampling
        if args.corruption_sampling is not None
        else str(config.get("corruption_sampling", "random"))
    )
    reused_masks: dict[tuple[str, int], list[CorruptionMask]] | None = None
    if args.reuse_cases_from is None:
        manifest_required = max(
            int(config["manifest_documents"]), 32 if args.smoke else 500
        )
        manifest = ensure_eval_manifest(
            tokenizer,
            config["manifest_path"],
            required_documents=manifest_required,
            document_len=config["document_len"],
            window_mode=config["window_mode"],
            seed=evaluation_seed,
        )
        current_split_hash = manifest_split_hash(manifest)
        if current_split_hash != state["dataset_split_hash"]:
            raise RuntimeError(
                "the evaluation manifest contains hashes that were not recorded at "
                "training time; refusing a potentially leaky evaluation. Use "
                "--reuse-cases-from with a prior raw held-out evaluation to reuse "
                "its verified document hashes and exact deletion masks."
            )
        eligible_rows = eligible_manifest_rows(
            manifest,
            document_len=config["document_len"],
            window_mode=config["window_mode"],
            seed=evaluation_seed,
        )
        manifest_end = args.manifest_offset + example_count
        if manifest_end > len(eligible_rows):
            raise ValueError(
                f"evaluation slice [{args.manifest_offset}:{manifest_end}] exceeds "
                f"the {len(eligible_rows)} eligible documents in the manifest"
            )
        selected_manifest_rows = eligible_rows[
            args.manifest_offset:manifest_end
        ]
    else:
        # A manifest may be safely extended after a run, which changes its global
        # hash and can reorder offset-based slices.  An earlier raw evaluation is
        # an immutable receipt for the exact held-out hashes and masks that were
        # already accepted against the run's original split hash.
        case_rows = jsonl_rows(Path(args.reuse_cases_from))
        baseline_names = {
            "No redundancy",
            "Trained decoder / no redundancy",
        }
        baseline_rows = [
            row
            for row in case_rows
            if row.get("decoder_role") == "trained"
            and row.get("condition") in baseline_names
        ]
        if not baseline_rows:
            raise ValueError(
                "--reuse-cases-from contains no trained-decoder baseline rows"
            )
        ordered_hashes = list(
            dict.fromkeys(str(row["document_hash"]) for row in baseline_rows)
        )
        if args.examples is not None and args.examples != len(ordered_hashes):
            raise ValueError(
                "--examples must equal the number of documents in "
                f"--reuse-cases-from ({len(ordered_hashes)})"
            )
        example_count = len(ordered_hashes)
        manifest = read_manifest(config["manifest_path"])
        manifest_by_hash = {
            str(row["document_hash"]): row for row in manifest
        }
        missing_hashes = [
            document_hash
            for document_hash in ordered_hashes
            if document_hash not in manifest_by_hash
        ]
        if missing_hashes:
            raise RuntimeError(
                "reused evaluation hashes are absent from the current manifest; "
                f"first missing hash: {missing_hashes[0]}"
            )
        selected_manifest_rows = [
            manifest_by_hash[document_hash] for document_hash in ordered_hashes
        ]
        reused_masks = defaultdict(list)
        seen_cases: set[tuple[str, int, int]] = set()
        for row in baseline_rows:
            key = (
                str(row["document_hash"]),
                int(row["deletion_length"]),
                int(row["deletion_start"]),
            )
            if key in seen_cases:
                continue
            seen_cases.add(key)
            reused_masks[(key[0], key[1])].append(
                CorruptionMask(key[2], key[1])
            )
        reused_lengths = sorted({length for _, length in reused_masks})
        requested_lengths = sorted(int(length) for length in lengths)
        if requested_lengths != reused_lengths:
            raise ValueError(
                "--lengths must match --reuse-cases-from exactly: "
                f"requested={requested_lengths}, reused={reused_lengths}"
            )
        counts = {len(masks) for masks in reused_masks.values()}
        if counts != {corruptions_per_document}:
            raise ValueError(
                "--corruptions must match --reuse-cases-from exactly: "
                f"requested={corruptions_per_document}, observed={sorted(counts)}"
            )
        print(
            "Reusing immutable held-out cases: "
            f"{example_count} documents, {len(seen_cases)} exact masks"
        )

    documents = load_eval_documents(
        tokenizer,
        selected_manifest_rows,
        count=example_count,
        document_len=config["document_len"],
        window_mode=config["window_mode"],
        seed=evaluation_seed,
    )

    # Learned redundancy, frozen summaries, and frozen-base surprisal redundancy are
    # all generated from intact documents before any evaluation deletion is
    # selected.
    learned_prompts = [
        redundancy_prompt_tokens(tokenizer, document.tokens) for document in documents
    ]
    summary_prompts = [
        summary_prompt_tokens(tokenizer, document.tokens) for document in documents
    ]
    generation_requests = []
    if args.factorial_from_standard is None:
        generation_requests.append(
            generate_redundancy_sequences(
                learned_sampler,
                types,
                learned_prompts,
                config["max_redundancy_len"],
                evaluation_seed + 10_000,
                args.concurrency,
            )
        )
    if args.writer_decoder_factorial:
        # The untouched base writer receives the exact same encoder prompt and
        # token budget as the learned writer. This is not the summary baseline.
        generation_requests.append(
            generate_redundancy_sequences(
                frozen_sampler,
                types,
                learned_prompts,
                config["max_redundancy_len"],
                evaluation_seed + 15_000,
                args.concurrency,
            )
        )
    else:
        generation_requests.extend(
            [
                generate_redundancy_sequences(
                    frozen_sampler,
                    types,
                    summary_prompts,
                    config["max_redundancy_len"],
                    evaluation_seed + 20_000,
                    args.concurrency,
                ),
                generate_surprisal_redundancy(
                    frozen_sampler,
                    types,
                    [document.tokens for document in documents],
                    config["max_redundancy_len"],
                    evaluation_seed + 25_000,
                    args.concurrency,
                ),
            ]
        )
    generated = await asyncio.gather(*generation_requests)
    if args.factorial_from_standard is not None:
        learned_redundancy = None
        base_writer_redundancy = generated[0]
        summaries = None
        surprisal_redundancy = None
    else:
        learned_redundancy = generated[0]
        base_writer_redundancy = (
            generated[1] if args.writer_decoder_factorial else None
        )
        summaries = None if args.writer_decoder_factorial else generated[1]
        surprisal_redundancy = (
            None if args.writer_decoder_factorial else generated[2]
        )
    special_ids = set(tokenizer.all_special_ids)
    terminal_ids = [
        token_id
        for token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id)
        if token_id is not None
    ]
    if learned_redundancy is not None:
        learned_redundancy = [
            normal_completion_tokens(
                redundancy_tokens,
                special_token_ids=special_ids,
                terminal_token_ids=terminal_ids,
            )
            for redundancy_tokens in learned_redundancy
        ]
    if base_writer_redundancy is not None:
        base_writer_redundancy = [
            normal_completion_tokens(
                redundancy_tokens,
                special_token_ids=special_ids,
                terminal_token_ids=terminal_ids,
            )
            for redundancy_tokens in base_writer_redundancy
        ]
    if summaries is not None:
        summaries = [
            normal_completion_tokens(
                redundancy_tokens,
                special_token_ids=special_ids,
                terminal_token_ids=terminal_ids,
            )
            for redundancy_tokens in summaries
        ]

    marker_tokens = encode_no_special(tokenizer, MISSING_MARKER)
    tasks: list[EvalTask] = []
    deletion_aware_specs: list[
        tuple[Any, CorruptionMask, list[int], list[int]]
    ] = []
    for document_index, document in enumerate(documents):
        learned = (
            learned_redundancy[document_index]
            if learned_redundancy is not None
            else None
        )
        if args.writer_decoder_factorial:
            assert base_writer_redundancy is not None
            base_written = base_writer_redundancy[document_index]
            if args.factorial_from_standard is not None:
                redundancy_by_condition = {
                    "Base writer + trained decoder": base_written,
                }
            else:
                assert learned is not None
                redundancy_by_condition = {
                    "Trained decoder / no redundancy": None,
                    "Base writer + trained decoder": base_written,
                    "Learned writer + trained decoder": learned,
                }
        else:
            assert learned is not None
            assert summaries is not None
            assert surprisal_redundancy is not None
            random_redundancy = random_redundancy_tokens(
                tokenizer.vocab_size,
                len(learned),
                tokenizer.all_special_ids,
                evaluation_seed + 30_000 + document_index,
            )
            redundancy_by_condition = {
                "No redundancy": None,
                "Random redundancy": random_redundancy,
                "Document tail": document.tokens[
                    -config["max_redundancy_len"] :
                ],
                "Top-K surprisal": surprisal_redundancy[document_index],
                "Short summary": summaries[document_index],
                "Learned redundancy": learned,
            }
        for deletion_length in lengths:
            if reused_masks is not None:
                masks = reused_masks[
                    (document.document_hash, deletion_length)
                ]
            else:
                mask_seed = (
                    int(document.document_hash[:16], 16)
                    ^ evaluation_seed
                    ^ deletion_length
                )
                if (
                    corruption_sampling == "quartile"
                    and corruptions_per_document == 4
                ):
                    masks = sample_stratified_corruption_masks(
                        len(document.tokens),
                        deletion_length,
                        seed=mask_seed,
                    )
                else:
                    masks = sample_corruption_masks(
                        len(document.tokens),
                        deletion_length,
                        corruptions_per_document,
                        seed=mask_seed,
                    )
            for mask in masks:
                corruption = apply_corruption(document.tokens, mask, marker_tokens)
                for condition, redundancy_tokens in redundancy_by_condition.items():
                    tasks.append(
                        EvalTask(
                            document.document_hash,
                            document.dataset_index,
                            document.tokens,
                            mask,
                            condition,
                            redundancy_tokens,
                            corruption.damaged_tokens,
                            corruption.target_tokens,
                        )
                    )
                if args.writer_decoder_factorial:
                    assert base_writer_redundancy is not None
                    if args.factorial_from_standard is not None:
                        tasks.append(
                            EvalTask(
                                document.document_hash,
                                document.dataset_index,
                                document.tokens,
                                mask,
                                "Base writer + base decoder",
                                base_writer_redundancy[document_index],
                                corruption.damaged_tokens,
                                corruption.target_tokens,
                                decoder_role="frozen",
                            )
                        )
                    else:
                        assert learned is not None
                        tasks.extend(
                            [
                                EvalTask(
                                    document.document_hash,
                                    document.dataset_index,
                                    document.tokens,
                                    mask,
                                    "Base decoder / no redundancy",
                                    None,
                                    corruption.damaged_tokens,
                                    corruption.target_tokens,
                                    decoder_role="frozen",
                                ),
                                EvalTask(
                                    document.document_hash,
                                    document.dataset_index,
                                    document.tokens,
                                    mask,
                                    "Base writer + base decoder",
                                    base_writer_redundancy[document_index],
                                    corruption.damaged_tokens,
                                    corruption.target_tokens,
                                    decoder_role="frozen",
                                ),
                                EvalTask(
                                    document.document_hash,
                                    document.dataset_index,
                                    document.tokens,
                                    mask,
                                    "Learned writer + base decoder",
                                    learned,
                                    corruption.damaged_tokens,
                                    corruption.target_tokens,
                                    decoder_role="frozen",
                                ),
                            ]
                        )
                else:
                    tasks.extend(
                        [
                            EvalTask(
                                document.document_hash,
                                document.dataset_index,
                                document.tokens,
                                mask,
                                "Frozen decoder / no redundancy",
                                None,
                                corruption.damaged_tokens,
                                corruption.target_tokens,
                                decoder_role="frozen",
                            ),
                            EvalTask(
                                document.document_hash,
                                document.dataset_index,
                                document.tokens,
                                mask,
                                "Frozen decoder / learned redundancy",
                                learned,
                                corruption.damaged_tokens,
                                corruption.target_tokens,
                                decoder_role="frozen",
                            ),
                        ]
                    )
                if args.deletion_aware:
                    deletion_aware_specs.append(
                        (
                            document,
                            mask,
                            corruption.damaged_tokens,
                            corruption.target_tokens,
                        )
                    )

    if deletion_aware_specs:
        aware_prompts = [
            deletion_aware_prompt_tokens(tokenizer, spec[0].tokens, spec[1])
            for spec in deletion_aware_specs
        ]
        aware_redundancy = await generate_redundancy_sequences(
            learned_sampler,
            types,
            aware_prompts,
            config["max_redundancy_len"],
            evaluation_seed + 40_000,
            args.concurrency,
        )
        aware_redundancy = [
            normal_completion_tokens(
                redundancy_tokens,
                special_token_ids=special_ids,
                terminal_token_ids=terminal_ids,
            )
            for redundancy_tokens in aware_redundancy
        ]
        for spec, redundancy_tokens in zip(
            deletion_aware_specs, aware_redundancy, strict=True
        ):
            document, mask, damaged, target = spec
            tasks.append(
                EvalTask(
                    document.document_hash,
                    document.dataset_index,
                    document.tokens,
                    mask,
                    "Deletion-aware upper bound",
                    redundancy_tokens,
                    damaged,
                    target,
                )
            )

    target_frequency: Counter[int] = Counter()
    # Count each corruption once rather than once per condition.
    unique_targets: dict[tuple[str, int, int], list[int]] = {}
    for task in tasks:
        unique_targets[
            (task.document_hash, task.mask.start, task.mask.length)
        ] = task.target_tokens
    for target in unique_targets.values():
        target_frequency.update(target)

    factories = []
    for index, task in enumerate(tasks):
        async def request(task: EvalTask = task, index: int = index) -> dict[str, Any]:
            return await score_and_reconstruct(
                frozen_sampler if task.decoder_role == "frozen" else decoder_sampler,
                types,
                tokenizer,
                task,
                target_frequency,
                evaluation_seed + 50_000 + index,
            )

        factories.append(request)
    rows = await gather_limited(factories, args.concurrency)
    if pre_scored_factorial_rows is not None:
        rows = pre_scored_factorial_rows + rows
    add_nll_reductions(rows)
    summaries_aggregated = aggregate(rows)
    effects = (
        factorial_effects(rows, seed=evaluation_seed)
        if args.writer_decoder_factorial
        else None
    )

    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    csv_path = output.with_suffix(".csv")
    write_rows_csv(rows, csv_path)
    summary_path = output.with_name(output.stem + "_summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "run_state": str(state_path),
                "model": state["model_name"],
                "tokenizer_sha256": tokenizer_sha256,
                "examples": example_count,
                "manifest_offset": args.manifest_offset,
                "reused_cases_from": args.reuse_cases_from,
                "evaluation_seed": evaluation_seed,
                "corruption_sampling": corruption_sampling,
                "evaluation_mode": (
                    "writer_decoder_factorial"
                    if args.writer_decoder_factorial
                    else "standard"
                ),
                "deletion_lengths": lengths,
                "corruptions_per_document": corruptions_per_document,
                "conditions": summaries_aggregated,
                "factorial_effects": effects,
                "deletion_aware_is_invalid_as_error_correction": bool(
                    args.deletion_aware
                ),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print_table(summaries_aggregated)
    if effects is not None:
        print_factorial_effects(effects)
    print(f"\nraw results: {output}")
    print(f"inspectable CSV: {csv_path}")
    print(f"summary: {summary_path}")
    return output, summary_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="artifacts/run_state.json")
    parser.add_argument("--output", default="artifacts/eval_results.jsonl")
    parser.add_argument("--examples", type=int)
    parser.add_argument("--manifest-offset", type=int, default=0)
    parser.add_argument(
        "--reuse-cases-from",
        help=(
            "reuse the exact document hashes and deletion masks from an earlier "
            "raw evaluation JSONL; intended for an append-only manifest whose "
            "global hash changed after the original evaluation"
        ),
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        help=(
            "override the run seed for document windows, corruption masks, "
            "and deterministic evaluation sampling"
        ),
    )
    parser.add_argument(
        "--corruption-sampling",
        choices=("random", "quartile"),
        help="override the run's evaluation corruption protocol",
    )
    parser.add_argument("--corruptions", type=int)
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=list(DEFAULT_LENGTHS)
    )
    parser.add_argument("--deletion-aware", action="store_true")
    parser.add_argument(
        "--writer-decoder-factorial",
        action="store_true",
        help=(
            "evaluate the 2x2 base/learned writer and base/learned decoder "
            "matrix using the identical writer prompt and token budget"
        ),
    )
    parser.add_argument(
        "--factorial-from-standard",
        help=(
            "build the 2x2 evaluation by reusing the four already-scored cells "
            "in this standard raw JSONL and evaluating only the two base-writer "
            "cells"
        ),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args(argv)
    if args.examples is not None and args.examples <= 0:
        parser.error("--examples must be positive")
    if args.manifest_offset < 0:
        parser.error("--manifest-offset must be nonnegative")
    if args.corruptions is not None and args.corruptions <= 0:
        parser.error("--corruptions must be positive")
    if any(length <= 0 for length in args.lengths):
        parser.error("--lengths must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if args.writer_decoder_factorial and args.deletion_aware:
        parser.error(
            "--writer-decoder-factorial cannot be combined with --deletion-aware"
        )
    return args


def main() -> None:
    asyncio.run(evaluate(parse_args()))


if __name__ == "__main__":
    main()
