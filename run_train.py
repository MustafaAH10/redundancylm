"""RedundancyLM: co-train a hard-token redundancy writer and a span decoder on Tinker."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import random
from statistics import mean
from typing import Any, Callable, Sequence

import numpy as np
import yaml
from dotenv import load_dotenv

from redundancy_data import (
    DocumentExample,
    eligible_manifest_rows,
    ensure_eval_manifest,
    heldout_hashes,
    load_eval_documents,
    manifest_split_hash,
    training_document_stream,
)
from redundancy_utils import (
    MISSING_MARKER,
    DatumArrays,
    apply_corruption,
    as_jsonable,
    build_ce_arrays,
    build_rl_arrays,
    decoder_prompt_tokens,
    encode_no_special,
    group_advantages,
    length_penalty_coefficient,
    mask_relative_advantages,
    normal_completion_tokens,
    redundancy_character_stats,
    redundancy_prompt_tokens,
    sample_corruption_masks,
    sample_stratified_corruption_masks,
    target_logprobs,
    target_coverage_mask,
    tokenizer_fingerprint,
    compute_reward,
)


# Qwen3-4B-Instruct-2507 was the original model, but Tinker retired it on
# 2026-06-12. Qwen3.5-4B is the closest currently supported 4B Qwen model.
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-4B"


@dataclass(frozen=True)
class TrainConfig:
    base_model: str = DEFAULT_BASE_MODEL
    steps: int = 1000
    batch_size: int = 4
    document_len: int = 512
    missing_span_len: int = 24
    num_corruptions: int = 2
    group_size: int = 2
    max_redundancy_len: int = 24
    lora_rank: int = 32
    redundancy_lr: float = 1.0e-5
    decoder_lr: float = 2.0e-5
    decoder_no_redundancy_weight: float = 0.5
    lambda_init: float = 0.0
    lambda_max: float = 0.15
    lambda_warmup_steps: int = 200
    sampler_refresh_steps: int = 1
    eval_every: int = 50
    checkpoint_every: int = 50
    seed: int = 42
    window_mode: str = "random"
    eval_examples: int = 500
    online_eval_examples: int = 4
    manifest_documents: int = 500
    manifest_path: str = "data/eval_manifest.jsonl"
    artifacts_dir: str = "artifacts"
    rl_loss: str = "importance_sampling"
    normalize_advantages: bool = True
    advantage_epsilon: float = 1.0e-6
    advantage_clip: float | None = 5.0
    reward_delta_clip: float | None = None
    writer_reward_mode: str = "all_tokens"
    coverage_mode: str = "exact_token"
    writer_advantage_mode: str = "candidate_reward"
    corruption_sampling: str = "random"
    reward_mask_std_coefficient: float = 0.0
    log_all_rollouts_csv: bool = False
    redundancy_temperature: float = 0.7
    redundancy_top_p: float = 0.8
    redundancy_top_k: int = 20
    redundancy_sample_retries: int = 3
    qualitative_every: int = 10
    online_eval_corruptions: int = 1
    eval_corruptions: int = 1

    @classmethod
    def smoke(cls) -> "TrainConfig":
        return cls(
            steps=5,
            batch_size=2,
            document_len=256,
            missing_span_len=16,
            num_corruptions=1,
            group_size=2,
            max_redundancy_len=16,
            sampler_refresh_steps=1,
            eval_examples=16,
            online_eval_examples=2,
            manifest_documents=32,
            window_mode="first",
            checkpoint_every=5,
            eval_every=5,
        )

    def validate(self) -> None:
        positive = (
            "steps",
            "batch_size",
            "document_len",
            "missing_span_len",
            "num_corruptions",
            "group_size",
            "max_redundancy_len",
            "lora_rank",
            "sampler_refresh_steps",
            "eval_every",
            "checkpoint_every",
            "qualitative_every",
            "eval_examples",
            "online_eval_examples",
            "online_eval_corruptions",
            "eval_corruptions",
            "manifest_documents",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.group_size < 2:
            raise ValueError("group_size must be at least two")
        if self.window_mode not in {"first", "random"}:
            raise ValueError("window_mode must be first or random")
        if self.rl_loss not in {"importance_sampling", "ppo"}:
            raise ValueError("rl_loss must be importance_sampling or ppo")
        if self.document_len < self.missing_span_len + 16:
            raise ValueError("document is too short for the span and 8-token boundaries")
        if self.redundancy_lr <= 0 or self.decoder_lr <= 0:
            raise ValueError("learning rates must be positive")
        if not 0 <= self.decoder_no_redundancy_weight <= 1:
            raise ValueError("decoder_no_redundancy_weight must be in [0, 1]")
        if self.lambda_init < 0 or self.lambda_max < 0:
            raise ValueError("length penalty coefficients must be nonnegative")
        if self.lambda_warmup_steps < 0:
            raise ValueError("lambda_warmup_steps must be nonnegative")
        if self.redundancy_temperature < 0:
            raise ValueError("redundancy_temperature must be nonnegative")
        if not 0 < self.redundancy_top_p <= 1:
            raise ValueError("redundancy_top_p must be in (0, 1]")
        if self.redundancy_top_k != -1 and self.redundancy_top_k <= 0:
            raise ValueError("redundancy_top_k must be -1 (disabled) or positive")
        if self.redundancy_sample_retries < 0:
            raise ValueError("redundancy_sample_retries must be nonnegative")
        if self.advantage_clip is not None and self.advantage_clip <= 0:
            raise ValueError("advantage_clip must be positive or null")
        if self.reward_delta_clip is not None and self.reward_delta_clip <= 0:
            raise ValueError("reward_delta_clip must be positive or null")
        if self.writer_reward_mode not in {"all_tokens", "uncovered_tokens"}:
            raise ValueError(
                "writer_reward_mode must be all_tokens or uncovered_tokens"
            )
        if self.coverage_mode not in {"exact_token", "exact_or_surface"}:
            raise ValueError(
                "coverage_mode must be exact_token or exact_or_surface"
            )
        if self.writer_advantage_mode not in {
            "candidate_reward",
            "mask_relative",
        }:
            raise ValueError(
                "writer_advantage_mode must be candidate_reward or mask_relative"
            )
        if (
            self.writer_advantage_mode == "mask_relative"
            and self.reward_mask_std_coefficient != 0
        ):
            raise ValueError(
                "mask-relative advantages cannot be combined with a mask-std penalty"
            )
        if self.writer_advantage_mode == "mask_relative" and (
            self.lambda_init != 0 or self.lambda_max != 0
        ):
            raise ValueError(
                "mask-relative advantages currently require a zero length penalty"
            )
        if self.corruption_sampling not in {"random", "quartile"}:
            raise ValueError("corruption_sampling must be random or quartile")
        if self.corruption_sampling == "quartile" and self.num_corruptions != 4:
            raise ValueError("quartile corruption sampling requires four corruptions")
        if (
            self.corruption_sampling == "quartile"
            and self.online_eval_corruptions != 4
        ):
            raise ValueError(
                "quartile corruption sampling requires four online eval corruptions"
            )
        if self.reward_mask_std_coefficient < 0:
            raise ValueError("reward_mask_std_coefficient must be nonnegative")


@dataclass
class Candidate:
    prompt_tokens: list[int]
    tokens: list[int]
    logprobs: list[float]
    text: str
    sampling_retries: int


@dataclass
class ScoreEntry:
    document_index: int
    candidate_index: int | None
    mask_index: int
    arrays: DatumArrays


def _sample_configured_masks(
    config: TrainConfig,
    document_length: int,
    num_corruptions: int,
    seed: int,
) -> list[Any]:
    if config.corruption_sampling == "quartile":
        if num_corruptions != 4:
            raise ValueError("quartile corruption sampling requires four masks")
        return sample_stratified_corruption_masks(
            document_length,
            config.missing_span_len,
            seed=seed,
        )
    return sample_corruption_masks(
        document_length,
        config.missing_span_len,
        num_corruptions,
        seed=seed,
    )


def _store_score(
    values: Sequence[float],
    entry: ScoreEntry,
    with_scores: list[list[list[list[float]]]],
    baseline_scores: list[list[list[float]]],
) -> None:
    """Route a Tinker output using the entry paired with it in datum order."""
    row = list(values)
    if entry.candidate_index is None:
        baseline_scores[entry.document_index][entry.mask_index] = row
    else:
        with_scores[entry.document_index][entry.candidate_index][
            entry.mask_index
        ] = row


async def _sample_redundancy_candidate(
    sampler: Any,
    types: Any,
    tokenizer: Any,
    prompt_tokens: Sequence[int],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    special_token_ids: Sequence[int],
    terminal_token_ids: Sequence[int],
    max_retries: int,
) -> Candidate:
    """Sample one usable hard-token redundancy sequence, retrying EOS-only rollouts."""
    last_error: ValueError | None = None
    for retry in range(max_retries + 1):
        retry_seed = seed + retry * 100_000_003
        response = await sampler.sample_async(
            prompt=types.ModelInput.from_ints(list(prompt_tokens)),
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=retry_seed,
            ),
        )
        if len(response.sequences) != 1:
            raise RuntimeError("Tinker returned the wrong redundancy sample count")
        sequence = response.sequences[0]
        if sequence.logprobs is None:
            raise RuntimeError("Tinker returned an unscored redundancy rollout")
        try:
            tokens = normal_completion_tokens(
                sequence.tokens,
                special_token_ids=special_token_ids,
                terminal_token_ids=terminal_token_ids,
            )
        except ValueError as error:
            last_error = error
            continue
        logprobs = list(sequence.logprobs[: len(tokens)])
        if len(tokens) != len(logprobs):
            raise RuntimeError(
                "Tinker redundancy token/log-probability lengths do not align: "
                f"tokens={len(tokens)} logprobs={len(logprobs)}"
            )
        return Candidate(
            prompt_tokens=list(prompt_tokens),
            tokens=tokens,
            logprobs=logprobs,
            text=tokenizer.decode(tokens),
            sampling_retries=retry,
        )
    raise RuntimeError(
        f"invalid redundancy rollout after {max_retries + 1} attempts: {last_error}"
    ) from last_error


class LocalLogger:
    def __init__(self, artifacts_dir: str, config: TrainConfig):
        root = Path(artifacts_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.metrics_path = root / "train_metrics.jsonl"
        self.samples_path = root / "redundancy_samples.jsonl"
        self.rollouts_csv_path = root / "training_rollouts.csv"
        self.wandb_run = None
        if os.getenv("WANDB_API_KEY"):
            import wandb

            self.wandb_run = wandb.init(project="redundancylm", config=asdict(config))

    @staticmethod
    def _append(path: Path, row: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(row, ensure_ascii=False, default=as_jsonable, sort_keys=True)
                + "\n"
            )

    def metrics(self, row: dict[str, Any]) -> None:
        self._append(self.metrics_path, row)
        if self.wandb_run is not None:
            self.wandb_run.log(row)

    def sample(self, row: dict[str, Any]) -> None:
        self._append(self.samples_path, row)

    @staticmethod
    def _append_csv(path: Path, row: dict[str, Any]) -> None:
        exists = path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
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

    def rollout(self, row: dict[str, Any]) -> None:
        self._append_csv(self.rollouts_csv_path, row)

    @staticmethod
    def _rewrite_jsonl(
        path: Path, keep: Callable[[dict[str, Any]], bool]
    ) -> None:
        if not path.exists():
            return
        temporary = path.with_suffix(path.suffix + ".resume-tmp")
        with (
            path.open(encoding="utf-8") as source,
            temporary.open("w", encoding="utf-8") as destination,
        ):
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if keep(row):
                    destination.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                            default=as_jsonable,
                            sort_keys=True,
                        )
                        + "\n"
                    )
        temporary.replace(path)

    @staticmethod
    def _rewrite_csv(
        path: Path, keep: Callable[[dict[str, str]], bool]
    ) -> None:
        if not path.exists():
            return
        temporary = path.with_suffix(path.suffix + ".resume-tmp")
        with (
            path.open(encoding="utf-8", newline="") as source,
            temporary.open("w", encoding="utf-8", newline="") as destination,
        ):
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames
            if not fieldnames:
                raise ValueError(f"CSV has no header: {path}")
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                if keep(row):
                    writer.writerow(row)
        temporary.replace(path)

    def prepare_resume(self, completed_step: int) -> None:
        """Discard local rows beyond the checkpoint before deterministic replay."""
        if completed_step < 0:
            raise ValueError("completed_step must be nonnegative")
        self._rewrite_jsonl(
            self.metrics_path,
            lambda row: (
                int(row["step"]) <= completed_step
                if row.get("event") == "heldout_probe"
                else int(row["step"]) < completed_step
            ),
        )
        self._rewrite_jsonl(
            self.samples_path,
            lambda row: int(row["step"]) < completed_step,
        )
        self._rewrite_csv(
            self.rollouts_csv_path,
            lambda row: int(row["completed_step"]) <= completed_step,
        )

    def finish(self) -> None:
        if self.wandb_run is not None:
            self.wandb_run.finish()


def _datum(types: Any, arrays: DatumArrays) -> Any:
    return types.Datum(
        model_input=types.ModelInput.from_ints(arrays.model_input),
        loss_fn_inputs={
            "target_tokens": arrays.target_tokens,
            "weights": arrays.weights,
        },
    )


def _rl_datum(types: Any, arrays: Any) -> Any:
    return types.Datum(
        model_input=types.ModelInput.from_ints(arrays.model_input),
        loss_fn_inputs={
            "target_tokens": arrays.target_tokens,
            "logprobs": arrays.logprobs,
            "advantages": arrays.advantages,
        },
    )


async def _resolve_future(future: Any) -> Any:
    """The current SDK returns APIFuture; keep this explicit at one boundary."""
    return await future.result_async()


async def _forward_outputs_in_chunks(
    client: Any, datums: Sequence[Any], *, chunk_size: int = 64
) -> list[Any]:
    """Score a large held-out probe without one oversized Tinker request."""
    outputs: list[Any] = []
    for start in range(0, len(datums), chunk_size):
        future = await client.forward_async(
            list(datums[start : start + chunk_size]), loss_fn="cross_entropy"
        )
        result = await _resolve_future(future)
        outputs.extend(result.loss_fn_outputs)
    assert len(outputs) == len(datums)
    return outputs


async def _save_checkpoints(
    redundancy_client: Any,
    decoder_client: Any,
    *,
    step: int,
    run_id: str,
    config: TrainConfig,
    split_hash: str,
    tokenizer_sha256: str,
    optimizer_restored: bool,
) -> tuple[str, str, Path]:
    redundancy_state_future = await redundancy_client.save_state_async(
        f"redundancylm-{run_id}-redundancy-state-step-{step:06d}"
    )
    decoder_state_future = await decoder_client.save_state_async(
        f"redundancylm-{run_id}-decoder-state-step-{step:06d}"
    )
    redundancy_sampler_future = await redundancy_client.save_weights_for_sampler_async(
        f"redundancylm-{run_id}-redundancy-sampler-step-{step:06d}"
    )
    decoder_sampler_future = await decoder_client.save_weights_for_sampler_async(
        f"redundancylm-{run_id}-decoder-sampler-step-{step:06d}"
    )
    redundancy_state, decoder_state, redundancy_sampler, decoder_sampler = (
        await asyncio.gather(
            _resolve_future(redundancy_state_future),
            _resolve_future(decoder_state_future),
            _resolve_future(redundancy_sampler_future),
            _resolve_future(decoder_sampler_future),
        )
    )
    state = {
        "project": "RedundancyLM",
        "global_step": step,
        "run_id": run_id,
        "model_name": config.base_model,
        "tokenizer_name": config.base_model,
        "tokenizer_sha256": tokenizer_sha256,
        "config": asdict(config),
        "seeds": {"global": config.seed, "dataset_window": config.seed},
        "dataset_split_hash": split_hash,
        # State checkpoints include optimizer state and are used for resume.
        "redundancy_checkpoint": redundancy_state.path,
        "decoder_checkpoint": decoder_state.path,
        # Sampler checkpoints are used for evaluation and Hugging Face export.
        "redundancy_sampler_checkpoint": redundancy_sampler.path,
        "decoder_sampler_checkpoint": decoder_sampler.path,
        "length_penalty_coefficient": length_penalty_coefficient(
            step, config.lambda_init, config.lambda_max, config.lambda_warmup_steps
        ),
        "optimizer_state_restored_on_this_run": optimizer_restored,
    }
    root = Path(config.artifacts_dir)
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = checkpoint_dir / f"run_state_step_{step:06d}.json"
    latest_path = root / "run_state.json"
    payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
    snapshot_path.write_text(payload, encoding="utf-8")
    latest_path.write_text(payload, encoding="utf-8")
    return redundancy_state.path, decoder_state.path, latest_path


def _shorten(text: str, limit: int = 280) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _robust_delta_summary(
    case_deltas: Sequence[float], document_indices: Sequence[int]
) -> dict[str, float]:
    """Summarize held-out deltas after averaging correlated masks per document."""
    if len(case_deltas) != len(document_indices) or not case_deltas:
        raise ValueError("held-out deltas and document indices must align")
    grouped: dict[int, list[float]] = {}
    for delta, document_index in zip(case_deltas, document_indices, strict=True):
        grouped.setdefault(document_index, []).append(float(delta))
    document_means = np.asarray(
        [mean(values) for _, values in sorted(grouped.items())], dtype=np.float64
    )
    trim = int(0.1 * len(document_means))
    ordered = np.sort(document_means)
    trimmed = ordered[trim:-trim] if trim and 2 * trim < len(ordered) else ordered
    return {
        "mean": float(document_means.mean()),
        "median": float(np.median(document_means)),
        "trimmed_mean": float(trimmed.mean()),
        "help_fraction": float(np.mean(document_means > 0)),
    }


async def _run_online_eval(
    redundancy_client: Any,
    decoder_client: Any,
    frozen_sampler: Any,
    types: Any,
    tokenizer: Any,
    documents: Sequence[DocumentExample],
    marker_tokens: Sequence[int],
    config: TrainConfig,
    completed_step: int,
) -> dict[str, Any]:
    """Small fixed held-out probe; the full multi-condition evaluation is eval.py."""
    sampler = await redundancy_client.save_weights_and_get_sampling_client_async()
    prompts = [
        redundancy_prompt_tokens(tokenizer, document.tokens) for document in documents
    ]
    responses = await asyncio.gather(
        *[
            sampler.sample_async(
                prompt=types.ModelInput.from_ints(prompt),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=config.max_redundancy_len,
                    temperature=0.0,
                    seed=config.seed + 70_000 + index,
                ),
            )
            for index, prompt in enumerate(prompts)
        ]
    )
    special_ids = set(tokenizer.all_special_ids)
    terminal_ids = [
        token_id
        for token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id)
        if token_id is not None
    ]
    redundancy_sequences = [
        normal_completion_tokens(
            response.sequences[0].tokens,
            special_token_ids=special_ids,
            terminal_token_ids=terminal_ids,
        )
        for response in responses
    ]

    # As in training, the masks do not exist until every redundancy sequence is complete.
    datums = []
    arrays_rows: list[
        tuple[int, DatumArrays, DatumArrays, list[int], list[int]]
    ] = []
    frozen_specs: list[tuple[list[int], list[int], list[int]]] = []
    frozen_document_indices: list[int] = []
    deletion_quartiles: list[int] = []
    for document_index, (document, redundancy_tokens) in enumerate(
        zip(documents, redundancy_sequences, strict=True)
    ):
        masks = _sample_configured_masks(
            config,
            len(document.tokens),
            config.online_eval_corruptions,
            seed=(
                int(document.document_hash[:16], 16)
                ^ config.seed
                ^ config.missing_span_len
            ),
        )
        for mask in masks:
            deletion_quartiles.append(
                min(
                    4,
                    int(
                        4
                        * ((mask.start + mask.end) / 2)
                        / len(document.tokens)
                    )
                    + 1,
                )
            )
            corruption = apply_corruption(document.tokens, mask, marker_tokens)
            with_prompt = decoder_prompt_tokens(
                tokenizer, corruption.damaged_tokens, redundancy_tokens
            )
            without_prompt = decoder_prompt_tokens(
                tokenizer, corruption.damaged_tokens, None
            )
            with_arrays = build_ce_arrays(
                with_prompt,
                corruption.target_tokens,
                train_target=False,
            )
            without_arrays = build_ce_arrays(
                without_prompt,
                corruption.target_tokens,
                train_target=False,
            )
            frozen_specs.append(
                (with_prompt, without_prompt, corruption.target_tokens)
            )
            frozen_document_indices.append(document_index)
            arrays_rows.append(
                (
                    document_index,
                    with_arrays,
                    without_arrays,
                    list(redundancy_tokens),
                    corruption.target_tokens,
                )
            )
            datums.extend([_datum(types, with_arrays), _datum(types, without_arrays)])
    outputs = await _forward_outputs_in_chunks(decoder_client, datums)
    with_nlls = []
    without_nlls = []
    uncovered_deltas = []
    target_coverages = []
    exact_target_coverages = []
    surface_target_coverages = []
    document_indices = []
    for index, (
        document_index,
        with_arrays,
        without_arrays,
        redundancy_tokens,
        target_tokens,
    ) in enumerate(arrays_rows):
        with_values = target_logprobs(
            outputs[2 * index]["logprobs"].to_numpy(),
            with_arrays,
        )
        without_values = target_logprobs(
            outputs[2 * index + 1]["logprobs"].to_numpy(),
            without_arrays,
        )
        with_nlls.append(-float(with_values.mean()))
        without_nlls.append(-float(without_values.mean()))
        coverage = target_coverage_mask(
            tokenizer,
            target_tokens,
            redundancy_tokens,
            mode=config.coverage_mode,
        )
        exact_coverage = target_coverage_mask(
            tokenizer,
            target_tokens,
            redundancy_tokens,
            mode="exact_token",
        )
        surface_coverage = target_coverage_mask(
            tokenizer,
            target_tokens,
            redundancy_tokens,
            mode="exact_or_surface",
        )
        overlap_result = compute_reward(
            [with_values.tolist()],
            [without_values.tolist()],
            len(redundancy_tokens),
            config.max_redundancy_len,
            0.0,
            target_tokens_by_mask=[target_tokens],
            redundancy_tokens=redundancy_tokens,
            coverage_masks_by_mask=[coverage],
            reward_mode="uncovered_tokens",
        )
        assert overlap_result.uncovered_delta is not None
        assert overlap_result.target_token_coverage is not None
        uncovered_deltas.append(overlap_result.uncovered_delta)
        target_coverages.append(overlap_result.target_token_coverage)
        exact_target_coverages.append(mean(exact_coverage))
        surface_target_coverages.append(mean(surface_coverage))
        document_indices.append(document_index)
    semaphore = asyncio.Semaphore(64)

    async def sampler_score(
        score_sampler: Any,
        prompt: list[int],
        target: list[int],
        seed: int,
    ) -> Any:
        async with semaphore:
            return await score_sampler.sample_async(
                prompt=types.ModelInput.from_ints(prompt + target),
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    seed=seed,
                ),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=1,
            )
    frozen_responses = await asyncio.gather(
        *[
            sampler_score(
                frozen_sampler,
                prompt,
                target,
                config.seed + 80_000 + 2 * index + redundancy_index,
            )
            for index, (with_prompt, without_prompt, target) in enumerate(
                frozen_specs
            )
            for redundancy_index, prompt in enumerate(
                (with_prompt, without_prompt)
            )
        ]
    )
    frozen_with_nlls = []
    frozen_without_nlls = []
    frozen_uncovered_deltas = []
    frozen_with_accuracies = []
    frozen_without_accuracies = []
    frozen_uncovered_accuracies = []
    frozen_baseline_uncovered_accuracies = []
    frozen_covered_accuracies = []
    for index, (with_prompt, without_prompt, target) in enumerate(frozen_specs):
        pair_nlls = []
        pair_values = []
        pair_top1 = []
        for redundancy_index, prompt in enumerate((with_prompt, without_prompt)):
            response = frozen_responses[2 * index + redundancy_index]
            prompt_logprobs = response.prompt_logprobs
            topk = response.topk_prompt_logprobs
            if prompt_logprobs is None or topk is None:
                raise RuntimeError(
                    "Tinker omitted frozen-base prompt predictions"
                )
            target_values = prompt_logprobs[len(prompt) :]
            target_topk = topk[len(prompt) :]
            if (
                len(target_values) != len(target)
                or len(target_topk) != len(target)
                or any(value is None for value in target_values)
                or any(not choices for choices in target_topk)
            ):
                raise RuntimeError("frozen-base target predictions misaligned")
            values = np.asarray(target_values, dtype=np.float64)
            pair_values.append(values)
            pair_nlls.append(-float(values.mean()))
            pair_top1.append(
                [int(choices[0][0]) for choices in target_topk]
            )
        frozen_with_nlls.append(pair_nlls[0])
        frozen_without_nlls.append(pair_nlls[1])
        redundancy_tokens = arrays_rows[index][3]
        coverage = target_coverage_mask(
            tokenizer,
            target,
            redundancy_tokens,
            mode=config.coverage_mode,
        )
        with_correct = [
            int(expected == predicted)
            for expected, predicted in zip(target, pair_top1[0], strict=True)
        ]
        without_correct = [
            int(expected == predicted)
            for expected, predicted in zip(target, pair_top1[1], strict=True)
        ]
        frozen_with_accuracies.append(mean(with_correct))
        frozen_without_accuracies.append(mean(without_correct))
        uncovered_with_correct = [
            value
            for value, is_covered in zip(
                with_correct, coverage, strict=True
            )
            if not is_covered
        ]
        uncovered_without_correct = [
            value
            for value, is_covered in zip(
                without_correct, coverage, strict=True
            )
            if not is_covered
        ]
        if uncovered_with_correct:
            frozen_uncovered_accuracies.append(
                mean(uncovered_with_correct)
            )
            frozen_baseline_uncovered_accuracies.append(
                mean(uncovered_without_correct)
            )
        frozen_covered_accuracies.extend(
            value
            for value, is_covered in zip(
                with_correct, coverage, strict=True
            )
            if is_covered
        )
        overlap_result = compute_reward(
            [[float(value) for value in pair_values[0]]],
            [[float(value) for value in pair_values[1]]],
            len(redundancy_tokens),
            config.max_redundancy_len,
            0.0,
            target_tokens_by_mask=[target],
            redundancy_tokens=redundancy_tokens,
            coverage_masks_by_mask=[coverage],
            reward_mode="uncovered_tokens",
        )
        assert overlap_result.uncovered_delta is not None
        frozen_uncovered_deltas.append(overlap_result.uncovered_delta)
    heldout_with = mean(with_nlls)
    heldout_without = mean(without_nlls)
    frozen_with = mean(frozen_with_nlls)
    frozen_without = mean(frozen_without_nlls)
    heldout_summary = _robust_delta_summary(
        [
            without_nll - with_nll
            for with_nll, without_nll in zip(
                with_nlls, without_nlls, strict=True
            )
        ],
        document_indices,
    )
    frozen_summary = _robust_delta_summary(
        [
            without_nll - with_nll
            for with_nll, without_nll in zip(
                frozen_with_nlls, frozen_without_nlls, strict=True
            )
        ],
        frozen_document_indices,
    )
    metrics = {
        "event": "heldout_probe",
        "step": completed_step,
        "heldout_with_redundancy_nll": heldout_with,
        "heldout_without_redundancy_nll": heldout_without,
        "heldout_delta_log_probability": heldout_without - heldout_with,
        "heldout_uncovered_delta_log_probability": mean(uncovered_deltas),
        "heldout_delta_log_probability_x1000": (
            1_000 * (heldout_without - heldout_with)
        ),
        "heldout_uncovered_delta_log_probability_x1000": (
            1_000 * mean(uncovered_deltas)
        ),
        "heldout_target_probability_multiplier": float(
            np.exp(heldout_without - heldout_with)
        ),
        "heldout_uncovered_target_probability_multiplier": float(
            np.exp(mean(uncovered_deltas))
        ),
        "heldout_target_token_coverage": mean(target_coverages),
        "heldout_exact_target_token_coverage": mean(exact_target_coverages),
        "heldout_surface_target_token_coverage": mean(surface_target_coverages),
        "heldout_coverage_mode": config.coverage_mode,
        "heldout_writer_advantage_mode": config.writer_advantage_mode,
        "heldout_document_median_delta": heldout_summary["median"],
        "heldout_document_trimmed_mean_delta": heldout_summary["trimmed_mean"],
        "heldout_documents_helped_fraction": heldout_summary["help_fraction"],
        "heldout_frozen_with_redundancy_nll": frozen_with,
        "heldout_frozen_without_redundancy_nll": frozen_without,
        "heldout_frozen_delta_log_probability": frozen_without - frozen_with,
        "heldout_frozen_uncovered_delta_log_probability": mean(
            frozen_uncovered_deltas
        ),
        "heldout_frozen_teacher_forced_top1_accuracy_with_redundancy": mean(
            frozen_with_accuracies
        ),
        "heldout_frozen_teacher_forced_top1_accuracy_without_redundancy": mean(
            frozen_without_accuracies
        ),
        "heldout_frozen_uncovered_teacher_forced_top1_accuracy": mean(
            frozen_uncovered_accuracies
        ),
        "heldout_frozen_without_redundancy_top1_accuracy_on_candidate_uncovered": mean(
            frozen_baseline_uncovered_accuracies
        ),
        "heldout_frozen_uncovered_teacher_forced_top1_accuracy_gain": (
            mean(frozen_uncovered_accuracies)
            - mean(frozen_baseline_uncovered_accuracies)
        ),
        "heldout_frozen_covered_teacher_forced_top1_accuracy": (
            mean(frozen_covered_accuracies)
            if frozen_covered_accuracies
            else 0.0
        ),
        "heldout_frozen_document_median_delta": frozen_summary["median"],
        "heldout_frozen_document_trimmed_mean_delta": frozen_summary[
            "trimmed_mean"
        ],
        "heldout_frozen_documents_helped_fraction": frozen_summary[
            "help_fraction"
        ],
        "heldout_decoder_without_redundancy_gain": frozen_without - heldout_without,
        "heldout_decoder_with_redundancy_gain": frozen_with - heldout_with,
        "heldout_system_vs_frozen_no_redundancy_delta": frozen_without
        - heldout_with,
        "heldout_examples": len(documents),
        "heldout_corruptions_per_document": config.online_eval_corruptions,
    }
    for quartile in range(1, 5):
        indices = [
            index
            for index, value in enumerate(deletion_quartiles)
            if value == quartile
        ]
        if not indices:
            continue
        metrics[f"heldout_quartile_{quartile}_delta_log_probability"] = mean(
            without_nlls[index] - with_nlls[index] for index in indices
        )
        metrics[
            f"heldout_quartile_{quartile}_uncovered_delta_log_probability"
        ] = mean(uncovered_deltas[index] for index in indices)
        metrics[
            f"heldout_quartile_{quartile}_frozen_delta_log_probability"
        ] = mean(
            frozen_without_nlls[index] - frozen_with_nlls[index]
            for index in indices
        )
    return metrics


async def train(config: TrainConfig, resume_path: str | None = None) -> Path:
    config.validate()
    load_dotenv()
    if not os.getenv("TINKER_API_KEY"):
        raise RuntimeError(
            "TINKER_API_KEY is required. Copy .env.example to .env and set a real key."
        )

    import tinker
    from tinker import types

    random.seed(config.seed)
    np.random.seed(config.seed)
    logger = LocalLogger(config.artifacts_dir, config)
    service = tinker.ServiceClient(
        user_metadata={"project": "RedundancyLM", "role_count": "2"}
    )

    print(f"Creating redundancy and decoder LoRAs on {config.base_model}...")
    redundancy_client, decoder_client, frozen_sampler = await asyncio.gather(
        service.create_lora_training_client_async(
            base_model=config.base_model, rank=config.lora_rank, seed=config.seed
        ),
        service.create_lora_training_client_async(
            base_model=config.base_model, rank=config.lora_rank, seed=config.seed + 1
        ),
        service.create_sampling_client_async(base_model=config.base_model),
    )
    start_step = 0
    optimizer_restored = False
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if resume_path:
        resume_state = json.loads(Path(resume_path).read_text(encoding="utf-8"))
        if resume_state["model_name"] != config.base_model:
            raise ValueError("resume checkpoint model differs from configured base model")
        if int(resume_state["config"]["lora_rank"]) != config.lora_rank:
            raise ValueError("resume checkpoint LoRA rank differs from configuration")
        load_redundancy = await redundancy_client.load_state_with_optimizer_async(
            resume_state["redundancy_checkpoint"]
        )
        load_decoder = await decoder_client.load_state_with_optimizer_async(
            resume_state["decoder_checkpoint"]
        )
        await asyncio.gather(
            _resolve_future(load_redundancy), _resolve_future(load_decoder)
        )
        start_step = int(resume_state["global_step"])
        run_id = str(resume_state["run_id"])
        optimizer_restored = True
        logger.prepare_resume(start_step)
        print(f"Resumed weights and Adam state at step {start_step}.")

    tokenizer = redundancy_client.get_tokenizer()
    tokenizer_sha256 = tokenizer_fingerprint(tokenizer)
    role_tokenizer_fingerprints = {
        "redundancy_writer": tokenizer_sha256,
        "decoder": tokenizer_fingerprint(decoder_client.get_tokenizer()),
        "frozen_base": tokenizer_fingerprint(frozen_sampler.get_tokenizer()),
    }
    if len(set(role_tokenizer_fingerprints.values())) != 1:
        raise RuntimeError(
            "writer, decoder, and frozen-base tokenizers differ: "
            f"{role_tokenizer_fingerprints}"
        )
    if resume_path:
        expected_tokenizer = resume_state.get("tokenizer_sha256")
        if expected_tokenizer is not None and expected_tokenizer != tokenizer_sha256:
            raise RuntimeError("resume checkpoint tokenizer fingerprint differs")
    print(f"Tokenizer verified across all model roles: {tokenizer_sha256}")
    special_ids = set(tokenizer.all_special_ids)
    terminal_ids = {
        token_id
        for token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id)
        if token_id is not None
    }
    marker_tokens = encode_no_special(tokenizer, MISSING_MARKER)
    if not marker_tokens:
        raise RuntimeError("missing-span marker tokenized to an empty sequence")

    print("Creating/verifying the hash-only held-out manifest...")
    manifest = ensure_eval_manifest(
        tokenizer,
        config.manifest_path,
        required_documents=config.manifest_documents,
        document_len=config.document_len,
        window_mode=config.window_mode,
        seed=config.seed,
    )
    evaluation_hashes = heldout_hashes(manifest)
    split_hash = manifest_split_hash(manifest)
    eligible_evaluation_rows = eligible_manifest_rows(
        manifest,
        document_len=config.document_len,
        window_mode=config.window_mode,
        seed=config.seed,
    )
    if len(eligible_evaluation_rows) < config.manifest_documents:
        raise RuntimeError(
            "held-out manifest does not contain enough windows for the "
            "configured document length"
        )
    online_eval_documents = load_eval_documents(
        tokenizer,
        eligible_evaluation_rows,
        count=config.online_eval_examples,
        document_len=config.document_len,
        window_mode=config.window_mode,
        seed=config.seed,
    )
    data_iterator = training_document_stream(
        tokenizer,
        evaluation_hashes,
        document_len=config.document_len,
        window_mode=config.window_mode,
        seed=config.seed,
    )
    if start_step:
        previous_batch_size = int(
            resume_state["config"].get("batch_size", config.batch_size)
        )
        consumed_documents = start_step * previous_batch_size
        print(
            f"Advancing the deterministic training stream past "
            f"{consumed_documents} previously consumed documents..."
        )
        for _ in range(consumed_documents):
            next(data_iterator)

    redundancy_sampler = None
    latest_state_path = Path(config.artifacts_dir) / "run_state.json"
    completed_step = start_step
    last_checkpoint_step = start_step
    try:
        for step in range(start_step, config.steps):
            batch: list[DocumentExample] = [next(data_iterator) for _ in range(config.batch_size)]
            if redundancy_sampler is None or step % config.sampler_refresh_steps == 0:
                redundancy_sampler = (
                    await redundancy_client.save_weights_and_get_sampling_client_async()
                )

            # The redundancy candidates are fully sampled before any deletion mask exists.
            redundancy_prompts = [
                redundancy_prompt_tokens(tokenizer, document.tokens) for document in batch
            ]
            sample_specs = [
                (document_index, candidate_index, prompt)
                for document_index, prompt in enumerate(redundancy_prompts)
                for candidate_index in range(config.group_size)
            ]
            sampled_candidates = await asyncio.gather(
                *[
                    _sample_redundancy_candidate(
                        redundancy_sampler,
                        types,
                        tokenizer,
                        prompt,
                        max_tokens=config.max_redundancy_len,
                        temperature=config.redundancy_temperature,
                        top_p=config.redundancy_top_p,
                        top_k=config.redundancy_top_k,
                        seed=(
                            config.seed
                            + step * config.batch_size * config.group_size
                            + document_index * config.group_size
                            + candidate_index
                        ),
                        special_token_ids=special_ids,
                        terminal_token_ids=terminal_ids,
                        max_retries=config.redundancy_sample_retries,
                    )
                    for document_index, candidate_index, prompt in sample_specs
                ]
            )
            candidates: list[list[Candidate]] = [[] for _ in batch]
            for spec, candidate in zip(
                sample_specs, sampled_candidates, strict=True
            ):
                document_index, _, prompt = spec
                assert candidate.prompt_tokens == prompt
                candidates[document_index].append(candidate)
            if any(len(group) != config.group_size for group in candidates):
                raise RuntimeError("Tinker returned the wrong redundancy group size")

            # Critical ordering: masks are selected only after the await above.
            masks_by_document = [
                _sample_configured_masks(
                    config,
                    len(document.tokens),
                    config.num_corruptions,
                    seed=config.seed + step * 1_000_003 + doc_index,
                )
                for doc_index, document in enumerate(batch)
            ]
            corruptions = [
                [
                    apply_corruption(document.tokens, mask, marker_tokens)
                    for mask in masks
                ]
                for document, masks in zip(batch, masks_by_document, strict=True)
            ]

            decoder_datums: list[Any] = []
            score_entries: list[ScoreEntry] = []
            for doc_index, group in enumerate(candidates):
                for candidate_index, candidate in enumerate(group):
                    for mask_index, corruption in enumerate(corruptions[doc_index]):
                        prompt = decoder_prompt_tokens(
                            tokenizer, corruption.damaged_tokens, candidate.tokens
                        )
                        arrays = build_ce_arrays(
                            prompt, corruption.target_tokens, train_target=True
                        )
                        decoder_datums.append(_datum(types, arrays))
                        score_entries.append(
                            ScoreEntry(doc_index, candidate_index, mask_index, arrays)
                        )
                for mask_index, corruption in enumerate(corruptions[doc_index]):
                    prompt = decoder_prompt_tokens(
                        tokenizer, corruption.damaged_tokens, None
                    )
                    arrays = build_ce_arrays(
                        prompt,
                        corruption.target_tokens,
                        train_target=config.decoder_no_redundancy_weight > 0,
                        target_weight=config.decoder_no_redundancy_weight,
                    )
                    expected_weight = config.decoder_no_redundancy_weight
                    assert np.all(
                        arrays.weights[arrays.target_start :] == expected_weight
                    )
                    decoder_datums.append(_datum(types, arrays))
                    score_entries.append(
                        ScoreEntry(doc_index, None, mask_index, arrays)
                    )
            assert len(decoder_datums) == len(score_entries)

            decoder_future = await decoder_client.forward_backward_async(
                decoder_datums, loss_fn="cross_entropy"
            )
            decoder_result = await _resolve_future(decoder_future)
            outputs = decoder_result.loss_fn_outputs
            assert len(outputs) == len(decoder_datums)

            with_scores: list[list[list[list[float]]]] = [
                [
                    [[] for _ in range(config.num_corruptions)]
                    for _ in range(config.group_size)
                ]
                for _ in batch
            ]
            baseline_scores: list[list[list[float]]] = [
                [[] for _ in range(config.num_corruptions)] for _ in batch
            ]
            for output, entry in zip(outputs, score_entries, strict=True):
                values = target_logprobs(
                    output["logprobs"].to_numpy(), entry.arrays
                )
                _store_score(
                    values, entry, with_scores, baseline_scores
                )

            coefficient = length_penalty_coefficient(
                step,
                config.lambda_init,
                config.lambda_max,
                config.lambda_warmup_steps,
            )
            reward_rows: list[list[Any]] = []
            coverage_rows: list[list[list[list[bool]]]] = []
            rl_datums: list[Any] = []
            group_means: list[float] = []
            group_stds: list[float] = []
            advantage_rows: list[list[float]] = []
            clipped_total = 0
            degenerate_groups = 0
            degenerate_masks = 0
            mask_relative_stds: list[float] = []
            for doc_index, group in enumerate(candidates):
                group_rewards = []
                group_results = []
                group_coverage_masks = []
                for candidate_index, candidate in enumerate(group):
                    candidate_coverage_masks = [
                        target_coverage_mask(
                            tokenizer,
                            corruption.target_tokens,
                            candidate.tokens,
                            mode=config.coverage_mode,
                        )
                        for corruption in corruptions[doc_index]
                    ]
                    result = compute_reward(
                        with_scores[doc_index][candidate_index],
                        baseline_scores[doc_index],
                        len(candidate.tokens),
                        config.max_redundancy_len,
                        coefficient,
                        delta_clip=config.reward_delta_clip,
                        target_tokens_by_mask=[
                            corruption.target_tokens
                            for corruption in corruptions[doc_index]
                        ],
                        redundancy_tokens=candidate.tokens,
                        coverage_masks_by_mask=candidate_coverage_masks,
                        reward_mode=config.writer_reward_mode,
                        mask_std_coefficient=(
                            config.reward_mask_std_coefficient
                        ),
                    )
                    group_results.append(result)
                    group_coverage_masks.append(candidate_coverage_masks)
                    group_rewards.append(result.reward)
                group_mean = float(np.mean(group_rewards))
                group_std = float(np.std(group_rewards))
                if config.writer_advantage_mode == "mask_relative":
                    (
                        advantages,
                        mask_relative_std,
                        group_degenerate_masks,
                        clipped,
                    ) = mask_relative_advantages(
                        [
                            result.reward_mask_deltas
                            for result in group_results
                        ],
                        reward_clip=config.reward_delta_clip,
                        normalize=config.normalize_advantages,
                        epsilon=config.advantage_epsilon,
                        advantage_clip=config.advantage_clip,
                    )
                    mask_relative_stds.append(mask_relative_std)
                    degenerate_masks += group_degenerate_masks
                else:
                    advantages, _, _, clipped = group_advantages(
                        group_rewards,
                        normalize=config.normalize_advantages,
                        epsilon=config.advantage_epsilon,
                        clip=config.advantage_clip,
                    )
                reward_rows.append(group_results)
                coverage_rows.append(group_coverage_masks)
                advantage_rows.append(list(advantages))
                group_means.append(group_mean)
                group_stds.append(group_std)
                clipped_total += clipped
                if max(abs(value) for value in advantages) <= config.advantage_epsilon:
                    degenerate_groups += 1
                    continue
                for candidate, advantage in zip(group, advantages, strict=True):
                    arrays = build_rl_arrays(
                        candidate.prompt_tokens,
                        candidate.tokens,
                        candidate.logprobs,
                        advantage,
                    )
                    rl_datums.append(_rl_datum(types, arrays))

            # Enqueue independent client updates together. No-redundancy rows retain
            # the configured fractional CE weight while serving as score rows.
            decoder_optim = await decoder_client.optim_step_async(
                types.AdamParams(learning_rate=config.decoder_lr)
            )
            pending = [_resolve_future(decoder_optim)]
            if rl_datums:
                redundancy_fwb = await redundancy_client.forward_backward_async(
                    rl_datums, loss_fn=config.rl_loss
                )
                redundancy_optim = await redundancy_client.optim_step_async(
                    types.AdamParams(learning_rate=config.redundancy_lr)
                )
                pending.extend(
                    [_resolve_future(redundancy_fwb), _resolve_future(redundancy_optim)]
                )
            await asyncio.gather(*pending)

            flat_results = [result for row in reward_rows for result in row]
            flat_candidates = [candidate for group in candidates for candidate in group]
            char_stats = [
                redundancy_character_stats(candidate.text, len(candidate.tokens))
                for candidate in flat_candidates
            ]
            covered_with_logprobs: list[float] = []
            covered_without_logprobs: list[float] = []
            uncovered_with_logprobs: list[float] = []
            uncovered_without_logprobs: list[float] = []
            exact_covered_count = 0
            surface_covered_count = 0
            diagnostic_target_count = 0
            for document_index, group in enumerate(candidates):
                for candidate_index, candidate in enumerate(group):
                    for mask_index, corruption in enumerate(
                        corruptions[document_index]
                    ):
                        objective_coverage = coverage_rows[document_index][
                            candidate_index
                        ][mask_index]
                        exact_coverage = target_coverage_mask(
                            tokenizer,
                            corruption.target_tokens,
                            candidate.tokens,
                            mode="exact_token",
                        )
                        surface_coverage = target_coverage_mask(
                            tokenizer,
                            corruption.target_tokens,
                            candidate.tokens,
                            mode="exact_or_surface",
                        )
                        exact_covered_count += sum(exact_coverage)
                        surface_covered_count += sum(surface_coverage)
                        diagnostic_target_count += len(corruption.target_tokens)
                        for is_covered, with_value, without_value in zip(
                            objective_coverage,
                            with_scores[document_index][candidate_index][
                                mask_index
                            ],
                            baseline_scores[document_index][mask_index],
                            strict=True,
                        ):
                            if is_covered:
                                covered_with_logprobs.append(with_value)
                                covered_without_logprobs.append(without_value)
                            else:
                                uncovered_with_logprobs.append(with_value)
                                uncovered_without_logprobs.append(without_value)
            if not uncovered_with_logprobs:
                raise RuntimeError("training batch contains no uncovered target tokens")
            metric_row = {
                "step": step,
                "reward": mean(result.reward for result in flat_results),
                "reward_delta": mean(
                    result.reward_delta for result in flat_results
                ),
                "reward_mask_std": mean(
                    result.reward_mask_std for result in flat_results
                ),
                "reward_balance_penalty": mean(
                    result.reward_balance_penalty for result in flat_results
                ),
                "reward_mask_std_coefficient": (
                    config.reward_mask_std_coefficient
                ),
                "delta_log_probability": mean(result.delta for result in flat_results),
                "uncovered_delta_log_probability": mean(
                    result.uncovered_delta
                    for result in flat_results
                    if result.uncovered_delta is not None
                ),
                "target_token_coverage": mean(
                    result.target_token_coverage
                    for result in flat_results
                    if result.target_token_coverage is not None
                ),
                "uncovered_token_count": mean(
                    result.uncovered_token_count
                    for result in flat_results
                    if result.uncovered_token_count is not None
                ),
                "uncovered_with_redundancy_nll": -mean(
                    uncovered_with_logprobs
                ),
                "uncovered_without_redundancy_nll": -mean(
                    uncovered_without_logprobs
                ),
                "uncovered_delta_log_probability_token_weighted": (
                    mean(uncovered_with_logprobs)
                    - mean(uncovered_without_logprobs)
                ),
                "covered_delta_log_probability": (
                    mean(covered_with_logprobs)
                    - mean(covered_without_logprobs)
                    if covered_with_logprobs
                    else 0.0
                ),
                "covered_with_redundancy_nll": (
                    -mean(covered_with_logprobs)
                    if covered_with_logprobs
                    else 0.0
                ),
                "covered_without_redundancy_nll": (
                    -mean(covered_without_logprobs)
                    if covered_without_logprobs
                    else 0.0
                ),
                "writer_reward_mode": config.writer_reward_mode,
                "coverage_mode": config.coverage_mode,
                "writer_advantage_mode": config.writer_advantage_mode,
                "exact_target_token_coverage": (
                    exact_covered_count / diagnostic_target_count
                ),
                "surface_target_token_coverage": (
                    surface_covered_count / diagnostic_target_count
                ),
                "corruption_sampling": config.corruption_sampling,
                "with_redundancy_nll": mean(
                    result.with_redundancy_nll for result in flat_results
                ),
                "without_redundancy_nll": mean(
                    result.without_redundancy_nll for result in flat_results
                ),
                "redundancy_length": mean(len(item.tokens) for item in flat_candidates),
                "normalized_length_penalty": mean(
                    result.normalized_length_penalty for result in flat_results
                ),
                "lambda": coefficient,
                "mask_deltas": [
                    delta for result in flat_results for delta in result.mask_deltas
                ],
                "group_reward_mean": mean(group_means),
                "group_reward_std": mean(group_stds),
                "degenerate_group_fraction": degenerate_groups / len(batch),
                "degenerate_mask_fraction": (
                    degenerate_masks
                    / (
                        len(batch)
                        * config.num_corruptions
                    )
                    if config.writer_advantage_mode == "mask_relative"
                    else 0.0
                ),
                "mask_relative_group_std": (
                    mean(mask_relative_stds)
                    if mask_relative_stds
                    else 0.0
                ),
                "advantages_clipped": clipped_total,
                "reward_delta_clip": config.reward_delta_clip,
                "reward_mask_clip_fraction": (
                    mean(
                        abs(delta) > config.reward_delta_clip
                        for result in flat_results
                        for delta in result.reward_mask_deltas
                    )
                    if config.reward_delta_clip is not None
                    else 0.0
                ),
                "decoder_no_redundancy_weight": config.decoder_no_redundancy_weight,
                "redundancy_rollout_retries": sum(
                    candidate.sampling_retries for candidate in flat_candidates
                ),
                "ascii_percentage": mean(
                    float(item["ascii_percentage"]) for item in char_stats
                ),
                "non_ascii_percentage": mean(
                    float(item["non_ascii_percentage"]) for item in char_stats
                ),
                "unique_scripts": mean(
                    float(item["unique_scripts"]) for item in char_stats
                ),
                "redundancy_utf8_bytes": mean(
                    float(item["utf8_bytes"]) for item in char_stats
                ),
            }
            metric_row["reward_x1000"] = 1_000 * metric_row["reward"]
            metric_row["delta_log_probability_x1000"] = (
                1_000 * metric_row["delta_log_probability"]
            )
            metric_row["uncovered_delta_log_probability_x1000"] = (
                1_000 * metric_row["uncovered_delta_log_probability"]
            )
            metric_row["target_probability_multiplier"] = float(
                np.exp(metric_row["delta_log_probability"])
            )
            metric_row["uncovered_target_probability_multiplier"] = float(
                np.exp(metric_row["uncovered_delta_log_probability"])
            )
            for mask_index in range(config.num_corruptions):
                metric_row[f"mask_delta_{mask_index}"] = mean(
                    result.mask_deltas[mask_index] for result in flat_results
                )
                metric_row[f"reward_mask_delta_{mask_index}"] = mean(
                    result.reward_mask_deltas[mask_index]
                    for result in flat_results
                )
            logger.metrics(metric_row)
            if config.log_all_rollouts_csv:
                for document_index, document in enumerate(batch):
                    document_text = tokenizer.decode(document.tokens)
                    for candidate_index, candidate in enumerate(
                        candidates[document_index]
                    ):
                        result = reward_rows[document_index][candidate_index]
                        for mask_index, corruption in enumerate(
                            corruptions[document_index]
                        ):
                            target = list(corruption.target_tokens)
                            with_values = np.asarray(
                                with_scores[document_index][candidate_index][
                                    mask_index
                                ],
                                dtype=np.float64,
                            )
                            without_values = np.asarray(
                                baseline_scores[document_index][mask_index],
                                dtype=np.float64,
                            )
                            assert (
                                with_values.shape
                                == without_values.shape
                                == (len(target),)
                            )
                            coverage = coverage_rows[document_index][
                                candidate_index
                            ][mask_index]
                            exact_coverage = target_coverage_mask(
                                tokenizer,
                                target,
                                candidate.tokens,
                                mode="exact_token",
                            )
                            surface_coverage = target_coverage_mask(
                                tokenizer,
                                target,
                                candidate.tokens,
                                mode="exact_or_surface",
                            )
                            token_deltas = (
                                with_values - without_values
                            ).tolist()
                            covered_deltas = [
                                delta
                                for delta, is_covered in zip(
                                    token_deltas, coverage, strict=True
                                )
                                if is_covered
                            ]
                            uncovered_deltas = [
                                delta
                                for delta, is_covered in zip(
                                    token_deltas, coverage, strict=True
                                )
                                if not is_covered
                            ]
                            mask = corruption.mask
                            midpoint = (mask.start + mask.end) / 2
                            logger.rollout(
                                {
                                    "step": step,
                                    "completed_step": step + 1,
                                    "rollout_row_in_step": (
                                        (
                                            document_index
                                            * config.group_size
                                            + candidate_index
                                        )
                                        * config.num_corruptions
                                        + mask_index
                                    ),
                                    "step_document_index": document_index,
                                    "candidate_index": candidate_index,
                                    "mask_index": mask_index,
                                    "document_hash": document.document_hash,
                                    "dataset_index": document.dataset_index,
                                    "window_offset": document.window_offset,
                                    "deletion_start": mask.start,
                                    "deletion_end": mask.end,
                                    "deletion_quartile": min(
                                        4,
                                        int(
                                            4
                                            * midpoint
                                            / len(document.tokens)
                                        )
                                        + 1,
                                    ),
                                    "document": document_text,
                                    "damaged_document": tokenizer.decode(
                                        corruption.damaged_tokens
                                    ),
                                    "redundancy": candidate.text,
                                    "target": tokenizer.decode(target),
                                    "writer_reward": result.reward,
                                    "writer_advantage": advantage_rows[
                                        document_index
                                    ][candidate_index],
                                    "group_reward_mean": group_means[
                                        document_index
                                    ],
                                    "group_reward_std": group_stds[
                                        document_index
                                    ],
                                    "all_token_delta_nll": result.mask_deltas[
                                        mask_index
                                    ],
                                    "writer_mask_delta": (
                                        result.reward_mask_deltas[mask_index]
                                    ),
                                    "covered_token_delta_nll": (
                                        mean(covered_deltas)
                                        if covered_deltas
                                        else ""
                                    ),
                                    "uncovered_token_delta_nll": (
                                        mean(uncovered_deltas)
                                        if uncovered_deltas
                                        else ""
                                    ),
                                    "target_token_coverage": mean(coverage),
                                    "coverage_mode": config.coverage_mode,
                                    "exact_target_token_coverage": mean(
                                        exact_coverage
                                    ),
                                    "surface_target_token_coverage": mean(
                                        surface_coverage
                                    ),
                                    "covered_token_count": sum(coverage),
                                    "uncovered_token_count": (
                                        len(coverage) - sum(coverage)
                                    ),
                                    "target_tokens": target,
                                    "redundancy_tokens": candidate.tokens,
                                    "redundancy_rollout_logprobs": (
                                        candidate.logprobs
                                    ),
                                    "coverage_mask": coverage,
                                    "exact_token_coverage_mask": exact_coverage,
                                    "surface_coverage_mask": surface_coverage,
                                    "with_redundancy_target_logprobs": (
                                        with_values.tolist()
                                    ),
                                    "without_redundancy_target_logprobs": (
                                        without_values.tolist()
                                    ),
                                    "target_logprob_deltas": token_deltas,
                                    "with_redundancy_target_probabilities": (
                                        np.exp(with_values).tolist()
                                    ),
                                    "without_redundancy_target_probabilities": (
                                        np.exp(without_values).tolist()
                                    ),
                                    "teacher_forcing_input": (
                                        "Each next-token score uses the "
                                        "correct preceding target tokens."
                                    ),
                                }
                            )
            print(
                f"step {step:04d} reward={metric_row['reward']:+.4f} "
                f"delta={metric_row['delta_log_probability']:+.4f} "
                f"uncovered="
                f"{metric_row['uncovered_delta_log_probability']:+.4f} "
                f"spread={metric_row['reward_mask_std']:.4f} "
                f"NLL={metric_row['with_redundancy_nll']:.3f}/"
                f"{metric_row['without_redundancy_nll']:.3f} "
                f"degenerate={metric_row['degenerate_group_fraction']:.0%} "
                f"retries={metric_row['redundancy_rollout_retries']}"
            )

            if step % config.qualitative_every == 0:
                best_index = int(
                    np.argmax([result.reward for result in reward_rows[0]])
                )
                best = candidates[0][best_index]
                first_corruption = corruptions[0][0]
                sample_row = {
                    "step": step,
                    "document_hash": batch[0].document_hash,
                    "document": _shorten(tokenizer.decode(batch[0].tokens)),
                    "deletion_positions": [
                        [mask.start, mask.end] for mask in masks_by_document[0]
                    ],
                    "redundancy_candidates": [
                        {
                            "text": candidate.text,
                            "writer_advantage": advantage_rows[0][candidate_index],
                            "reward": result.reward,
                            "reward_delta": result.reward_delta,
                            "reward_mask_std": result.reward_mask_std,
                            "reward_balance_penalty": (
                                result.reward_balance_penalty
                            ),
                            "reward_mask_deltas": result.reward_mask_deltas,
                            "delta": result.delta,
                            "uncovered_delta": result.uncovered_delta,
                            "target_token_coverage": result.target_token_coverage,
                        }
                        for candidate_index, (candidate, result) in enumerate(
                            zip(candidates[0], reward_rows[0], strict=True)
                        )
                    ],
                    "damaged_document": _shorten(
                        tokenizer.decode(first_corruption.damaged_tokens)
                    ),
                    "true_missing_span": tokenizer.decode(
                        first_corruption.target_tokens
                    ),
                    "decoder_reconstruction": (
                        "Not generated during training; run eval.py for "
                        "free-generation predictions."
                    ),
                    "with_redundancy_nll": reward_rows[0][best_index].with_redundancy_nll,
                    "without_redundancy_nll": reward_rows[0][
                        best_index
                    ].without_redundancy_nll,
                }
                logger.sample(sample_row)
                print(json.dumps(sample_row, ensure_ascii=False, indent=2))

            completed_step = step + 1
            if completed_step % config.eval_every == 0:
                heldout_metrics = await _run_online_eval(
                    redundancy_client,
                    decoder_client,
                    frozen_sampler,
                    types,
                    tokenizer,
                    online_eval_documents,
                    marker_tokens,
                    config,
                    completed_step,
                )
                logger.metrics(heldout_metrics)
                print(
                    f"heldout step {completed_step:04d} "
                    f"delta={heldout_metrics['heldout_delta_log_probability']:+.4f} "
                    f"uncovered="
                    f"{heldout_metrics['heldout_uncovered_delta_log_probability']:+.4f} "
                    f"median={heldout_metrics['heldout_document_median_delta']:+.4f} "
                    f"trimmed="
                    f"{heldout_metrics['heldout_document_trimmed_mean_delta']:+.4f} "
                    f"helped="
                    f"{heldout_metrics['heldout_documents_helped_fraction']:.0%} "
                    f"NLL={heldout_metrics['heldout_with_redundancy_nll']:.3f}/"
                    f"{heldout_metrics['heldout_without_redundancy_nll']:.3f} "
                    f"frozenΔ="
                    f"{heldout_metrics['heldout_frozen_delta_log_probability']:+.4f}"
                )
            if (
                completed_step % config.checkpoint_every == 0
                or completed_step == config.steps
            ):
                _, _, latest_state_path = await _save_checkpoints(
                    redundancy_client,
                    decoder_client,
                    step=completed_step,
                    run_id=run_id,
                    config=config,
                    split_hash=split_hash,
                    tokenizer_sha256=tokenizer_sha256,
                    optimizer_restored=optimizer_restored,
                )
                last_checkpoint_step = completed_step
                print(f"checkpoint metadata: {latest_state_path}")
    except asyncio.CancelledError:
        if completed_step > last_checkpoint_step:
            print(f"interrupted; checkpointing completed step {completed_step}...")
            _, _, latest_state_path = await asyncio.shield(
                _save_checkpoints(
                    redundancy_client,
                    decoder_client,
                    step=completed_step,
                    run_id=run_id,
                    config=config,
                    split_hash=split_hash,
                    tokenizer_sha256=tokenizer_sha256,
                    optimizer_restored=optimizer_restored,
                )
            )
        raise
    finally:
        logger.finish()
    return latest_state_path


def _load_yaml(path: str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("configuration YAML must be a mapping")
    return data


def config_from_run_state(state: dict[str, Any]) -> TrainConfig:
    """Load saved config without changing the objective of legacy checkpoints."""
    values = dict(state["config"])
    # Checkpoints written before this option existed used scoring-only
    # no-redundancy rows. Preserve that behavior on resume unless the caller
    # explicitly overrides it on the command line or in a YAML config.
    values.setdefault("decoder_no_redundancy_weight", 0.0)
    values.setdefault("reward_delta_clip", None)
    values.setdefault("online_eval_corruptions", 1)
    values.setdefault("eval_corruptions", 1)
    values.setdefault("writer_reward_mode", "all_tokens")
    values.setdefault("coverage_mode", "exact_token")
    values.setdefault("writer_advantage_mode", "candidate_reward")
    values.setdefault("corruption_sampling", "random")
    values.setdefault("reward_mask_std_coefficient", 0.0)
    values.setdefault("log_all_rollouts_csv", False)
    return TrainConfig(**values)


def parse_args(argv: Sequence[str] | None = None) -> tuple[TrainConfig, str | None]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=str)
    parser.add_argument("--resume", type=str)
    parser.add_argument("--base-model", type=str)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--document-len", type=int)
    parser.add_argument("--missing-span-len", type=int)
    parser.add_argument("--num-corruptions", type=int, choices=[1, 2, 4])
    parser.add_argument("--group-size", type=int, choices=[2, 4])
    parser.add_argument("--max-redundancy-len", type=int)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--redundancy-lr", type=float)
    parser.add_argument("--decoder-lr", type=float)
    parser.add_argument("--decoder-no-redundancy-weight", type=float)
    parser.add_argument("--lambda-init", type=float)
    parser.add_argument("--lambda-max", type=float)
    parser.add_argument("--lambda-warmup-steps", type=int)
    parser.add_argument("--sampler-refresh-steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--qualitative-every", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--window-mode", choices=["first", "random"])
    parser.add_argument("--rl-loss", choices=["importance_sampling", "ppo"])
    parser.add_argument("--advantage-clip", type=float)
    parser.add_argument("--reward-delta-clip", type=float)
    parser.add_argument(
        "--writer-reward-mode",
        choices=["all_tokens", "uncovered_tokens"],
    )
    parser.add_argument(
        "--coverage-mode",
        choices=["exact_token", "exact_or_surface"],
    )
    parser.add_argument(
        "--writer-advantage-mode",
        choices=["candidate_reward", "mask_relative"],
    )
    parser.add_argument(
        "--corruption-sampling",
        choices=["random", "quartile"],
    )
    parser.add_argument("--reward-mask-std-coefficient", type=float)
    parser.add_argument("--log-all-rollouts-csv", action="store_true")
    parser.add_argument("--no-normalize-advantages", action="store_true")
    parser.add_argument("--redundancy-temperature", type=float)
    parser.add_argument("--redundancy-top-p", type=float)
    parser.add_argument("--redundancy-top-k", type=int)
    parser.add_argument("--redundancy-sample-retries", type=int)
    parser.add_argument("--eval-examples", type=int)
    parser.add_argument("--online-eval-examples", type=int)
    parser.add_argument("--online-eval-corruptions", type=int)
    parser.add_argument("--eval-corruptions", type=int)
    parser.add_argument("--manifest-documents", type=int)
    parser.add_argument("--manifest-path", type=str)
    parser.add_argument("--artifacts-dir", type=str)
    args = parser.parse_args(argv)

    if args.resume:
        state = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        config = config_from_run_state(state)
    else:
        config = TrainConfig.smoke() if args.smoke else TrainConfig()
    if args.config:
        values = _load_yaml(args.config)
        allowed = {field.name for field in fields(TrainConfig)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        config = replace(config, **values)
    overrides = {
        name: getattr(args, name)
        for name in (
            "base_model",
            "steps",
            "batch_size",
            "document_len",
            "missing_span_len",
            "num_corruptions",
            "group_size",
            "max_redundancy_len",
            "lora_rank",
            "redundancy_lr",
            "decoder_lr",
            "decoder_no_redundancy_weight",
            "lambda_init",
            "lambda_max",
            "lambda_warmup_steps",
            "sampler_refresh_steps",
            "eval_every",
            "checkpoint_every",
            "qualitative_every",
            "seed",
            "window_mode",
            "rl_loss",
            "advantage_clip",
            "reward_delta_clip",
            "writer_reward_mode",
            "coverage_mode",
            "writer_advantage_mode",
            "corruption_sampling",
            "reward_mask_std_coefficient",
            "redundancy_temperature",
            "redundancy_top_p",
            "redundancy_top_k",
            "redundancy_sample_retries",
            "eval_examples",
            "online_eval_examples",
            "online_eval_corruptions",
            "eval_corruptions",
            "manifest_documents",
            "manifest_path",
            "artifacts_dir",
        )
        if getattr(args, name) is not None
    }
    if args.no_normalize_advantages:
        overrides["normalize_advantages"] = False
    if args.log_all_rollouts_csv:
        overrides["log_all_rollouts_csv"] = True
    config = replace(config, **overrides)
    return config, args.resume


def main() -> None:
    config, resume = parse_args()
    asyncio.run(train(config, resume))


if __name__ == "__main__":
    main()
